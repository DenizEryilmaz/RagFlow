"""RagFlow core service: DocFlow package sync, atomic CorpusSnapshot management, `/v1/retrieve`, `/v1/compare`, and `/v1/answer`."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
import re
import time
from typing import Any, Callable
from uuid import UUID, uuid4

import httpx

from ragflow.core.canonical import (
    canonical_digest,
    extract_inline_spec_numeric_unit,
    normalize_unicode_punctuation,
)
from ragflow.domain.acl import AccessDeniedError
from ragflow.domain.contracts import (
    AnswerRequest,
    AnswerResponse,
    Citation,
    ComparePackagesRequest,
    ComparePackagesResponse,
    ContextBlock,
    Corpus,
    CorpusSnapshot,
    CreateCorpusRequest,
    CreateSyncJobRequest,
    ExpandedCitation,
    IndexProfile,
    PackageDiffEntry,
    RetrievalPack,
    RetrieveRequest,
    SyncJob,
)
from ragflow.domain.models import (
    Claim,
    EvidenceAnchor,
    EvidenceElement,
    Principal,
    QueryScopeInput,
)
from ragflow.providers.base import AnswerProvider, verify_provider_claims
from ragflow.retrieval.embeddings import MultilingualNeuralEmbedder
from ragflow.retrieval.hybrid import CharNgramHashEmbedder, DenseEmbedder, HybridSearchIndex, tokenize_lexical
from ragflow.retrieval.reranker import CrossEncoderReranker, NoOpReranker
from ragflow.sync.docflow_sync import DocFlowHttpConnector, DocFlowSyncError, VerifiedDocFlowPackage


class RagServiceError(Exception):
    def __init__(self, *, status: int, code: str, title: str, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.code = code
        self.title = title
        self.detail = detail


class MixedIndexProfileError(RagServiceError):
    def __init__(self, detail: str) -> None:
        super().__init__(
            status=409,
            code="MIXED_INDEX_PROFILE",
            title="Mixed embedding/index profile in snapshot",
            detail=detail,
        )


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _can_read_classification(principal: Principal, classification: str) -> bool:
    if "admin" in principal.roles:
        return True
    return classification in principal.allowed_classifications


def _build_embedder(profile: IndexProfile) -> DenseEmbedder:
    mid = profile.embedding_model_id.strip()
    if mid in ("", "hash", "char-word-ngram-hash-384-baseline"):
        return CharNgramHashEmbedder(dim=384)
    return MultilingualNeuralEmbedder(model_id=mid)  # type: ignore[return-value]


def _build_reranker(profile: IndexProfile) -> CrossEncoderReranker | NoOpReranker | None:
    rid = profile.reranker_model_id.strip()
    if not rid or rid.lower() == "none":
        return None
    return CrossEncoderReranker(model_id=rid)


_LEADING_CODE_RE = re.compile(
    r"^[A-ZÇĞİÖŞÜ]{2,8}[-_/]\d{2,6}(?:[-_/][A-Z0-9]{1,8}|[A-Z]{1,4})?\s+",
    re.IGNORECASE,
)


def _diff_packages(base_pkg: VerifiedDocFlowPackage, target_pkg: VerifiedDocFlowPackage) -> list[PackageDiffEntry]:
    def _to_map(elements: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        counters: dict[tuple[str, str], int] = {}
        for el in elements:
            etype = str(el.get("element_type") or "")
            if etype == "table":
                continue
            sec = "/".join(el.get("section_path") or [])
            tc = el.get("table_cell")
            if etype == "table_cell" and isinstance(tc, dict):
                if int(tc.get("col_index", 0)) == 0 and tc.get("row_headers") and tc.get("raw_value") == tc["row_headers"][0]:
                    continue
                norm_rh = [
                    _LEADING_CODE_RE.sub("", normalize_unicode_punctuation(str(rh))).strip() or str(rh)
                    for rh in (tc.get("row_headers") or [])
                ]
                r_key = "/".join(norm_rh) or f"row_{tc.get('row_index', 0)}"
                c_key = "/".join(tc.get("col_headers") or []) or f"col_{tc.get('col_index', 0)}"
                out[f"cell::{sec}::{r_key}::{c_key}"] = el
            elif etype in ("paragraph", "list_item", "heading"):
                raw_txt = str(el.get("raw_text") or "").strip()
                if not raw_txt:
                    continue
                idx = counters.get((etype, sec), 0)
                counters[(etype, sec)] = idx + 1
                out[f"{etype}::{sec}::#{idx}"] = el
        return out

    b_map = _to_map(base_pkg.elements_raw)
    t_map = _to_map(target_pkg.elements_raw)
    changes: list[PackageDiffEntry] = []

    def _dec(val: Any) -> Decimal | None:
        if val is None or val == "":
            return None
        try:
            return Decimal(str(val))
        except Exception:
            return None

    for k in sorted(set(b_map.keys()) | set(t_map.keys())):
        b = b_map.get(k)
        t = t_map.get(k)
        if b is None and t is not None:
            tc = t.get("table_cell") or {}
            changes.append(
                PackageDiffEntry(
                    change_type="added",
                    key=k,
                    section_path=list(t.get("section_path") or []),
                    after_text=str(t.get("raw_text") or ""),
                    after_numeric=_dec(tc.get("numeric_value")),
                    unit=tc.get("unit"),
                    after_page=int(t["page_number"]),
                )
            )
        elif b is not None and t is None:
            tc = b.get("table_cell") or {}
            changes.append(
                PackageDiffEntry(
                    change_type="removed",
                    key=k,
                    section_path=list(b.get("section_path") or []),
                    before_text=str(b.get("raw_text") or ""),
                    before_numeric=_dec(tc.get("numeric_value")),
                    unit=tc.get("unit"),
                    before_page=int(b["page_number"]),
                )
            )
        elif b is not None and t is not None:
            btc = b.get("table_cell") or {}
            ttc = t.get("table_cell") or {}
            b_num, t_num = _dec(btc.get("numeric_value")), _dec(ttc.get("numeric_value"))
            b_u, t_u = btc.get("unit"), ttc.get("unit")
            if str(b.get("normalized_text")) != str(t.get("normalized_text")) or b_num != t_num or b_u != t_u:
                changes.append(
                    PackageDiffEntry(
                        change_type="modified",
                        key=k,
                        section_path=list(t.get("section_path") or []),
                        before_text=str(b.get("raw_text") or ""),
                        after_text=str(t.get("raw_text") or ""),
                        before_numeric=b_num,
                        after_numeric=t_num,
                        unit=t_u or b_u,
                        before_page=int(b["page_number"]),
                        after_page=int(t["page_number"]),
                    )
                )
    return changes


class RagFlowService:
    """Self-contained RagFlow service managing corpora, DocFlow HTTP sync, snapshots, retrieval, and answers."""

    def __init__(
        self,
        *,
        connector_factory: Callable[[str, str], DocFlowHttpConnector] | None = None,
        docflow_token: str = "dev-tenant-a-admin",
        docflow_transport: httpx.AsyncBaseTransport | None = None,
        index_factory: Callable[[IndexProfile], Any] | None = None,
        providers: dict[str, AnswerProvider] | None = None,
    ) -> None:
        self.docflow_token = docflow_token
        self.docflow_transport = docflow_transport
        self._connector_factory = connector_factory
        self._index_factory = index_factory
        self._providers: dict[str, AnswerProvider] = dict(providers or {})

        self._corpora: dict[UUID, Corpus] = {}
        self._indices_by_corpus: dict[UUID, Any] = {}
        self._rerankers_by_corpus: dict[UUID, Any] = {}
        self._snapshots: dict[UUID, CorpusSnapshot] = {}
        self._jobs: dict[UUID, SyncJob] = {}
        self._packages: dict[UUID, VerifiedDocFlowPackage] = {}
        self._package_profile_hash: dict[tuple[UUID, UUID], str] = {}
        self._citations: dict[UUID, tuple[str, Citation]] = {}  # citation_id -> (tenant_id, Citation)
        self._idempotency: dict[tuple[str, str, str], tuple[str, Any]] = {}
        self._retrieve_cache: dict[str, RetrievalPack] = {}

    def _make_connector(self, base_url: str, caller_token: str | None = None) -> DocFlowHttpConnector:
        tok = caller_token or self.docflow_token
        if self._connector_factory is not None:
            return self._connector_factory(base_url, tok)
        return DocFlowHttpConnector(
            base_url=base_url,
            bearer_token=tok,
            transport=self.docflow_transport,
        )

    def _build_index_for_profile(self, profile: IndexProfile) -> Any:
        if self._index_factory is not None:
            return self._index_factory(profile)
        return HybridSearchIndex(embedder=_build_embedder(profile))

    def _require_write_role(self, principal: Principal) -> None:
        if not any(r in principal.roles for r in ("admin", "engineer", "rag:admin", "rag:write")):
            raise AccessDeniedError("Write permission required for this operation.")

    def _require_corpus(self, principal: Principal, corpus_id: UUID) -> Corpus:
        corpus = self._corpora.get(corpus_id)
        if corpus is None or corpus.tenant_id != principal.tenant_id:
            raise RagServiceError(
                status=404,
                code="CORPUS_NOT_FOUND",
                title="Corpus not found",
                detail=f"Corpus '{corpus_id}' not found.",
            )
        return corpus

    def run_idempotent(
        self,
        tenant_id: str,
        route_key: str,
        idempotency_key: str | None,
        payload: Any,
        fn: Callable[[], Any],
    ) -> tuple[Any, bool]:
        fp = canonical_digest(payload)
        if idempotency_key:
            k = (tenant_id, route_key, idempotency_key)
            if k in self._idempotency:
                prev_fp, prev_val = self._idempotency[k]
                if prev_fp != fp:
                    raise RagServiceError(
                        status=409,
                        code="IDEMPOTENCY_CONFLICT",
                        title="Idempotency key reused with different request body",
                        detail="Idempotency-Key conflict.",
                    )
                return prev_val, False
        result = fn()
        if idempotency_key:
            self._idempotency[(tenant_id, route_key, idempotency_key)] = (fp, result)
        return result, True

    def create_corpus(
        self,
        principal: Principal,
        req: CreateCorpusRequest,
        *,
        idempotency_key: str | None = None,
    ) -> tuple[Corpus, bool]:
        self._require_write_role(principal)

        def _create() -> Corpus:
            corpus = Corpus(
                tenant_id=principal.tenant_id,
                code=req.code,
                title=req.title,
                docflow_base_url=req.docflow_base_url,
                quality_policy=req.quality_policy,
                required_scope_fields=list(req.required_scope_fields),
                index_profile=req.index_profile,
            )
            self._corpora[corpus.corpus_id] = corpus
            self._indices_by_corpus[corpus.corpus_id] = self._build_index_for_profile(corpus.index_profile)
            self._rerankers_by_corpus[corpus.corpus_id] = _build_reranker(corpus.index_profile)
            return corpus

        return self.run_idempotent(
            principal.tenant_id,
            "POST:/v1/corpora",
            idempotency_key,
            req.model_dump(mode="json"),
            _create,
        )

    def list_corpora(self, principal: Principal) -> list[Corpus]:
        return [c for c in self._corpora.values() if c.tenant_id == principal.tenant_id]

    def get_snapshot(self, principal: Principal, corpus_id: UUID, snapshot_id: UUID) -> CorpusSnapshot:
        self._require_corpus(principal, corpus_id)
        snap = self._snapshots.get(snapshot_id)
        if snap is None or snap.corpus_id != corpus_id or snap.tenant_id != principal.tenant_id:
            raise RagServiceError(
                status=404,
                code="SNAPSHOT_NOT_FOUND",
                title="Snapshot not found",
                detail=f"Snapshot '{snapshot_id}' not found in corpus '{corpus_id}'.",
            )
        return snap

    def create_sync_job(
        self,
        principal: Principal,
        corpus_id: UUID,
        req: CreateSyncJobRequest,
        *,
        idempotency_key: str | None = None,
    ) -> tuple[SyncJob, bool]:
        self._require_write_role(principal)
        self._require_corpus(principal, corpus_id)

        # Reject concurrent running/queued sync jobs on the same corpus
        for j in self._jobs.values():
            if j.corpus_id == corpus_id and j.status in ("queued", "running") and not idempotency_key:
                return j, False

        def _make_job() -> SyncJob:
            job = SyncJob(corpus_id=corpus_id, tenant_id=principal.tenant_id, status="queued")
            self._jobs[job.job_id] = job
            return job

        return self.run_idempotent(
            principal.tenant_id,
            f"POST:/v1/corpora/{corpus_id}/sync-jobs",
            idempotency_key,
            req.model_dump(mode="json"),
            _make_job,
        )

    def get_sync_job(self, principal: Principal, job_id: UUID) -> SyncJob:
        job = self._jobs.get(job_id)
        if job is None or job.tenant_id != principal.tenant_id:
            raise RagServiceError(
                status=404,
                code="SYNC_JOB_NOT_FOUND",
                title="Sync job not found",
                detail=f"Sync job '{job_id}' not found.",
            )
        return job

    async def execute_sync_job(
        self,
        job_id: UUID,
        req: CreateSyncJobRequest,
        *,
        caller_token: str | None = None,
    ) -> SyncJob:
        job = self._jobs[job_id]
        corpus = self._corpora[job.corpus_id]
        job = job.model_copy(update={"status": "running", "updated_at": datetime.now(timezone.utc)})
        self._jobs[job_id] = job

        connector = self._make_connector(corpus.docflow_base_url, caller_token)
        profile_hash = corpus.index_profile.profile_hash()
        idx = self._indices_by_corpus[corpus.corpus_id]

        prev_snap = self._snapshots.get(corpus.active_snapshot_id) if corpus.active_snapshot_id else None
        next_map: dict[str, str] = dict(prev_snap.source_package_map) if prev_snap else {}

        imported = 0
        skipped = 0
        quarantined: list[UUID] = []
        removed: list[UUID] = []

        try:
            if req.package_ids:
                targets: list[tuple[UUID, dict[str, Any] | None]] = [(pid, None) for pid in req.package_ids]
                active_source_ids: set[str] | None = None
            else:
                sources = await connector.list_all_sources()
                active_source_ids = {str(s["source_id"]) for s in sources}
                targets = [
                    (UUID(str(s["latest_package_id"])), s)
                    for s in sources
                    if s.get("latest_package_id")
                ]

            for pkg_id, src_hint in targets:
                if (
                    src_hint is not None
                    and next_map.get(str(src_hint["source_id"])) == str(pkg_id)
                    and self._package_profile_hash.get((corpus.corpus_id, pkg_id)) == profile_hash
                ):
                    skipped += 1
                    continue

                verified = await connector.fetch_and_verify_package(
                    tenant_id=corpus.tenant_id,
                    package_id=pkg_id,
                    source_record=src_hint,
                )

                if verified.quality_status == "needs_review":
                    if corpus.quality_policy == "block":
                        raise DocFlowSyncError(
                            "PACKAGE_NEEDS_REVIEW",
                            f"Package {pkg_id} has quality_status=needs_review under 'block' policy.",
                        )
                    if corpus.quality_policy == "quarantine":
                        quarantined.append(pkg_id)
                        continue

                # Idempotently index package vectors only if not already indexed under this profile_hash
                if self._package_profile_hash.get((corpus.corpus_id, pkg_id)) != profile_hash:
                    # Allow flagged elements to be searchable when policy == "allow_flagged"
                    elements_to_index = verified.enriched_elements
                    if corpus.quality_policy == "allow_flagged":
                        elements_to_index = [
                            el.model_copy(
                                update={"quality_flags": [f for f in el.quality_flags if f != "needs_review"] + ["flagged_review"]}
                            )
                            for el in elements_to_index
                        ]
                    idx.index_run(pkg_id, elements_to_index)
                    self._package_profile_hash[(corpus.corpus_id, pkg_id)] = profile_hash

                self._packages[pkg_id] = verified
                next_map[str(verified.source_id)] = str(pkg_id)
                imported += 1

            if req.reconcile_deletions and active_source_ids is not None:
                for sid in list(next_map.keys()):
                    if sid not in active_source_ids:
                        next_map.pop(sid, None)
                        removed.append(UUID(sid))

            # Verify zero mixed embedding profiles across all packages in the new snapshot
            for pid_str in next_map.values():
                rec_hash = self._package_profile_hash.get((corpus.corpus_id, UUID(pid_str)))
                if rec_hash != profile_hash:
                    raise MixedIndexProfileError(
                        f"Package {pid_str} profile hash {rec_hash} != corpus profile {profile_hash}"
                    )

            snap = CorpusSnapshot(
                corpus_id=corpus.corpus_id,
                tenant_id=corpus.tenant_id,
                parent_snapshot_id=corpus.active_snapshot_id,
                source_package_map=next_map,
                index_profile_hash=profile_hash,
                manifest_digest=canonical_digest(next_map),
            )
            self._snapshots[snap.snapshot_id] = snap
            self._corpora[corpus.corpus_id] = corpus.model_copy(update={"active_snapshot_id": snap.snapshot_id})

            done = job.model_copy(
                update={
                    "status": "succeeded",
                    "imported_packages": imported,
                    "skipped_existing_packages": skipped,
                    "quarantined_packages": quarantined,
                    "removed_sources": removed,
                    "produced_snapshot_id": snap.snapshot_id,
                    "updated_at": datetime.now(timezone.utc),
                }
            )
            self._jobs[job_id] = done
            return done

        except Exception as exc:
            code = getattr(exc, "code", type(exc).__name__.upper())
            failed = job.model_copy(
                update={
                    "status": "failed",
                    "error_code": str(code),
                    "error_detail": str(exc)[:300],
                    "updated_at": datetime.now(timezone.utc),
                }
            )
            self._jobs[job_id] = failed
            return failed

    def reindex_corpus_from_cached_packages(
        self,
        principal: Principal,
        corpus_id: UUID,
        new_profile: IndexProfile,
    ) -> CorpusSnapshot:
        """Rebuild corpus index under a new embedding/index profile WITHOUT re-running DocFlow OCR!"""
        self._require_write_role(principal)
        corpus = self._require_corpus(principal, corpus_id)
        cur_snap = self._snapshots.get(corpus.active_snapshot_id) if corpus.active_snapshot_id else None
        cur_map = dict(cur_snap.source_package_map) if cur_snap else {}

        new_idx = self._build_index_for_profile(new_profile)
        new_hash = new_profile.profile_hash()
        for pid_str in cur_map.values():
            pid = UUID(pid_str)
            pkg = self._packages[pid]
            els = pkg.enriched_elements
            if corpus.quality_policy == "allow_flagged":
                els = [
                    el.model_copy(
                        update={"quality_flags": [f for f in el.quality_flags if f != "needs_review"] + ["flagged_review"]}
                    )
                    for el in els
                ]
            new_idx.index_run(pid, els)
            self._package_profile_hash[(corpus_id, pid)] = new_hash

        snap = CorpusSnapshot(
            corpus_id=corpus_id,
            tenant_id=corpus.tenant_id,
            parent_snapshot_id=corpus.active_snapshot_id,
            source_package_map=cur_map,
            index_profile_hash=new_hash,
            manifest_digest=canonical_digest(cur_map),
        )
        self._indices_by_corpus[corpus_id] = new_idx
        self._rerankers_by_corpus[corpus_id] = _build_reranker(new_profile)
        self._snapshots[snap.snapshot_id] = snap
        self._corpora[corpus_id] = corpus.model_copy(
            update={"index_profile": new_profile, "active_snapshot_id": snap.snapshot_id}
        )
        return snap

    def remove_source_from_corpus(self, principal: Principal, corpus_id: UUID, source_id: UUID) -> CorpusSnapshot:
        self._require_write_role(principal)
        corpus = self._require_corpus(principal, corpus_id)
        cur_snap = self._snapshots.get(corpus.active_snapshot_id) if corpus.active_snapshot_id else None
        if cur_snap is None or str(source_id) not in cur_snap.source_package_map:
            raise RagServiceError(
                status=404,
                code="SOURCE_NOT_IN_CORPUS",
                title="Source not in corpus",
                detail=f"Source '{source_id}' is not active in corpus '{corpus_id}'.",
            )
        next_map = dict(cur_snap.source_package_map)
        removed_pkg = UUID(next_map.pop(str(source_id)))
        idx = self._indices_by_corpus[corpus_id]
        if hasattr(idx, "delete_runs"):
            idx.delete_runs({removed_pkg})
        elif hasattr(idx, "_by_run"):
            idx._by_run.pop(removed_pkg, None)

        snap = CorpusSnapshot(
            corpus_id=corpus_id,
            tenant_id=corpus.tenant_id,
            parent_snapshot_id=cur_snap.snapshot_id,
            source_package_map=next_map,
            index_profile_hash=corpus.index_profile.profile_hash(),
            manifest_digest=canonical_digest(next_map),
        )
        self._snapshots[snap.snapshot_id] = snap
        self._corpora[corpus_id] = corpus.model_copy(update={"active_snapshot_id": snap.snapshot_id})
        self._retrieve_cache.clear()
        return snap

    def _filter_eligible_packages(
        self,
        *,
        principal: Principal,
        corpus: Corpus,
        snapshot: CorpusSnapshot,
        req: RetrieveRequest,
    ) -> tuple[set[UUID], bool, list[str], list[str], set[str]]:
        """Pre-retrieval ACL, required scope, and optional revision/`as_of` filtering."""
        missing_fields: list[str] = []
        scope_dump = req.scope.model_dump(mode="json")
        for req_field in corpus.required_scope_fields:
            if not scope_dump.get(req_field):
                missing_fields.append(req_field)
        if missing_fields:
            return set(), True, missing_fields, [], set()

        eligible: list[VerifiedDocFlowPackage] = []
        warnings: list[str] = []
        operational_valid = True
        ref_date = req.effective_date or datetime.now(timezone.utc).date()

        for pid_str in snapshot.source_package_map.values():
            pkg = self._packages.get(UUID(pid_str))
            if pkg is None:
                continue
            if not _can_read_classification(principal, pkg.classification):
                continue
            if pkg.quality_status == "needs_review":
                operational_valid = False
                if "INCLUDES_NEEDS_REVIEW_PACKAGE" not in warnings:
                    warnings.append("INCLUDES_NEEDS_REVIEW_PACKAGE")

            rev_meta = pkg.revision_metadata or {}
            if rev_meta:
                fam_code = str(rev_meta.get("family_code") or "").upper()
                if req.scope.family_code and fam_code and fam_code != req.scope.family_code.upper():
                    continue
                status = str(rev_meta.get("status") or "approved").lower()
                if req.mode == "revision":
                    if req.revision_label and str(rev_meta.get("revision_label")) != req.revision_label:
                        continue
                    if status != "approved":
                        operational_valid = False
                        warnings.append(f"NON_OPERATIONAL_REVISION:{status.upper()}")
                else:
                    # current or as_of
                    if status in ("draft", "withdrawn"):
                        continue
                    vf = date.fromisoformat(rev_meta["valid_from"]) if rev_meta.get("valid_from") else None
                    vt = date.fromisoformat(rev_meta["valid_to"]) if rev_meta.get("valid_to") else None
                    if vf and ref_date < vf:
                        continue
                    if vt and ref_date >= vt:
                        continue
                    if req.mode == "current" and status != "approved":
                        continue

                    # Check variant / product_code applicability if declared
                    variants = rev_meta.get("variants")
                    if isinstance(variants, list) and variants:
                        if not req.scope.variant:
                            missing_fields.append("variant")
                            continue
                        if req.scope.variant.upper() not in [str(v).upper() for v in variants]:
                            continue

            eligible.append(pkg)

        if missing_fields and not eligible:
            return set(), operational_valid, sorted(set(missing_fields)), warnings, set()

        # Supersession & equal-authority tie tracking within each family_code
        superseded_labels: set[tuple[str, str]] = set()
        by_fam: dict[str, list[VerifiedDocFlowPackage]] = {}
        for pkg in eligible:
            rm = pkg.revision_metadata or {}
            fc = str(rm.get("family_code") or "").upper()
            if fc:
                by_fam.setdefault(fc, []).append(pkg)
                sup = rm.get("supersedes_revision_label")
                if sup:
                    superseded_labels.add((fc, str(sup)))

        final_ids: set[UUID] = set()
        tie_families: set[str] = set()
        for pkg in eligible:
            rm = pkg.revision_metadata or {}
            fc = str(rm.get("family_code") or "").upper()
            rl = str(rm.get("revision_label") or "")
            if fc and rl and (fc, rl) in superseded_labels and req.mode in ("current", "as_of"):
                continue
            final_ids.add(pkg.package_id)

        for fc, fam_pkgs in by_fam.items():
            surviving = [p for p in fam_pkgs if p.package_id in final_ids]
            if len(surviving) >= 2 and req.mode in ("current", "as_of"):
                tie_families.add(fc)

        return final_ids, operational_valid, [], warnings, tie_families

    def retrieve(self, principal: Principal, req: RetrieveRequest) -> RetrievalPack:
        t0 = time.perf_counter()
        corpus = self._require_corpus(principal, req.corpus_id)

        snap_id = req.snapshot_id or corpus.active_snapshot_id
        if snap_id is None:
            return RetrievalPack(
                status="insufficient_evidence",
                corpus_id=corpus.corpus_id,
                snapshot_id=None,
                warnings=["NO_ACTIVE_SNAPSHOT"],
            )
        snapshot = self.get_snapshot(principal, corpus.corpus_id, snap_id)

        cache_key = canonical_digest(
            {
                "tenant": principal.tenant_id,
                "roles": sorted(principal.roles),
                "cls": sorted(principal.allowed_classifications),
                "snapshot_id": str(snapshot.snapshot_id),
                "req": req.model_dump(mode="json"),
            }
        )
        cached = self._retrieve_cache.get(cache_key)
        if cached is not None:
            return cached.model_copy(deep=True)

        eligible_pkg_ids, op_valid, missing_fields, warnings, tie_families = self._filter_eligible_packages(
            principal=principal,
            corpus=corpus,
            snapshot=snapshot,
            req=req,
        )
        if missing_fields:
            return RetrievalPack(
                status="needs_context",
                corpus_id=corpus.corpus_id,
                snapshot_id=snapshot.snapshot_id,
                operational_valid=op_valid,
                missing_context_fields=missing_fields,
                warnings=warnings,
            )
        if not eligible_pkg_ids:
            return RetrievalPack(
                status="insufficient_evidence",
                corpus_id=corpus.corpus_id,
                snapshot_id=snapshot.snapshot_id,
                operational_valid=op_valid,
                warnings=warnings,
            )

        # Always fetch candidate_k >= 30 so reranking and conflict detection are invariant to caller's top_k!
        candidate_k = max(req.top_k, 30)
        idx = self._indices_by_corpus[corpus.corpus_id]
        candidates = idx.search(
            tenant_id=principal.tenant_id,
            eligible_run_ids=eligible_pkg_ids,
            query=req.query,
            top_k=candidate_k,
            mode="hybrid",
        )

        reranker = self._rerankers_by_corpus.get(corpus.corpus_id)
        if reranker is not None and candidates:
            candidates = reranker.rerank(
                req.query,
                candidates,
                eligible_run_ids=eligible_pkg_ids,
                top_k=candidate_k,
            )

        # Calibrated relevance floor against out-of-domain queries
        q_tokens = set(tokenize_lexical(req.query))
        uses_e5 = "e5" in corpus.index_profile.embedding_model_id.lower()
        min_dense = 0.84 if uses_e5 else 0.45
        filtered_cands = []
        for c in candidates:
            has_lex = bool(q_tokens & set(tokenize_lexical(c.element.normalized_text)))
            has_exact = c.exact_id_rank is not None
            has_dense = (c.dense_score or 0.0) >= min_dense
            if has_lex or has_exact or has_dense:
                filtered_cands.append(c)

        if not filtered_cands:
            return RetrievalPack(
                status="insufficient_evidence",
                corpus_id=corpus.corpus_id,
                snapshot_id=snapshot.snapshot_id,
                operational_valid=op_valid,
                warnings=warnings,
            )

        # Conflict check over top >= 10 candidates BEFORE slicing to req.top_k!
        is_conflict = False
        if tie_families:
            seen_values_by_fam: dict[str, dict[UUID, set[str]]] = {}
            for c in filtered_cands[: max(req.top_k, 10)]:
                pkg = self._packages[c.element.ingestion_run_id]
                fc = str((pkg.revision_metadata or {}).get("family_code") or "").upper()
                if fc in tie_families:
                    val_sig = None
                    if c.element.table_cell and c.element.table_cell.numeric_value is not None:
                        val_sig = f"{c.element.table_cell.numeric_value}:{c.element.table_cell.unit}"
                    else:
                        inum, iunit, _, _ = extract_inline_spec_numeric_unit(c.element.raw_text)
                        if inum is not None:
                            val_sig = f"{inum}:{iunit}"
                    if val_sig:
                        seen_values_by_fam.setdefault(fc, {}).setdefault(pkg.package_id, set()).add(val_sig)
            for fam_pkg_vals in seen_values_by_fam.values():
                if len(fam_pkg_vals) >= 2:
                    distinct_sets = {frozenset(v) for v in fam_pkg_vals.values()}
                    if len(distinct_sets) >= 2:
                        is_conflict = True
                        warnings = list(warnings) + ["EQUAL_AUTHORITY_CONFLICT"]
                        break

        # Assemble token-budgeted context blocks + rich sub-page bbox citations
        citations: list[Citation] = []
        blocks: list[ContextBlock] = []
        tokens_used = 0
        limit_count = max(req.top_k, 2) if is_conflict else req.top_k

        for c in filtered_cands:
            if len(citations) >= limit_count:
                break
            pkg = self._packages[c.element.ingestion_run_id]
            ch_raw = pkg.chunk_by_element_id[c.element.evidence_id]
            cid_str = str(ch_raw["chunk_id"])
            rev_lbl = str((pkg.revision_metadata or {}).get("revision_label") or "") or None
            header = " > ".join(
                [x for x in [pkg.filename, rev_lbl, f"p.{c.element.page_number}", *c.element.section_path] if x]
            )
            block_txt = f"[{header}]\n{c.element.raw_text}"
            est = _estimate_tokens(block_txt)
            if blocks and (tokens_used + est) > req.max_context_tokens:
                continue

            citation_id = uuid4()
            cit = Citation(
                citation_id=citation_id,
                source_id=pkg.source_id,
                package_id=pkg.package_id,
                chunk_id=cid_str,
                filename=pkg.filename,
                page_number=c.element.page_number,
                printed_page_label=pkg.printed_label_by_page.get(c.element.page_number),
                section_path=list(c.element.section_path),
                element_ids=[UUID(str(x)) for x in ch_raw["element_ids"]],
                bboxes=pkg.element_bboxes_by_chunk.get(cid_str, []),
                quote=c.element.raw_text,
                score=round(float(c.score), 6),
                revision_label=rev_lbl,
                quality_flags=list(c.element.quality_flags),
                preview_url=f"/v1/citations/{citation_id}/preview",
            )
            self._citations[citation_id] = (principal.tenant_id, cit)
            citations.append(cit)
            blocks.append(ContextBlock(citation_id=citation_id, header=header, text=c.element.raw_text, token_estimate=est))
            tokens_used += est

        pack = RetrievalPack(
            status="conflict" if is_conflict else "ok",
            corpus_id=corpus.corpus_id,
            snapshot_id=snapshot.snapshot_id,
            operational_valid=(op_valid and not is_conflict),
            warnings=warnings,
            tokens_used=tokens_used,
            context_blocks=blocks,
            citations=citations,
            diagnostics={
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "eligible_packages": len(eligible_pkg_ids),
                "candidates_evaluated": len(filtered_cands),
            },
        )
        self._retrieve_cache[cache_key] = pack.model_copy(deep=True)
        return pack

    def expand_citation(self, principal: Principal, citation_id: UUID, *, window: int = 1) -> ExpandedCitation:
        rec = self._citations.get(citation_id)
        if rec is None or rec[0] != principal.tenant_id:
            raise RagServiceError(
                status=404,
                code="CITATION_NOT_FOUND",
                title="Citation not found",
                detail=f"Citation '{citation_id}' not found.",
            )
        cit = rec[1]
        pkg = self._packages.get(cit.package_id)
        if pkg is None or not _can_read_classification(principal, pkg.classification):
            raise RagServiceError(status=404, code="PACKAGE_UNAVAILABLE", title="Package unavailable", detail="Not accessible.")

        target_eids = {str(e) for e in cit.element_ids}
        linked_els = [e for e in pkg.elements_raw if str(e["element_id"]) in target_eids]
        idx_map = {str(ch["chunk_id"]): i for i, ch in enumerate(pkg.chunks_raw)}
        pos = idx_map.get(cit.chunk_id, 0)
        lo, hi = max(0, pos - window), min(len(pkg.chunks_raw), pos + window + 1)
        neighbors = [pkg.chunks_raw[i] for i in range(lo, hi) if i != pos]
        return ExpandedCitation(citation=cit, elements=linked_els, neighbor_chunks=neighbors)

    async def get_citation_preview(
        self,
        principal: Principal,
        citation_id: UUID,
        *,
        caller_token: str | None = None,
    ) -> bytes:
        expanded = self.expand_citation(principal, citation_id, window=0)
        cit = expanded.citation
        # Locate corpus base URL
        base_url = "http://127.0.0.1:14000"
        for c in self._corpora.values():
            if c.tenant_id == principal.tenant_id:
                base_url = c.docflow_base_url
                break
        connector = self._make_connector(base_url, caller_token)
        return await connector.fetch_page_preview(cit.source_id, cit.page_number)

    def compare_packages(self, principal: Principal, req: ComparePackagesRequest) -> ComparePackagesResponse:
        self._require_corpus(principal, req.corpus_id)
        b_pkg = self._packages.get(req.base_package_id)
        t_pkg = self._packages.get(req.target_package_id)
        if b_pkg is None or t_pkg is None:
            raise RagServiceError(
                status=404,
                code="PACKAGE_NOT_FOUND",
                title="Package not found in RagFlow",
                detail="Both base_package_id and target_package_id must be synced into the corpus.",
            )
        if not _can_read_classification(principal, b_pkg.classification) or not _can_read_classification(
            principal, t_pkg.classification
        ):
            raise AccessDeniedError("Insufficient clearance to compare these packages.")

        changes = _diff_packages(b_pkg, t_pkg)
        op_valid = b_pkg.quality_status == "ready" and t_pkg.quality_status == "ready"
        return ComparePackagesResponse(
            corpus_id=req.corpus_id,
            base_package_id=req.base_package_id,
            target_package_id=req.target_package_id,
            operational_valid=op_valid,
            changes=changes,
        )

    def answer(self, principal: Principal, req: AnswerRequest) -> AnswerResponse:
        pack = self.retrieve(principal, req)
        if pack.status != "ok" or not pack.citations:
            return AnswerResponse(**pack.model_dump(), claims=[], provider_id=req.provider, model_id="none")

        anchors = [
            EvidenceAnchor(
                evidence_id=c.citation_id,
                family_id=c.source_id,
                revision_id=c.package_id,
                revision_label=c.revision_label or "PKG",
                revision_status="approved",
                page_number=c.page_number,
                bbox=c.bboxes[0] if c.bboxes else None,
                section_path=c.section_path,
                element_type="paragraph",
                raw_text=c.quote,
                score=c.score,
                quality_flags=c.quality_flags,
            )
            for c in pack.citations
        ]
        classifications = [self._packages[c.package_id].classification for c in pack.citations]

        if req.provider == "extractive":
            top = pack.citations[0]
            inum, iunit, _, icunit = extract_inline_spec_numeric_unit(top.quote)
            # Also check table_cell numeric value if linked
            pkg = self._packages[top.package_id]
            if inum is None:
                for el in pkg.elements_raw:
                    if str(el["element_id"]) in {str(x) for x in top.element_ids} and el.get("table_cell"):
                        tc = el["table_cell"]
                        if tc.get("numeric_value") is not None:
                            inum = Decimal(str(tc["numeric_value"]))
                            iunit = tc.get("unit")
                            icunit = tc.get("canonical_unit") or iunit
                            break
            claim = Claim(
                text=top.quote,
                evidence_ids=[top.citation_id],
                verification_status="verified_exact" if inum is not None else "verified_extractive",
                numeric_value=inum,
                unit=iunit,
                canonical_unit=icunit,
            )
            return AnswerResponse(
                **pack.model_dump(),
                claims=[claim],
                provider_id="extractive",
                model_id="deterministic-extractive-v1",
            )

        provider = self._providers.get(req.provider)
        if provider is None:
            raise RagServiceError(
                status=422,
                code="PROVIDER_NOT_CONFIGURED",
                title="Synthesis provider not configured",
                detail=f"Provider '{req.provider}' is not enabled on this server.",
            )
        prov_res = provider.synthesize(
            query=req.query,
            evidence=anchors,
            tenant_id=principal.tenant_id,
            snapshot_id=str(pack.snapshot_id),
            cloud_opt_in=req.cloud_opt_in,
            classifications=classifications,
        )
        verified_claims, rejected = verify_provider_claims(prov_res.claims, anchors)
        warns = list(pack.warnings) + rejected
        if not verified_claims:
            return AnswerResponse(
                **pack.model_copy(update={"status": "insufficient_evidence", "warnings": warns}).model_dump(),
                claims=[],
                provider_id=prov_res.provider_name,
                model_id=prov_res.model_id,
            )
        return AnswerResponse(
            **pack.model_copy(update={"warnings": warns}).model_dump(),
            claims=verified_claims,
            provider_id=prov_res.provider_name,
            model_id=prov_res.model_id,
        )
