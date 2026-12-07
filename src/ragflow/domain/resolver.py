"""Deterministic Revision & Applicability Resolver (executes strictly BEFORE retrieval)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from uuid import UUID

from ragflow.domain.acl import check_family_access
from ragflow.domain.models import (
    ApplicabilityScope,
    DocumentFamily,
    DocumentRevision,
    IndexSnapshot,
    Principal,
    QueryMode,
    QueryScopeInput,
    ResponseStatus,
    RevisionStatusEvent,
)


@dataclass
class ResolutionResult:
    eligible_revisions: list[DocumentRevision] = field(default_factory=list)
    eligible_ingestion_runs: dict[UUID, UUID] = field(default_factory=dict)  # revision_id -> run_id
    status_override: ResponseStatus | None = None
    operational_valid: bool = True
    missing_context_fields: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    rejected_reasons: dict[str, str] = field(default_factory=dict)  # str(revision_id) -> reason
    authority_tie_families: list[UUID] = field(default_factory=list)


def _scope_matches(
    rev_scope: ApplicabilityScope,
    query_scope: QueryScopeInput,
) -> tuple[bool, list[str], str]:
    """Check applicability scope against caller context.

    Returns (matches, ambiguous_dimensions, reject_reason).
    - If rev_scope.scope_known is False -> never auto-eligible.
    - If a revision restricts a dimension (e.g. variants=['AX-200A']) and caller omits that
      dimension, it is recorded in ambiguous_dimensions so multi-variant ambiguity triggers needs_context.
    """
    if not rev_scope.scope_known:
        return False, [], "unknown_applicability_scope"

    ambiguous: list[str] = []

    if rev_scope.product_codes is not None:
        if len(rev_scope.product_codes) == 0:
            return False, [], "empty_product_scope"
        if query_scope.product_code is not None:
            if query_scope.product_code not in rev_scope.product_codes:
                return False, [], "product_code_mismatch"
        else:
            ambiguous.append("product_code")

    if rev_scope.variants is not None:
        if len(rev_scope.variants) == 0:
            return False, [], "empty_variant_scope"
        if query_scope.variant is not None:
            if query_scope.variant not in rev_scope.variants:
                return False, [], "variant_mismatch"
        else:
            ambiguous.append("variant")

    if rev_scope.regions is not None:
        if len(rev_scope.regions) == 0:
            return False, [], "empty_region_scope"
        if query_scope.region is not None:
            if query_scope.region not in rev_scope.regions:
                return False, [], "region_mismatch"
        else:
            ambiguous.append("region")

    if rev_scope.serial_prefixes is not None:
        if len(rev_scope.serial_prefixes) == 0:
            return False, [], "empty_serial_scope"
        if query_scope.serial_number is not None:
            if not any(query_scope.serial_number.startswith(pref) for pref in rev_scope.serial_prefixes):
                return False, [], "serial_prefix_mismatch"
        else:
            ambiguous.append("serial_number")

    return True, ambiguous, ""


def _in_validity_window(rev: DocumentRevision, ref_date: date) -> tuple[bool, str]:
    if rev.valid_from is None:
        return False, "unknown_valid_from"
    if ref_date < rev.valid_from:
        return False, "not_yet_valid"
    if rev.valid_to is not None and ref_date >= rev.valid_to:
        return False, "expired_valid_to"
    return True, ""


def _was_approved_as_of(
    rev: DocumentRevision,
    events: list[RevisionStatusEvent],
    as_of_date: date,
) -> tuple[bool, str]:
    """Verify historical approval on `as_of_date` from immutable status events (never inferred solely from today)."""
    if rev.retroactive_withdrawn:
        return False, "retroactive_withdrawn"
    if not events:
        return False, "missing_historical_approval_evidence"

    ordered = sorted(events, key=lambda e: e.effective_at)
    for ev in ordered:
        if ev.status == "withdrawn" and ev.retroactive_invalidate:
            return False, "retroactive_withdrawn_event"

    # Determine effective lifecycle status up to end of as_of_date (UTC)
    approved_seen = False
    active_status = "unknown"
    for ev in ordered:
        ev_date = ev.effective_at.astimezone(timezone.utc).date()
        if ev_date <= as_of_date:
            active_status = ev.status
            if ev.status == "approved":
                approved_seen = True

    if not approved_seen:
        return False, "not_approved_on_effective_date"
    if active_status in ("withdrawn", "draft", "unknown"):
        return False, f"historical_status_{active_status}"
    # Note: if active_status became "superseded" on/before as_of_date, supersession logic handles whether
    # the superseding revision applies to the caller's scope!
    return True, ""


class RevisionApplicabilityResolver:
    """Resolves eligible document revisions inside a pinned IndexSnapshot prior to retrieval."""

    def resolve(
        self,
        *,
        principal: Principal,
        snapshot: IndexSnapshot | None,
        families: dict[UUID, DocumentFamily],
        revisions: dict[UUID, DocumentRevision],
        status_events: dict[UUID, list[RevisionStatusEvent]],
        mode: QueryMode,
        query_scope: QueryScopeInput,
        reference_date: date | None = None,
        explicit_revision_id: UUID | None = None,
        compare_revision_ids: tuple[UUID, UUID] | None = None,
    ) -> ResolutionResult:
        res = ResolutionResult()
        today = reference_date or datetime.now(timezone.utc).date()

        if snapshot is None or snapshot.status != "published":
            res.status_override = "insufficient_evidence"
            res.warnings.append("NO_PUBLISHED_SNAPSHOT")
            return res

        if snapshot.tenant_id != principal.tenant_id:
            res.status_override = "insufficient_evidence"
            res.warnings.append("SNAPSHOT_TENANT_MISMATCH")
            return res

        published_runs: dict[UUID, UUID] = {
            UUID(rev_k): UUID(run_v) for rev_k, run_v in snapshot.revision_run_map.items()
        }

        # Mode 1: Explicit single revision inspection
        if mode == "revision":
            if explicit_revision_id is None:
                res.status_override = "needs_context"
                res.missing_context_fields.append("revision_id")
                return res
            rev = revisions.get(explicit_revision_id)
            fam = families.get(rev.family_id) if rev else None
            if rev is None or fam is None or not check_family_access(principal, fam):
                res.status_override = "insufficient_evidence"
                res.rejected_reasons[str(explicit_revision_id)] = "acl_denied_or_not_found"
                return res
            if explicit_revision_id not in published_runs:
                res.status_override = "insufficient_evidence"
                res.rejected_reasons[str(explicit_revision_id)] = "not_in_published_snapshot"
                return res
            res.eligible_revisions.append(rev)
            res.eligible_ingestion_runs[rev.revision_id] = published_runs[rev.revision_id]
            if rev.status != "approved" or rev.retroactive_withdrawn:
                res.operational_valid = False
                res.warnings.append(f"NON_OPERATIONAL_STATUS:{rev.status.upper()}")
            return res

        # Mode 2: Explicit compare between two revisions
        if mode == "compare":
            if compare_revision_ids is None:
                res.status_override = "needs_context"
                res.missing_context_fields.append("compare_revision_ids")
                return res
            for cid in compare_revision_ids:
                rev = revisions.get(cid)
                fam = families.get(rev.family_id) if rev else None
                if rev is None or fam is None or not check_family_access(principal, fam):
                    res.status_override = "insufficient_evidence"
                    res.rejected_reasons[str(cid)] = "acl_denied_or_not_found"
                    return res
                if cid not in published_runs:
                    res.status_override = "insufficient_evidence"
                    res.rejected_reasons[str(cid)] = "not_in_published_snapshot"
                    return res
                res.eligible_revisions.append(rev)
                res.eligible_ingestion_runs[rev.revision_id] = published_runs[cid]
                if rev.status != "approved":
                    res.operational_valid = False
                    res.warnings.append(f"COMPARE_INCLUDES_{rev.status.upper()}:{rev.revision_label}")
            return res

        # Modes 3 & 4: `current` and `as_of`
        # Step A: Filter families by ACL and optional family filter
        allowed_family_ids: set[UUID] = set()
        for fid, fam in families.items():
            if not check_family_access(principal, fam):
                continue
            if query_scope.family_id is not None and fid != query_scope.family_id:
                continue
            if query_scope.family_code is not None and fam.code != query_scope.family_code:
                continue
            allowed_family_ids.add(fid)

        # Group candidate revisions by family
        candidates_by_family: dict[UUID, list[tuple[DocumentRevision, list[str]]]] = {}
        unknown_scope_or_date_seen = False

        for rev_id, run_id in published_runs.items():
            rev = revisions.get(rev_id)
            if rev is None:
                continue
            if rev.family_id not in allowed_family_ids:
                res.rejected_reasons[str(rev_id)] = "acl_or_family_filtered"
                continue

            if mode == "current":
                if rev.retroactive_withdrawn or rev.status != "approved":
                    res.rejected_reasons[str(rev_id)] = f"status_{rev.status}"
                    continue
                win_ok, win_reason = _in_validity_window(rev, today)
                if not win_ok:
                    res.rejected_reasons[str(rev_id)] = win_reason
                    if win_reason == "unknown_valid_from":
                        unknown_scope_or_date_seen = True
                    continue
            elif mode == "as_of":
                hist_ok, hist_reason = _was_approved_as_of(
                    rev, status_events.get(rev_id, []), today
                )
                if not hist_ok:
                    res.rejected_reasons[str(rev_id)] = hist_reason
                    if hist_reason == "missing_historical_approval_evidence":
                        unknown_scope_or_date_seen = True
                    continue
                win_ok, win_reason = _in_validity_window(rev, today)
                if not win_ok:
                    res.rejected_reasons[str(rev_id)] = win_reason
                    if win_reason == "unknown_valid_from":
                        unknown_scope_or_date_seen = True
                    continue

            scope_ok, ambiguous_dims, scope_reason = _scope_matches(rev.applicability, query_scope)
            if not scope_ok:
                res.rejected_reasons[str(rev_id)] = scope_reason
                if scope_reason == "unknown_applicability_scope":
                    unknown_scope_or_date_seen = True
                continue

            candidates_by_family.setdefault(rev.family_id, []).append((rev, ambiguous_dims))

        # Step B: Per-family supersession, missing-context detection, and authority resolution
        for fid, entries in candidates_by_family.items():
            # Detect missing context BEFORE supersession collapses restricted variants into base revisions!
            # Example: R1 (general AX-200) + R2 (supersedes R1 ONLY for variant AX-200A).
            # If user didn't provide `variant`, applying R1 or R2 blindly is unsafe -> needs_context!
            all_ambiguous_dims: set[str] = set()
            for _, dims in entries:
                all_ambiguous_dims.update(dims)
            if all_ambiguous_dims:
                for dim in sorted(all_ambiguous_dims):
                    if dim not in res.missing_context_fields:
                        res.missing_context_fields.append(dim)
                res.status_override = "needs_context"
                res.warnings.append(f"AMBIGUOUS_APPLICABILITY_SCOPE:{','.join(sorted(all_ambiguous_dims))}")
                continue

            # Now all remaining entries strictly match the caller's provided context -> apply transitive supersession
            active_ids = {rev.revision_id for rev, _ in entries}
            superseded_ids: set[UUID] = set()
            for rev, _ in entries:
                visited: set[UUID] = {rev.revision_id}
                ancestor_id = rev.supersedes_revision_id
                while ancestor_id is not None and ancestor_id not in visited:
                    visited.add(ancestor_id)
                    if ancestor_id in active_ids:
                        superseded_ids.add(ancestor_id)
                    ancestor_obj = revisions.get(ancestor_id)
                    ancestor_id = ancestor_obj.supersedes_revision_id if ancestor_obj else None

            surviving = [rev for rev, _ in entries if rev.revision_id not in superseded_ids]
            for sid in superseded_ids:
                res.rejected_reasons[str(sid)] = "superseded_by_active_revision"

            if not surviving:
                continue

            if len(surviving) > 1:
                # Check authority ranks
                if any(r.authority_rank is None for r in surviving):
                    res.status_override = "conflict"
                    res.warnings.append(f"UNKNOWN_AUTHORITY_RANK_IN_FAMILY:{fid}")
                    for r in surviving:
                        res.rejected_reasons[str(r.revision_id)] = "unknown_authority_rank_conflict"
                    continue
                top_rank = max(r.authority_rank or 0 for r in surviving)
                top_revs = [r for r in surviving if r.authority_rank == top_rank]
                for r in surviving:
                    if r.authority_rank != top_rank:
                        res.rejected_reasons[str(r.revision_id)] = "lower_authority_rank"
                if len(top_revs) > 1:
                    res.authority_tie_families.append(fid)
                    res.warnings.append(f"EQUAL_AUTHORITY_ACTIVE_REVISIONS:{fid}")
                surviving = top_revs

            for r in surviving:
                res.eligible_revisions.append(r)
                res.eligible_ingestion_runs[r.revision_id] = published_runs[r.revision_id]

        if res.status_override in ("needs_context", "conflict"):
            res.eligible_revisions.clear()
            res.eligible_ingestion_runs.clear()
            return res

        if not res.eligible_revisions:
            if unknown_scope_or_date_seen:
                res.status_override = "conflict"
                res.warnings.append("FAIL_CLOSED_UNKNOWN_METADATA")
            else:
                res.status_override = "insufficient_evidence"
        return res
