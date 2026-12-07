"""Typed async HTTP client for RagFlow REST v1 API (primary AgentFlow consumer interface)."""

from __future__ import annotations

from datetime import date
from typing import Any
from uuid import UUID, uuid4

import httpx

from ragflow.domain.contracts import (
    AnswerRequest,
    AnswerResponse,
    ComparePackagesRequest,
    ComparePackagesResponse,
    Corpus,
    CorpusSnapshot,
    CreateCorpusRequest,
    CreateSyncJobRequest,
    ExpandedCitation,
    IndexProfile,
    QualityPolicy,
    ReindexCorpusRequest,
    RetrievalPack,
    RetrieveRequest,
    SyncJob,
    SynthesisProviderKind,
)
from ragflow.domain.models import QueryMode, QueryScopeInput


class RagFlowClientError(RuntimeError):
    def __init__(self, status_code: int, detail: str, code: str | None = None):
        super().__init__(f"HTTP {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail
        self.code = code


class RagFlowClient:
    """Versioned typed HTTP client consumed by AgentFlow, CLI tools, and contract tests."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:14100",
        bearer_token: str,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.bearer_token = bearer_token
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            transport=transport,
            headers={"Authorization": f"Bearer {bearer_token}"},
        )

    async def __aenter__(self) -> RagFlowClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    async def close(self) -> None:
        await self._client.aclose()

    def _raise_for_error(self, resp: httpx.Response) -> None:
        if resp.is_success:
            return
        try:
            body = resp.json()
            detail = str(body.get("detail", resp.text))
            code = body.get("code")
        except Exception:
            detail = resp.text
            code = None
        raise RagFlowClientError(resp.status_code, detail, code=code)

    async def create_corpus(
        self,
        *,
        code: str,
        title: str,
        docflow_base_url: str = "http://127.0.0.1:14000",
        quality_policy: QualityPolicy = "quarantine",
        required_scope_fields: list[str] | None = None,
        index_profile: IndexProfile | None = None,
        idempotency_key: str | None = None,
    ) -> Corpus:
        req = CreateCorpusRequest(
            code=code,
            title=title,
            docflow_base_url=docflow_base_url,
            quality_policy=quality_policy,
            required_scope_fields=required_scope_fields or [],
            index_profile=index_profile or IndexProfile(),
        )
        r = await self._client.post(
            "/v1/corpora",
            json=req.model_dump(mode="json"),
            headers={"Idempotency-Key": idempotency_key or f"corp-{uuid4()}"},
        )
        self._raise_for_error(r)
        return Corpus(**r.json())

    async def list_corpora(self) -> list[Corpus]:
        r = await self._client.get("/v1/corpora")
        self._raise_for_error(r)
        return [Corpus(**x) for x in r.json()]

    async def trigger_sync(
        self,
        corpus_id: UUID,
        *,
        package_ids: list[UUID] | None = None,
        reconcile_deletions: bool = True,
        idempotency_key: str | None = None,
    ) -> SyncJob:
        req = CreateSyncJobRequest(package_ids=package_ids, reconcile_deletions=reconcile_deletions)
        r = await self._client.post(
            f"/v1/corpora/{corpus_id}/sync-jobs",
            json=req.model_dump(mode="json"),
            headers={"Idempotency-Key": idempotency_key or f"sync-{uuid4()}"},
        )
        self._raise_for_error(r)
        return SyncJob(**r.json())

    async def get_sync_job(self, job_id: UUID) -> SyncJob:
        r = await self._client.get(f"/v1/sync-jobs/{job_id}")
        self._raise_for_error(r)
        return SyncJob(**r.json())

    async def get_snapshot(self, corpus_id: UUID, snapshot_id: UUID) -> CorpusSnapshot:
        r = await self._client.get(f"/v1/corpora/{corpus_id}/snapshots/{snapshot_id}")
        self._raise_for_error(r)
        return CorpusSnapshot(**r.json())

    async def reindex_corpus(self, corpus_id: UUID, new_profile: IndexProfile) -> CorpusSnapshot:
        r = await self._client.post(
            f"/v1/corpora/{corpus_id}/reindex",
            json=ReindexCorpusRequest(index_profile=new_profile).model_dump(mode="json"),
        )
        self._raise_for_error(r)
        return CorpusSnapshot(**r.json())

    async def delete_source(self, corpus_id: UUID, source_id: UUID) -> None:
        r = await self._client.delete(f"/v1/corpora/{corpus_id}/sources/{source_id}")
        self._raise_for_error(r)

    async def retrieve(
        self,
        *,
        corpus_id: UUID,
        query: str,
        snapshot_id: UUID | None = None,
        mode: QueryMode = "current",
        effective_date: date | None = None,
        revision_label: str | None = None,
        scope: QueryScopeInput | None = None,
        top_k: int = 5,
        max_context_tokens: int = 1500,
    ) -> RetrievalPack:
        req = RetrieveRequest(
            corpus_id=corpus_id,
            query=query,
            snapshot_id=snapshot_id,
            mode=mode,
            effective_date=effective_date,
            revision_label=revision_label,
            scope=scope or QueryScopeInput(),
            top_k=top_k,
            max_context_tokens=max_context_tokens,
        )
        r = await self._client.post("/v1/retrieve", json=req.model_dump(mode="json"))
        self._raise_for_error(r)
        return RetrievalPack(**r.json())

    async def expand_citation(self, citation_id: UUID, *, window: int = 1) -> ExpandedCitation:
        r = await self._client.get(f"/v1/citations/{citation_id}?window={window}")
        self._raise_for_error(r)
        return ExpandedCitation(**r.json())

    async def get_citation_preview(self, citation_id: UUID) -> bytes:
        r = await self._client.get(f"/v1/citations/{citation_id}/preview")
        self._raise_for_error(r)
        return r.content

    async def compare(
        self,
        *,
        corpus_id: UUID,
        base_package_id: UUID,
        target_package_id: UUID,
    ) -> ComparePackagesResponse:
        req = ComparePackagesRequest(
            corpus_id=corpus_id,
            base_package_id=base_package_id,
            target_package_id=target_package_id,
        )
        r = await self._client.post("/v1/compare", json=req.model_dump(mode="json"))
        self._raise_for_error(r)
        return ComparePackagesResponse(**r.json())

    async def answer(
        self,
        *,
        corpus_id: UUID,
        query: str,
        snapshot_id: UUID | None = None,
        mode: QueryMode = "current",
        effective_date: date | None = None,
        revision_label: str | None = None,
        scope: QueryScopeInput | None = None,
        top_k: int = 5,
        max_context_tokens: int = 1500,
        provider: SynthesisProviderKind = "extractive",
        cloud_opt_in: bool = False,
    ) -> AnswerResponse:
        req = AnswerRequest(
            corpus_id=corpus_id,
            query=query,
            snapshot_id=snapshot_id,
            mode=mode,
            effective_date=effective_date,
            revision_label=revision_label,
            scope=scope or QueryScopeInput(),
            top_k=top_k,
            max_context_tokens=max_context_tokens,
            provider=provider,
            cloud_opt_in=cloud_opt_in,
        )
        r = await self._client.post("/v1/answer", json=req.model_dump(mode="json"))
        self._raise_for_error(r)
        return AnswerResponse(**r.json())
