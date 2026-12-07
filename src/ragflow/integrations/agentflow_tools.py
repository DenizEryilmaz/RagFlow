"""5 read-only AgentFlow / MCP tools backed strictly by `RagFlowClient` over HTTP."""

from __future__ import annotations

from datetime import date
from typing import Any
from uuid import UUID

from ragflow.domain.contracts import SynthesisProviderKind
from ragflow.domain.models import QueryMode, QueryScopeInput
from ragflow.integrations.client import RagFlowClient


class RagFlowToolset:
    """Stateless, read-only 5-tool surface designed for AgentFlow multi-turn execution."""

    TOOL_NAMES = (
        "list_corpora",
        "retrieve_evidence",
        "expand_citation",
        "compare_versions",
        "answer_verified",
    )

    def __init__(self, client: RagFlowClient) -> None:
        self._client = client

    async def list_corpora(self) -> list[dict[str, Any]]:
        corpora = await self._client.list_corpora()
        return [c.model_dump(mode="json") for c in corpora]

    async def retrieve_evidence(
        self,
        *,
        corpus_id: str,
        query: str,
        snapshot_id: str | None = None,
        mode: QueryMode = "current",
        effective_date: str | None = None,
        revision_label: str | None = None,
        scope: dict[str, Any] | None = None,
        top_k: int = 5,
        max_context_tokens: int = 1500,
    ) -> dict[str, Any]:
        pack = await self._client.retrieve(
            corpus_id=UUID(corpus_id),
            query=query,
            snapshot_id=UUID(snapshot_id) if snapshot_id else None,
            mode=mode,
            effective_date=date.fromisoformat(effective_date) if effective_date else None,
            revision_label=revision_label,
            scope=QueryScopeInput(**(scope or {})),
            top_k=top_k,
            max_context_tokens=max_context_tokens,
        )
        return pack.model_dump(mode="json")

    async def expand_citation(self, *, citation_id: str, window: int = 1) -> dict[str, Any]:
        exp = await self._client.expand_citation(UUID(citation_id), window=window)
        return exp.model_dump(mode="json")

    async def compare_versions(
        self,
        *,
        corpus_id: str,
        base_package_id: str,
        target_package_id: str,
    ) -> dict[str, Any]:
        diff = await self._client.compare(
            corpus_id=UUID(corpus_id),
            base_package_id=UUID(base_package_id),
            target_package_id=UUID(target_package_id),
        )
        return diff.model_dump(mode="json")

    async def answer_verified(
        self,
        *,
        corpus_id: str,
        query: str,
        snapshot_id: str | None = None,
        scope: dict[str, Any] | None = None,
        provider: SynthesisProviderKind = "extractive",
    ) -> dict[str, Any]:
        ans = await self._client.answer(
            corpus_id=UUID(corpus_id),
            query=query,
            snapshot_id=UUID(snapshot_id) if snapshot_id else None,
            scope=QueryScopeInput(**(scope or {})),
            provider=provider,
        )
        return ans.model_dump(mode="json")
