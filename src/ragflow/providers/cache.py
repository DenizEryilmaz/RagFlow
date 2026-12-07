"""Tenant- and snapshot-isolated provider response cache."""

from __future__ import annotations

import hashlib
from typing import Any

from ragflow.providers.base import PROMPT_VERSION, ProviderResult


class ProviderResponseCache:
    """In-memory cache strictly keyed by (tenant_id, snapshot_id, model_id, prompt_version, query_hash)."""

    def __init__(self, max_entries: int = 512) -> None:
        self.max_entries = max_entries
        self._store: dict[str, ProviderResult] = {}

    @staticmethod
    def make_key(
        *,
        tenant_id: str,
        snapshot_id: str,
        model_id: str,
        query: str,
        evidence_ids: list[str],
        prompt_version: str = PROMPT_VERSION,
    ) -> str:
        payload = f"{tenant_id}|{snapshot_id}|{model_id}|{prompt_version}|{query.strip()}|{','.join(sorted(evidence_ids))}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> ProviderResult | None:
        hit = self._store.get(key)
        if hit is None:
            return None
        return ProviderResult(
            provider_name=hit.provider_name,
            model_id=hit.model_id,
            claims=list(hit.claims),
            abstain_reason=hit.abstain_reason,
            cached=True,
            latency_ms=0.0,
            tokens_in=hit.tokens_in,
            tokens_out=hit.tokens_out,
            raw_parse_error=hit.raw_parse_error,
        )

    def put(self, key: str, result: ProviderResult) -> None:
        if len(self._store) >= self.max_entries:
            oldest = next(iter(self._store))
            del self._store[oldest]
        self._store[key] = result

    def clear(self) -> None:
        self._store.clear()

    def stats(self) -> dict[str, Any]:
        return {"entries": len(self._store), "max_entries": self.max_entries}
