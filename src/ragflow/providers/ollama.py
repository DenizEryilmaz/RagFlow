"""Local Ollama answer synthesis provider (default offline model: gemma4:e4b-it-qat)."""

from __future__ import annotations

import json
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from ragflow.domain.models import EvidenceAnchor
from ragflow.providers.base import (
    ProviderResult,
    build_grounded_prompt,
    parse_provider_json,
)
from ragflow.providers.cache import ProviderResponseCache


HttpPostFn = Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]


def _default_http_post(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class OllamaAnswerProvider:
    """Local-only Ollama provider; never sends data to external cloud APIs."""

    provider_name = "ollama_local"

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model_id: str = "gemma4:e4b-it-qat",
        timeout_sec: float = 45.0,
        cache: ProviderResponseCache | None = None,
        http_post: HttpPostFn | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.timeout_sec = timeout_sec
        self.cache = cache or ProviderResponseCache()
        self._http_post = http_post or _default_http_post

    def is_available(self, timeout_sec: float = 1.5) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=timeout_sec) as resp:
                return resp.status == 200
        except Exception:
            return False

    def synthesize(
        self,
        *,
        query: str,
        evidence: list[EvidenceAnchor],
        tenant_id: str,
        snapshot_id: str,
        cloud_opt_in: bool = False,
        classifications: list[str] | None = None,
    ) -> ProviderResult:
        cache_key = self.cache.make_key(
            tenant_id=tenant_id,
            snapshot_id=snapshot_id,
            model_id=self.model_id,
            query=query,
            evidence_ids=[str(e.evidence_id) for e in evidence],
        )
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        system_prompt, user_prompt = build_grounded_prompt(query, evidence)
        payload = {
            "model": self.model_id,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        t0 = time.perf_counter()
        raw_resp = self._http_post(f"{self.base_url}/api/chat", payload, {}, self.timeout_sec)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        content = str((raw_resp.get("message") or {}).get("content") or "")
        drafts, abstain, parse_err = parse_provider_json(content)
        result = ProviderResult(
            provider_name=self.provider_name,
            model_id=self.model_id,
            claims=drafts,
            abstain_reason=abstain,
            cached=False,
            latency_ms=latency_ms,
            tokens_in=int(raw_resp.get("prompt_eval_count") or 0),
            tokens_out=int(raw_resp.get("eval_count") or 0),
            raw_parse_error=parse_err,
        )
        if parse_err is None:
            self.cache.put(cache_key, result)
        return result
