"""Opt-in free-tier cloud providers (Gemini Free & Groq Free) with strict egress, allowlist, and quota guards.

Key invariants:
- Default offline/local: cloud calls require explicit `cloud_opt_in=True` per request.
- Confidential/internal/restricted documents are NEVER sent to cloud providers.
- Only explicitly allowlisted free-tier models are permitted; zero paid fallback.
- Daily request budget cap, concurrency semaphore, and Retry-After / exponential backoff on HTTP 429.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from ragflow.domain.acl import AccessDeniedError
from ragflow.domain.models import EvidenceAnchor
from ragflow.providers.base import (
    ProviderResult,
    build_grounded_prompt,
    parse_provider_json,
)
from ragflow.providers.cache import ProviderResponseCache


class CloudQuotaExceededError(RuntimeError):
    """Raised when daily free-tier budget or upstream 429 retry budget is exhausted."""


class CloudRateLimitError(RuntimeError):
    def __init__(self, message: str, *, retry_after_sec: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_sec = retry_after_sec


CloudHttpPostFn = Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]

GEMINI_FREE_ALLOWLIST = frozenset(
    {
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
    }
)

GROQ_FREE_ALLOWLIST = frozenset(
    {
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "qwen/qwen3-32b",
    }
)


def _default_cloud_post(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            ra = exc.headers.get("Retry-After") if exc.headers else None
            retry_after = float(ra) if ra and ra.replace(".", "", 1).isdigit() else None
            raise CloudRateLimitError("HTTP 429 rate limited", retry_after_sec=retry_after) from exc
        raise


class _BaseFreeCloudProvider:
    provider_name = "cloud_free"
    allowlist: frozenset[str] = frozenset()

    def __init__(
        self,
        *,
        model_id: str,
        api_key: str | None = None,
        daily_request_cap: int = 50,
        max_concurrent: int = 2,
        max_retries: int = 2,
        base_backoff_sec: float = 0.25,
        timeout_sec: float = 25.0,
        cache: ProviderResponseCache | None = None,
        http_post: CloudHttpPostFn | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if model_id not in self.allowlist:
            raise ValueError(
                f"Model '{model_id}' is not in {self.provider_name} free-tier allowlist: {sorted(self.allowlist)}"
            )
        self.model_id = model_id
        self._api_key = api_key
        self.daily_request_cap = daily_request_cap
        self.max_retries = max_retries
        self.base_backoff_sec = base_backoff_sec
        self.timeout_sec = timeout_sec
        self.cache = cache or ProviderResponseCache()
        self._http_post = http_post or _default_cloud_post
        self._sleep = sleep_fn
        self._sem = threading.Semaphore(max_concurrent)
        self._lock = threading.Lock()
        self._requests_today = 0

    def _check_egress_policy(self, *, cloud_opt_in: bool, classifications: list[str] | None) -> None:
        if not cloud_opt_in:
            raise AccessDeniedError(
                "Cloud synthesis requires explicit cloud_opt_in=True; DocFlow defaults to offline/local mode."
            )
        for cls in classifications or ["internal"]:
            if cls.lower() != "public":
                raise AccessDeniedError(
                    f"Cloud egress denied for classification '{cls}': only 'public' documents may leave local host."
                )

    def _consume_quota(self) -> None:
        with self._lock:
            if self._requests_today >= self.daily_request_cap:
                raise CloudQuotaExceededError(
                    f"Daily free-tier cap reached ({self.daily_request_cap} requests); paid fallback is disabled."
                )
            self._requests_today += 1

    def _post_with_retry(self, url: str, body: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with self._sem:
                    return self._http_post(url, body, headers, self.timeout_sec)
            except CloudRateLimitError as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                delay = (
                    exc.retry_after_sec
                    if exc.retry_after_sec is not None
                    else self.base_backoff_sec * (2**attempt) + random.uniform(0.0, 0.05)
                )
                self._sleep(delay)
        raise CloudQuotaExceededError(f"Cloud rate limit retries exhausted: {last_exc}")

    def _build_request(self, system_prompt: str, user_prompt: str) -> tuple[str, dict[str, Any], dict[str, str]]:
        raise NotImplementedError

    def _extract_text_and_usage(self, raw_resp: dict[str, Any]) -> tuple[str, int, int]:
        raise NotImplementedError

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
        self._check_egress_policy(cloud_opt_in=cloud_opt_in, classifications=classifications)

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

        self._consume_quota()
        system_prompt, user_prompt = build_grounded_prompt(query, evidence)
        url, body, headers = self._build_request(system_prompt, user_prompt)

        t0 = time.perf_counter()
        raw_resp = self._post_with_retry(url, body, headers)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        text, tok_in, tok_out = self._extract_text_and_usage(raw_resp)
        drafts, abstain, parse_err = parse_provider_json(text)
        result = ProviderResult(
            provider_name=self.provider_name,
            model_id=self.model_id,
            claims=drafts,
            abstain_reason=abstain,
            cached=False,
            latency_ms=latency_ms,
            tokens_in=tok_in,
            tokens_out=tok_out,
            raw_parse_error=parse_err,
        )
        if parse_err is None:
            self.cache.put(cache_key, result)
        return result


class GeminiFreeProvider(_BaseFreeCloudProvider):
    """Google AI Studio Gemini free-tier adapter (strict allowlist, zero paid fallback)."""

    provider_name = "gemini_free"
    allowlist = GEMINI_FREE_ALLOWLIST

    def _build_request(self, system_prompt: str, user_prompt: str) -> tuple[str, dict[str, Any], dict[str, str]]:
        key = self._api_key or os.getenv("GEMINI_API_KEY", "")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_id}:generateContent"
            f"?key={key}"
        )
        body = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        return url, body, {}

    def _extract_text_and_usage(self, raw_resp: dict[str, Any]) -> tuple[str, int, int]:
        candidates = raw_resp.get("candidates") or []
        text = ""
        if candidates:
            parts = ((candidates[0].get("content") or {}).get("parts")) or []
            if parts:
                text = str(parts[0].get("text") or "")
        usage = raw_resp.get("usageMetadata") or {}
        return text, int(usage.get("promptTokenCount") or 0), int(usage.get("candidatesTokenCount") or 0)


class GroqFreeProvider(_BaseFreeCloudProvider):
    """Groq free-tier OpenAI-compatible adapter (strict allowlist, zero paid fallback)."""

    provider_name = "groq_free"
    allowlist = GROQ_FREE_ALLOWLIST

    def _build_request(self, system_prompt: str, user_prompt: str) -> tuple[str, dict[str, Any], dict[str, str]]:
        key = self._api_key or os.getenv("GROQ_API_KEY", "")
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set.")
        url = "https://api.groq.com/openai/v1/chat/completions"
        body = {
            "model": self.model_id,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        return url, body, {"Authorization": f"Bearer {key}"}

    def _extract_text_and_usage(self, raw_resp: dict[str, Any]) -> tuple[str, int, int]:
        choices = raw_resp.get("choices") or []
        text = str(((choices[0].get("message") or {}).get("content")) or "") if choices else ""
        usage = raw_resp.get("usage") or {}
        return text, int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
