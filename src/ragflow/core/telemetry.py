"""M5 OpenTelemetry-compatible tracing & privacy-safe structured telemetry.

Never logs raw document text, secret headers, or API keys. Uses `opentelemetry`
when installed and cleanly falls back to an in-process JSONL/memory span recorder.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Iterator
from uuid import uuid4


_SENSITIVE_KEY_TOKENS = (
    "secret",
    "token",
    "password",
    "api_key",
    "apikey",
    "authorization",
    "raw_text",
    "document_text",
    "content",
    "quote",
    "prompt",
)


def sanitize_trace_attributes(attrs: dict[str, Any]) -> dict[str, Any]:
    """Strip or redact sensitive keys and cap string length so raw confidential text never enters traces."""
    clean: dict[str, Any] = {}
    for k, v in attrs.items():
        low = k.lower()
        if any(tok in low for tok in _SENSITIVE_KEY_TOKENS):
            clean[k] = "[REDACTED]"
            continue
        if isinstance(v, str):
            clean[k] = v[:128]
        elif isinstance(v, (int, float, bool)) or v is None:
            clean[k] = v
        else:
            clean[k] = str(v)[:128]
    return clean


@dataclass
class SpanRecord:
    trace_id: str
    span_id: str
    name: str
    started_at: str
    duration_ms: float
    status: str
    attributes: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "name": self.name,
            "started_at": self.started_at,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": dict(self.attributes),
            "error": self.error,
        }


class DocFlowTracer:
    """Privacy-safe tracer supporting optional OpenTelemetry export + local JSONL sink."""

    def __init__(self, service_name: str = "docflow", *, jsonl_path: Path | None = None) -> None:
        self.service_name = service_name
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        self.records: list[SpanRecord] = []
        self._otel_tracer: Any = None
        try:
            from opentelemetry import trace  # type: ignore[import-not-found]

            self._otel_tracer = trace.get_tracer(service_name)
        except Exception:
            self._otel_tracer = None

    @contextmanager
    def span(
        self,
        name: str,
        *,
        trace_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[SpanRecord]:
        tid = trace_id or uuid4().hex
        sid = uuid4().hex[:16]
        safe_attrs = sanitize_trace_attributes(attributes or {})
        started = datetime.now(timezone.utc).isoformat()
        t0 = time.perf_counter()
        rec = SpanRecord(
            trace_id=tid,
            span_id=sid,
            name=name,
            started_at=started,
            duration_ms=0.0,
            status="ok",
            attributes=safe_attrs,
        )

        otel_cm = self._otel_tracer.start_as_current_span(name) if self._otel_tracer is not None else None
        otel_span = otel_cm.__enter__() if otel_cm is not None else None
        try:
            if otel_span is not None:
                for k, v in safe_attrs.items():
                    if v is not None:
                        otel_span.set_attribute(k, v)
            yield rec
        except Exception as exc:
            rec.status = "error"
            rec.error = f"{type(exc).__name__}: {str(exc)[:120]}"
            raise
        finally:
            rec.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.records.append(rec)
            if self.jsonl_path is not None:
                self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                with self.jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            if otel_cm is not None:
                otel_cm.__exit__(None, None, None)
