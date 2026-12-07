"""Canonical hashing, deterministic numeric/unit normalization, and technical identifier extraction."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import BaseModel


def _json_default(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Decimal):
        return format(value.normalize(), "f")
    if isinstance(value, (UUID, date, datetime)):
        return str(value if isinstance(value, UUID) else value.isoformat())
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    raise TypeError(f"Unsupported canonical serialization type: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    """Deterministic UTF-8 JSON representation for manifests, configs, and idempotency digests."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_json_default,
    )


def canonical_digest(value: Any) -> str:
    """Compute SHA-256 hex digest over canonical JSON."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


_UNICODE_HYPHENS_RE = re.compile(r"[\u00ad\u2010\u2011\u2012\u2013\u2014\u2212]")


def normalize_unicode_punctuation(text: str) -> str:
    """Normalize PDF soft-hyphens (U+00AD), typographic dashes, and non-breaking spaces (U+00A0)."""
    if not text:
        return ""
    return _UNICODE_HYPHENS_RE.sub("-", text.replace("\u00a0", " "))


# Matches technical codes such as AX-200, AX-200A, QC-710, SB-404-R2, ISO-9001:2015, PN-4402B, M12x1.75
_TECH_ID_RE = re.compile(
    r"\b(?:[A-ZÇĞİÖŞÜ]{2,8}[-_/]\d{2,6}(?:[-_/][A-Z0-9]{1,8}|\.[0-9]{1,4}|:[0-9]{4}|[A-Z]{1,4})?"
    r"|M\d{1,3}x\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)


def normalize_identifier(code: str) -> str:
    """Normalize case and separator characters WITHOUT stripping model/variant suffixes (AX-200A != AX-200)."""
    cleaned = normalize_unicode_punctuation(code).strip().upper().replace("_", "-")
    cleaned = re.sub(r"\s+", "", cleaned)
    return cleaned


def extract_identifiers(text: str) -> tuple[list[str], list[str]]:
    """Return (raw_matches, deduplicated_exact_canonical_identifiers) preserving suffix distinctions."""
    norm_source = normalize_unicode_punctuation(text or "")
    raw_matches = [m.group(0) for m in _TECH_ID_RE.finditer(norm_source)]
    seen: set[str] = set()
    canonical: list[str] = []
    for raw in raw_matches:
        norm = normalize_identifier(raw)
        if norm not in seen:
            seen.add(norm)
            canonical.append(norm)
    return raw_matches, canonical


# Deterministic engineering unit conversion to base canonical units
_UNIT_ALIASES: dict[str, tuple[str, Decimal]] = {
    # Time -> hours ("h")
    "h": ("h", Decimal("1")),
    "hr": ("h", Decimal("1")),
    "hrs": ("h", Decimal("1")),
    "hour": ("h", Decimal("1")),
    "hours": ("h", Decimal("1")),
    "saat": ("h", Decimal("1")),
    "min": ("h", Decimal("1") / Decimal("60")),
    "dk": ("h", Decimal("1") / Decimal("60")),
    "dakika": ("h", Decimal("1") / Decimal("60")),
    "day": ("h", Decimal("24")),
    "days": ("h", Decimal("24")),
    "gün": ("h", Decimal("24")),
    "gun": ("h", Decimal("24")),
    # Length -> millimeters ("mm")
    "mm": ("mm", Decimal("1")),
    "cm": ("mm", Decimal("10")),
    "m": ("mm", Decimal("1000")),
    "um": ("mm", Decimal("0.001")),
    "µm": ("mm", Decimal("0.001")),
    # Pressure -> kPa ("kPa")
    "kpa": ("kPa", Decimal("1")),
    "bar": ("kPa", Decimal("100")),
    "mpa": ("kPa", Decimal("1000")),
    # Torque -> N*m ("Nm")
    "nm": ("Nm", Decimal("1")),
    "n·m": ("Nm", Decimal("1")),
    "n-m": ("Nm", Decimal("1")),
    # Temperature -> Celsius ("C") (direct alias only)
    "c": ("C", Decimal("1")),
    "°c": ("C", Decimal("1")),
    # Electrical current & voltage & frequency & sub-second time
    "a": ("A", Decimal("1")),
    "ka": ("A", Decimal("1000")),
    "v": ("V", Decimal("1")),
    "kv": ("V", Decimal("1000")),
    "hz": ("Hz", Decimal("1")),
    "khz": ("Hz", Decimal("1000")),
    "mhz": ("Hz", Decimal("1000000")),
    "ms": ("h", Decimal("1") / Decimal("3600000")),
    "s": ("h", Decimal("1") / Decimal("3600")),
    "sn": ("h", Decimal("1") / Decimal("3600")),
}

_INLINE_SPEC_RE = re.compile(
    r"[:=]\s*([+-]?\d+(?:[.,]\d+)?)\s*([a-zA-ZçğıöşüÇĞİÖŞÜ°µ·]+)\b"
)

_NUMERIC_VALUE_RE = re.compile(
    r"^\s*([+-]?\d+(?:[.,]\d+)?)\s*([a-zA-ZçğıöşüÇĞİÖŞÜ°µ·\-]+)?\s*$"
)


def parse_numeric_with_unit(raw: str) -> tuple[Decimal | None, str | None, Decimal | None, str | None]:
    """Parse a raw value string into (numeric_value, raw_unit, canonical_value, canonical_unit)."""
    if not raw:
        return None, None, None, None
    match = _NUMERIC_VALUE_RE.match(raw.strip())
    if not match:
        return None, None, None, None
    num_str, unit_raw = match.group(1), match.group(2)
    # Handle Turkish decimal comma when single comma present without thousand dots
    if "," in num_str and "." not in num_str:
        num_str = num_str.replace(",", ".")
    elif "," in num_str and "." in num_str:
        # e.g. 1.000,50 -> 1000.50
        if num_str.rfind(",") > num_str.rfind("."):
            num_str = num_str.replace(".", "").replace(",", ".")
        else:
            num_str = num_str.replace(",", "")
    try:
        val = Decimal(num_str)
    except InvalidOperation:
        return None, unit_raw, None, None

    if not unit_raw:
        return val, None, val, None

    key = unit_raw.strip().lower()
    if key in _UNIT_ALIASES:
        canon_unit, factor = _UNIT_ALIASES[key]
        canon_val = (val * factor).quantize(Decimal("0.000001")).normalize()
        return val, unit_raw.strip(), canon_val, canon_unit
    return val, unit_raw.strip(), None, None


def extract_inline_spec_numeric_unit(
    text: str,
) -> tuple[Decimal | None, str | None, Decimal | None, str | None]:
    """Extract structured (numeric, unit, canonical_numeric, canonical_unit) from `: <val> <unit>` spec lines."""
    if not text:
        return None, None, None, None
    m = _INLINE_SPEC_RE.search(text)
    if not m:
        return None, None, None, None
    return parse_numeric_with_unit(f"{m.group(1)} {m.group(2)}")
