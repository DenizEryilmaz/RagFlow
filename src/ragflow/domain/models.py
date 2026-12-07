"""Domain data contracts for DocFlow (strict Pydantic v2 models)."""
from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ragflow.core.canonical import normalize_identifier

RevisionStatus = Literal["draft", "approved", "superseded", "withdrawn", "unknown"]
DataClassification = Literal["public", "synthetic", "internal", "confidential"]
QueryMode = Literal["current", "as_of", "revision", "compare"]
ResponseStatus = Literal[
    "answered", "partial", "insufficient_evidence", "conflict", "needs_context"
]
ElementType = Literal[
    "heading",
    "paragraph",
    "list_item",
    "table",
    "table_cell",
    "figure_caption",
    "vlm_description",
]
VerificationStatus = Literal["verified_exact", "verified_extractive", "unverified", "conflict"]
JobStatus = Literal[
    "PENDING",
    "CLAIMED",
    "PREFLIGHT",
    "PARSING",
    "EMBEDDING",
    "STAGING",
    "PUBLISHED",
    "FAILED",
    "CANCELLED",
]
SnapshotStatus = Literal["staging", "published", "archived", "aborted"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def _default_classifications() -> list[DataClassification]:
    return ["public", "synthetic", "internal"]


class Principal(StrictModel):
    """Authenticated caller identity enforced server-side (never accepted from request body)."""

    subject_id: str = Field(min_length=1, max_length=128)
    tenant_id: str = Field(min_length=1, max_length=64)
    roles: list[str] = Field(default_factory=list)
    allowed_classifications: list[DataClassification] = Field(
        default_factory=_default_classifications
    )
    explicit_family_allowlist: list[UUID] | None = None


class ApplicabilityScope(StrictModel):
    """Structured applicability metadata. None means unrestricted across that dimension."""

    product_codes: list[str] | None = None
    variants: list[str] | None = None
    regions: list[str] | None = None
    serial_prefixes: list[str] | None = None
    scope_known: bool = True

    @field_validator("product_codes", "variants", "serial_prefixes")
    @classmethod
    def _normalize_codes(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return None
        return [normalize_identifier(item) for item in v if item.strip()]

    @field_validator("regions")
    @classmethod
    def _normalize_regions(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return None
        return [item.strip().upper() for item in v if item.strip()]


class DocumentFamily(StrictModel):
    family_id: UUID = Field(default_factory=uuid4)
    tenant_id: str = Field(min_length=1, max_length=64)
    code: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=300)
    document_type: str = Field(min_length=1, max_length=64)
    owner: str = Field(min_length=1, max_length=128)
    applicability_scope: ApplicabilityScope = Field(default_factory=ApplicabilityScope)
    data_classification: DataClassification = "internal"
    allowed_roles: list[str] = Field(default_factory=lambda: ["reader", "engineer", "admin"])
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("code")
    @classmethod
    def _norm_family_code(cls, v: str) -> str:
        return normalize_identifier(v)


class RevisionStatusEvent(StrictModel):
    """Immutable lifecycle event enabling verifiable historical (`as_of`) status checks."""

    event_id: UUID = Field(default_factory=uuid4)
    revision_id: UUID
    status: RevisionStatus
    effective_at: datetime
    actor_id: str = Field(min_length=1, max_length=128)
    retroactive_invalidate: bool = False
    reason: str = ""


class DocumentRevision(StrictModel):
    revision_id: UUID = Field(default_factory=uuid4)
    tenant_id: str = Field(min_length=1, max_length=64)
    family_id: UUID
    revision_label: str = Field(min_length=1, max_length=64)
    source_filename: str = Field(min_length=1, max_length=255)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    mime_type: Literal["application/pdf", "image/png", "image/jpeg"] = "application/pdf"
    page_count: int = Field(ge=1, le=5000)
    issued_at: datetime | None = None
    valid_from: date | None = None
    valid_to: date | None = None  # Half-open interval [valid_from, valid_to)
    status: RevisionStatus
    retroactive_withdrawn: bool = False
    supersedes_revision_id: UUID | None = None
    applicability: ApplicabilityScope = Field(default_factory=ApplicabilityScope)
    authority_rank: int | None = Field(default=None, ge=1, le=1000)
    provenance: dict[str, str] = Field(default_factory=dict)
    uploaded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("revision_label")
    @classmethod
    def _forbid_filename_as_label(cls, v: str) -> str:
        low = v.lower()
        if low.endswith((".pdf", ".png", ".jpg", ".jpeg")):
            raise ValueError("revision_label dosya adından türetilemez; açık revizyon etiketi girilmelidir.")
        return v

    @model_validator(mode="after")
    def _validate_dates(self) -> DocumentRevision:
        if self.valid_from is not None and self.valid_to is not None:
            if self.valid_to <= self.valid_from:
                raise ValueError("valid_to tarihi valid_from tarihinden büyük olmalıdır (yarı-açık aralık).")
        if self.supersedes_revision_id is not None and self.supersedes_revision_id == self.revision_id:
            raise ValueError("Bir revizyon kendisini supersede edemez.")
        return self


class BoundingBox(StrictModel):
    x0: float = Field(ge=0.0)
    y0: float = Field(ge=0.0)
    x1: float = Field(ge=0.0)
    y1: float = Field(ge=0.0)
    page_width: float = Field(gt=0.0)
    page_height: float = Field(gt=0.0)
    coordinate_system: Literal["pdf_points_top_left", "pixels_top_left"] = "pdf_points_top_left"

    @model_validator(mode="after")
    def _check_bounds(self) -> BoundingBox:
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError("Geçersiz bbox koordinatları: x1 >= x0 ve y1 >= y0 olmalıdır.")
        return self


class TableCellData(StrictModel):
    table_id: str = Field(min_length=1, max_length=128)
    row_index: int = Field(ge=0)
    col_index: int = Field(ge=0)
    row_headers: list[str] = Field(default_factory=list)
    col_headers: list[str] = Field(default_factory=list)
    raw_value: str
    numeric_value: Decimal | None = None
    unit: str | None = None
    canonical_numeric_value: Decimal | None = None
    canonical_unit: str | None = None
    condition: str | None = None


class EvidenceElement(StrictModel):
    evidence_id: UUID = Field(default_factory=uuid4)
    tenant_id: str = Field(min_length=1, max_length=64)
    family_id: UUID
    revision_id: UUID
    ingestion_run_id: UUID
    page_number: int = Field(ge=1)
    bbox: BoundingBox | None = None
    section_path: list[str] = Field(default_factory=list)
    element_type: ElementType
    raw_text: str
    normalized_text: str
    identifiers_raw: list[str] = Field(default_factory=list)
    identifiers_exact: list[str] = Field(default_factory=list)
    table_cell: TableCellData | None = None
    source_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    parser_name: str = Field(min_length=1, max_length=64)
    parser_version: str = Field(min_length=1, max_length=64)
    config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    quality_flags: list[str] = Field(default_factory=list)


class IndexSnapshot(StrictModel):
    snapshot_id: UUID = Field(default_factory=uuid4)
    tenant_id: str = Field(min_length=1, max_length=64)
    parent_snapshot_id: UUID | None = None
    revision_run_map: dict[str, str] = Field(default_factory=dict)  # str(revision_id) -> str(ingestion_run_id)
    manifest_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    embedding_model_id: str = Field(min_length=1, max_length=128)
    embedding_model_revision: str = Field(min_length=1, max_length=64)
    sparse_analyzer_version: str = Field(min_length=1, max_length=64)
    chunker_config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: SnapshotStatus = "staging"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    published_at: datetime | None = None


class QueryScopeInput(StrictModel):
    family_id: UUID | None = None
    family_code: str | None = None
    product_code: str | None = None
    variant: str | None = None
    region: str | None = None
    serial_number: str | None = None

    @field_validator("family_code", "product_code", "variant", "serial_number")
    @classmethod
    def _norm_opt_code(cls, v: str | None) -> str | None:
        return normalize_identifier(v) if v else None

    @field_validator("region")
    @classmethod
    def _norm_opt_region(cls, v: str | None) -> str | None:
        return v.strip().upper() if v else None


class QueryRequest(StrictModel):
    query: str = Field(min_length=1, max_length=2000)
    mode: QueryMode = "current"
    effective_date: date | None = None
    revision_id: UUID | None = None
    scope: QueryScopeInput = Field(default_factory=QueryScopeInput)
    top_k: int = Field(default=5, ge=1, le=50)
    cloud_opt_in: bool = False

    @model_validator(mode="after")
    def _validate_mode_params(self) -> QueryRequest:
        if self.mode == "as_of" and self.effective_date is None:
            raise ValueError("as_of sorgu modunda effective_date zorunludur.")
        if self.mode == "revision" and self.revision_id is None:
            raise ValueError("revision sorgu modunda revision_id zorunludur.")
        return self


class EvidenceAnchor(StrictModel):
    evidence_id: UUID
    family_id: UUID
    revision_id: UUID
    revision_label: str
    revision_status: RevisionStatus
    page_number: int
    bbox: BoundingBox | None = None
    section_path: list[str] = Field(default_factory=list)
    element_type: ElementType
    raw_text: str
    table_cell: TableCellData | None = None
    score: float = 0.0
    quality_flags: list[str] = Field(default_factory=list)


class Claim(StrictModel):
    text: str
    evidence_ids: list[UUID] = Field(min_length=1)
    verification_status: VerificationStatus
    numeric_value: Decimal | None = None
    unit: str | None = None
    canonical_unit: str | None = None


class EvidenceResponse(StrictModel):
    query_id: UUID = Field(default_factory=uuid4)
    status: ResponseStatus
    mode: QueryMode
    applied_scope: QueryScopeInput
    effective_date: date
    snapshot_id: UUID | None = None
    operational_valid: bool = True
    evidence: list[EvidenceAnchor] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    missing_context_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    trace_id: str = Field(default_factory=lambda: str(uuid4()))
    provider_id: str = "extractive"
    model_id: str = "deterministic-extractive-v1"
    diagnostics: dict[str, Any] = Field(default_factory=dict)
