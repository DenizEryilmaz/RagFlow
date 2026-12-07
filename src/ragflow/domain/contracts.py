"""Strict Pydantic v2 contracts for RagFlow corpora, snapshots, RetrievalPack, citations, and answers."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import Field

from ragflow.core.canonical import canonical_digest
from ragflow.domain.models import (
    BoundingBox,
    Claim,
    QueryMode,
    QueryScopeInput,
    StrictModel,
)

QualityPolicy = Literal["quarantine", "allow_flagged", "block"]
SyncJobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]
RetrievalStatus = Literal["ok", "insufficient_evidence", "needs_context", "conflict"]
SynthesisProviderKind = Literal["extractive", "ollama_local", "gemini_free", "groq_free"]


class ProblemDetail(StrictModel):
    type: str
    title: str
    status: int
    code: str
    detail: str
    instance: str | None = None


class IndexProfile(StrictModel):
    embedding_model_id: str = "char-word-ngram-hash-384-baseline"
    embedding_model_revision: str = "v1"
    sparse_analyzer_version: str = "tr-en-bm25-v1"
    reranker_model_id: str = "none"
    enrichment_version: str = "section-table-v1"

    def profile_hash(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class Corpus(StrictModel):
    corpus_id: UUID = Field(default_factory=uuid4)
    tenant_id: str = Field(min_length=1, max_length=64)
    code: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=255)
    docflow_base_url: str = "http://127.0.0.1:14000"
    quality_policy: QualityPolicy = "quarantine"
    required_scope_fields: list[str] = Field(default_factory=list)
    index_profile: IndexProfile = Field(default_factory=IndexProfile)
    active_snapshot_id: UUID | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class CorpusSnapshot(StrictModel):
    snapshot_id: UUID = Field(default_factory=uuid4)
    corpus_id: UUID
    tenant_id: str = Field(min_length=1, max_length=64)
    parent_snapshot_id: UUID | None = None
    source_package_map: dict[str, str] = Field(default_factory=dict)  # str(source_id) -> str(package_id)
    index_profile_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class CreateCorpusRequest(StrictModel):
    code: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=255)
    docflow_base_url: str = "http://127.0.0.1:14000"
    quality_policy: QualityPolicy = "quarantine"
    required_scope_fields: list[str] = Field(default_factory=list)
    index_profile: IndexProfile = Field(default_factory=IndexProfile)


class CreateSyncJobRequest(StrictModel):
    package_ids: list[UUID] | None = None
    reconcile_deletions: bool = True


class ReindexCorpusRequest(StrictModel):
    index_profile: IndexProfile


class SyncJob(StrictModel):
    job_id: UUID = Field(default_factory=uuid4)
    corpus_id: UUID
    tenant_id: str = Field(min_length=1, max_length=64)
    status: SyncJobStatus = "queued"
    imported_packages: int = 0
    skipped_existing_packages: int = 0
    quarantined_packages: list[UUID] = Field(default_factory=list)
    removed_sources: list[UUID] = Field(default_factory=list)
    produced_snapshot_id: UUID | None = None
    error_code: str | None = None
    error_detail: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Citation(StrictModel):
    citation_id: UUID
    source_id: UUID
    package_id: UUID
    chunk_id: str
    filename: str
    page_number: int = Field(ge=1)
    printed_page_label: str | None = None
    section_path: list[str] = Field(default_factory=list)
    element_ids: list[UUID] = Field(min_length=1)
    bboxes: list[BoundingBox] = Field(default_factory=list)
    quote: str
    score: float = 0.0
    revision_label: str | None = None
    quality_flags: list[str] = Field(default_factory=list)
    preview_url: str


class ContextBlock(StrictModel):
    citation_id: UUID
    header: str
    text: str
    token_estimate: int = Field(ge=1)


class RetrieveRequest(StrictModel):
    corpus_id: UUID
    query: str = Field(min_length=1, max_length=2000)
    snapshot_id: UUID | None = None
    mode: QueryMode = "current"
    effective_date: date | None = None
    revision_label: str | None = None
    scope: QueryScopeInput = Field(default_factory=QueryScopeInput)
    top_k: int = Field(default=5, ge=1, le=50)
    max_context_tokens: int = Field(default=1500, ge=128, le=16000)


class RetrievalPack(StrictModel):
    request_id: UUID = Field(default_factory=uuid4)
    status: RetrievalStatus
    corpus_id: UUID
    snapshot_id: UUID | None = None
    operational_valid: bool = True
    missing_context_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    tokens_used: int = 0
    context_blocks: list[ContextBlock] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class ExpandedCitation(StrictModel):
    citation: Citation
    elements: list[dict[str, Any]] = Field(default_factory=list)
    neighbor_chunks: list[dict[str, Any]] = Field(default_factory=list)


class AnswerRequest(RetrieveRequest):
    provider: SynthesisProviderKind = "extractive"
    cloud_opt_in: bool = False


class AnswerResponse(RetrievalPack):
    claims: list[Claim] = Field(default_factory=list)
    provider_id: str = "extractive"
    model_id: str = "deterministic-extractive-v1"


class PackageDiffEntry(StrictModel):
    change_type: Literal["added", "removed", "modified"]
    key: str
    section_path: list[str] = Field(default_factory=list)
    before_text: str | None = None
    after_text: str | None = None
    before_numeric: Decimal | None = None
    after_numeric: Decimal | None = None
    unit: str | None = None
    before_page: int | None = None
    after_page: int | None = None


class ComparePackagesRequest(StrictModel):
    corpus_id: UUID
    base_package_id: UUID
    target_package_id: UUID


class ComparePackagesResponse(StrictModel):
    corpus_id: UUID
    base_package_id: UUID
    target_package_id: UUID
    operational_valid: bool = True
    warnings: list[str] = Field(default_factory=list)
    changes: list[PackageDiffEntry] = Field(default_factory=list)
