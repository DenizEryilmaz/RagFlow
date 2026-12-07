"""Unit tests for RagFlow EvidenceContextAssembler token budgets and Reranker eligibility invariants."""

from __future__ import annotations

from uuid import uuid4

import pytest

from ragflow.core.canonical import sha256_bytes
from ragflow.domain.models import BoundingBox, EvidenceAnchor, EvidenceElement
from ragflow.retrieval.context_assembler import EvidenceContextAssembler
from ragflow.retrieval.hybrid import ScoredCandidate
from ragflow.retrieval.reranker import NoOpReranker


def test_context_assembler_deduplicates_table_dump_and_enforces_token_budget_and_eligibility() -> None:
    assembler = EvidenceContextAssembler(max_context_tokens=120)
    fam_id = uuid4()
    elig_rev = uuid4()
    inelig_rev = uuid4()

    valid_anchors = [
        EvidenceAnchor(
            evidence_id=uuid4(),
            family_id=fam_id,
            revision_id=elig_rev,
            revision_label="R2",
            revision_status="approved",
            page_number=1,
            section_path=["1. Tablo"],
            element_type="table",
            raw_text="Col1 | Col2\nAX-200 | 14 bar",
            score=0.95,
        ),
        EvidenceAnchor(
            evidence_id=uuid4(),
            family_id=fam_id,
            revision_id=elig_rev,
            revision_label="R2",
            revision_status="approved",
            page_number=1,
            section_path=["1. Tablo"],
            element_type="table_cell",
            raw_text="AX-200: 14 bar",
            score=0.92,
        ),
    ]
    selected, used_tok = assembler.assemble(valid_anchors, eligible_revision_ids={elig_rev})
    assert all(a.revision_id == elig_rev for a in selected)
    assert all(a.element_type != "table" for a in selected)
    assert used_tok <= 120

    leaked = EvidenceAnchor(
        evidence_id=uuid4(),
        family_id=fam_id,
        revision_id=inelig_rev,
        revision_label="R1",
        revision_status="superseded",
        page_number=1,
        section_path=["1. Tablo"],
        element_type="paragraph",
        raw_text="Eski 12 bar",
        score=0.99,
    )
    with pytest.raises(ValueError):
        assembler.assemble([leaked], eligible_revision_ids={elig_rev})


def test_reranker_rejects_ineligible_run_candidates() -> None:
    reranker = NoOpReranker()
    ok_run = uuid4()
    bad_run = uuid4()
    bad_el = EvidenceElement(
        tenant_id="t1",
        family_id=uuid4(),
        revision_id=uuid4(),
        ingestion_run_id=bad_run,
        page_number=1,
        bbox=BoundingBox(x0=0, y0=0, x1=10, y1=10, page_width=100, page_height=100),
        section_path=["S1"],
        element_type="paragraph",
        raw_text="leaked chunk",
        normalized_text="leaked chunk",
        source_hash=sha256_bytes(b"leaked"),
        parser_name="test",
        parser_version="1",
        config_hash="c" * 64,
    )
    with pytest.raises(ValueError):
        reranker.rerank("query", [ScoredCandidate(element=bad_el, score=1.0)], eligible_run_ids={ok_run}, top_k=5)
