"""Integration tests for QdrantHybridSearchIndex: RRF fusion, strict pre-filtering, SKU disambiguation, and purge."""
from __future__ import annotations

from uuid import uuid4

from ragflow.core.canonical import extract_identifiers, sha256_bytes
from ragflow.domain.models import EvidenceElement
from ragflow.retrieval.qdrant_index import QdrantHybridSearchIndex


def _build_element(tenant_id: str, run_id, rev_id, text: str, el_type: str = "table_cell") -> EvidenceElement:
    raw_ids, exact_ids = extract_identifiers(text)
    return EvidenceElement(
        tenant_id=tenant_id,
        family_id=uuid4(),
        revision_id=rev_id,
        ingestion_run_id=run_id,
        page_number=1,
        section_path=["1. Spec"],
        element_type=el_type,  # type: ignore[arg-type]
        raw_text=text,
        normalized_text=text,
        identifiers_raw=raw_ids,
        identifiers_exact=exact_ids,
        source_hash=sha256_bytes(f"{tenant_id}:{run_id}:{text}".encode("utf-8")),
        parser_name="test",
        parser_version="1",
        config_hash="c" * 64,
    )


def test_qdrant_hybrid_rrf_enforces_tenant_and_run_filters_and_purges_cleanly() -> None:
    idx = QdrantHybridSearchIndex(collection_name="test_docflow_qdrant_m2")

    run_a_r1, run_a_r2_draft, run_b_secret = uuid4(), uuid4(), uuid4()
    rev_a1, rev_a2, rev_b1 = uuid4(), uuid4(), uuid4()

    el_a1 = _build_element("tenant_a", run_a_r1, rev_a1, "PN-880 Maximum Supply Pressure — 8 bar")
    el_a1_x = _build_element("tenant_a", run_a_r1, rev_a1, "PN-880X Maximum Supply Pressure — 16 bar")
    el_a2_draft = _build_element("tenant_a", run_a_r2_draft, rev_a2, "PN-880 Maximum Supply Pressure — 99 bar DRAFT")
    el_b_secret = _build_element("tenant_b", run_b_secret, rev_b1, "PN-880 Maximum Supply Pressure — 500 bar SECRET")

    idx.index_run(run_a_r1, [el_a1, el_a1_x])
    idx.index_run(run_a_r2_draft, [el_a2_draft])
    idx.index_run(run_b_secret, [el_b_secret])

    # 1. Only eligible_run_ids={run_a_r1} for tenant_a -> never returns draft (99 bar) or tenant_b (500 bar)
    hits = idx.search(
        tenant_id="tenant_a",
        eligible_run_ids={run_a_r1},
        query="What is the PN-880X maximum supply pressure?",
        top_k=5,
        mode="hybrid",
    )
    assert len(hits) >= 1
    assert hits[0].element.evidence_id == el_a1_x.evidence_id
    assert all(h.element.tenant_id == "tenant_a" and h.element.ingestion_run_id == run_a_r1 for h in hits)

    # 2. Cross-tenant attempt with tenant_b's run_id passed under tenant_a -> 0 results!
    leak_attempt = idx.search(
        tenant_id="tenant_a",
        eligible_run_ids={run_b_secret},
        query="PN-880 maximum supply pressure",
        top_k=5,
        mode="hybrid",
    )
    assert leak_attempt == []

    # 3. Purge run_a_r1 -> immediately removes points from Qdrant
    deleted_cnt = idx.purge_runs([run_a_r1])
    assert deleted_cnt == 2
    after_purge = idx.search(
        tenant_id="tenant_a",
        eligible_run_ids={run_a_r1},
        query="PN-880X maximum supply pressure",
        top_k=5,
        mode="hybrid",
    )
    assert after_purge == []
