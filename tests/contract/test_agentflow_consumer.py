"""End-to-end multi-service HTTP contract test: DocFlow -> RagFlow -> AgentFlow (`RagFlowToolset`)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from uuid import UUID

import httpx
import pytest

pytest.importorskip("docflow", reason="Sibling docflow checkout required for live cross-service HTTP contract test")

from docflow.api.app import DEFAULT_DEV_TOKENS as DOCFLOW_TOKENS, create_app as create_docflow_app
from docflow.integrations.client import DocFlowClient
from docflow.packaging.service import SourcePackageService
from fixtures.generate_mini_corpus import _build_scanned_pdf, generate_corpus
from ragflow.api.app import DEFAULT_DEV_TOKENS as RAGFLOW_TOKENS, create_app as create_ragflow_app
from ragflow.domain.contracts import IndexProfile
from ragflow.integrations.agentflow_tools import RagFlowToolset
from ragflow.integrations.client import RagFlowClient, RagFlowClientError
from ragflow.service import RagFlowService


@pytest.mark.asyncio
async def test_docflow_to_ragflow_to_agentflow_full_http_contract(tmp_path: Path) -> None:
    generate_corpus()
    corpus_dir = Path(__file__).resolve().parents[3] / "docflow" / "fixtures" / "corpus"
    r1_bytes = (corpus_dir / "ax200_r1.pdf").read_bytes()
    r2_bytes = (corpus_dir / "ax200_r2_a.pdf").read_bytes()
    scanned_bytes = _build_scanned_pdf(["UNREADABLE WITHOUT OCR"])

    # 1. Start pure DocFlow packaging service
    df_pkg_svc = SourcePackageService(storage_dir=tmp_path / "docflow_storage")
    df_app = create_docflow_app(token_registry=DOCFLOW_TOKENS, package_service=df_pkg_svc)
    df_transport = httpx.ASGITransport(app=df_app)

    async with DocFlowClient(
        base_url="http://docflow.local",
        bearer_token="dev-tenant-a-admin",
        transport=df_transport,
    ) as df_client:
        src_r1 = await df_client.upload_source(
            filename="ax200_r1.pdf",
            content=r1_bytes,
            metadata={
                "revision_metadata": {
                    "family_code": "AX-200",
                    "revision_label": "R1",
                    "status": "superseded",
                    "valid_from": "2025-01-01",
                    "valid_to": "2026-01-01",
                }
            },
        )
        j1 = await df_client.create_processing_job(src_r1.source_id, profile="fast")
        j1_done = df_pkg_svc.execute_job(j1.job_id)

        src_r2 = await df_client.upload_source(
            filename="ax200_r2_a.pdf",
            content=r2_bytes,
            metadata={
                "revision_metadata": {
                    "family_code": "AX-200",
                    "revision_label": "R2-A",
                    "status": "approved",
                    "valid_from": "2026-01-01",
                    "supersedes_revision_label": "R1",
                }
            },
        )
        j2 = await df_client.create_processing_job(src_r2.source_id, profile="fast")
        j2_done = df_pkg_svc.execute_job(j2.job_id)

        # Upload a scanned PDF processed on 'fast' (no OCR) -> quality_status == 'needs_review'
        src_scan = await df_client.upload_source(filename="scan.pdf", content=scanned_bytes)
        j3 = await df_client.create_processing_job(src_scan.source_id, profile="fast")
        j3_done = df_pkg_svc.execute_job(j3.job_id)
        assert j1_done.package_id and j2_done.package_id and j3_done.package_id

    # 2. Start standalone RagFlow service connected to DocFlow purely over HTTP transport
    rag_svc = RagFlowService(docflow_token="dev-tenant-a-admin", docflow_transport=df_transport)
    rag_app = create_ragflow_app(service=rag_svc, token_registry=RAGFLOW_TOKENS)
    rag_transport = httpx.ASGITransport(app=rag_app)

    async with RagFlowClient(
        base_url="http://ragflow.local",
        bearer_token="dev-tenant-a-admin",
        transport=rag_transport,
    ) as rag_admin, RagFlowClient(
        base_url="http://ragflow.local",
        bearer_token="dev-tenant-a-reader",
        transport=rag_transport,
    ) as rag_reader:
        # Idempotency conflict check on POST /v1/corpora
        corpus = await rag_admin.create_corpus(
            code="pumps",
            title="Industrial Pumps",
            docflow_base_url="http://docflow.local",
            quality_policy="quarantine",
            idempotency_key="idem-corp-pumps",
        )
        with pytest.raises(RagFlowClientError) as exc_info:
            await rag_admin.create_corpus(
                code="different-code",
                title="Conflict",
                idempotency_key="idem-corp-pumps",
            )
        assert exc_info.value.status_code == 409

        # Sync from DocFlow -> 2 ready packages imported, 1 needs_review package quarantined!
        sync_job = await rag_admin.trigger_sync(corpus.corpus_id, idempotency_key="idem-sync-1")
        sync_done = await rag_admin.get_sync_job(sync_job.job_id)
        assert sync_done.status == "succeeded"
        assert sync_done.imported_packages == 2
        assert len(sync_done.quarantined_packages) == 1
        snap_1 = sync_done.produced_snapshot_id
        assert snap_1 is not None

        # 3. AgentFlow consumes RagFlow strictly through the 5 read-only tools!
        agent_tools = RagFlowToolset(rag_reader)
        corpora_list = await agent_tools.list_corpora()
        assert len(corpora_list) == 1
        assert corpora_list[0]["active_snapshot_id"] == str(snap_1)

        # Tool 2: retrieve_evidence (current mode -> selects R2-A = 750 saat, excludes superseded R1 = 500)
        pack_cur = await agent_tools.retrieve_evidence(
            corpus_id=str(corpus.corpus_id),
            query="AX-200A Rulman Bakım Aralığı kaç saat?",
            snapshot_id=str(snap_1),
            mode="current",
            scope={"family_code": "AX-200"},
            max_context_tokens=800,
        )
        assert pack_cur["status"] == "ok"
        assert pack_cur["tokens_used"] <= 800
        assert all(c["revision_label"] == "R2-A" for c in pack_cur["citations"])
        top_cit = pack_cur["citations"][0]
        assert len(top_cit["bboxes"]) >= 1

        # Historical `as_of` mode (2025-06-15 -> selects R1 = 500 saat!)
        pack_hist = await agent_tools.retrieve_evidence(
            corpus_id=str(corpus.corpus_id),
            query="AX-200 Rulman Bakım Aralığı kaç saat?",
            snapshot_id=str(snap_1),
            mode="as_of",
            effective_date="2025-06-15",
            scope={"family_code": "AX-200"},
        )
        assert pack_hist["status"] == "ok"
        assert all(c["revision_label"] == "R1" for c in pack_hist["citations"])

        # Tool 3: expand_citation + proxied physical page PNG preview from DocFlow!
        expanded = await agent_tools.expand_citation(citation_id=top_cit["citation_id"], window=1)
        assert len(expanded["elements"]) >= 1
        png_bytes = await rag_reader.get_citation_preview(UUID(top_cit["citation_id"]))
        assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

        # Tool 4: compare_versions across R1 and R2-A packages
        diff = await agent_tools.compare_versions(
            corpus_id=str(corpus.corpus_id),
            base_package_id=str(j1_done.package_id),
            target_package_id=str(j2_done.package_id),
        )
        assert any(
            c["change_type"] == "modified"
            and c["before_numeric"] == "500"
            and c["after_numeric"] == "750"
            for c in diff["changes"]
        )

        # Tool 5: answer_verified
        ans = await agent_tools.answer_verified(
            corpus_id=str(corpus.corpus_id),
            query="Maksimum Çalışma Basıncı kaç bar?",
            snapshot_id=str(snap_1),
            scope={"family_code": "AX-200"},
        )
        assert ans["status"] == "ok"
        assert len(ans["claims"]) == 1

        # 4. Re-index corpus under a new embedding/enrichment profile WITHOUT touching DocFlow!
        new_snap = await rag_admin.reindex_corpus(
            corpus.corpus_id,
            IndexProfile(enrichment_version="section-table-v2"),
        )
        assert new_snap.snapshot_id != snap_1
        assert new_snap.parent_snapshot_id == snap_1

        # 5. Delete source in DocFlow -> re-sync in RagFlow removes deleted source!
        async with DocFlowClient(
            base_url="http://docflow.local",
            bearer_token="dev-tenant-a-admin",
            transport=df_transport,
        ) as df_client:
            await df_client.delete_source(src_r2.source_id)

        sync2 = await rag_admin.trigger_sync(corpus.corpus_id)
        sync2_done = await rag_admin.get_sync_job(sync2.job_id)
        assert sync2_done.status == "succeeded"
        assert src_r2.source_id in sync2_done.removed_sources
