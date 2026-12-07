"""Regression test in RagFlow: changing `top_k` MUST NEVER alter `conflict` status across equal-authority packages."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

pytest.importorskip("docflow", reason="Sibling docflow checkout required for live cross-service conflict test")

from docflow.api.app import DEFAULT_DEV_TOKENS as DOCFLOW_TOKENS, create_app as create_docflow_app
from docflow.integrations.client import DocFlowClient
from docflow.packaging.service import SourcePackageService
from fixtures.generate_mini_corpus import generate_corpus
from ragflow.api.app import DEFAULT_DEV_TOKENS as RAGFLOW_TOKENS
from ragflow.domain.contracts import CreateCorpusRequest, CreateSyncJobRequest, RetrieveRequest
from ragflow.domain.models import QueryScopeInput
from ragflow.service import RagFlowService


@pytest.mark.asyncio
async def test_topk_variation_never_changes_conflict_status_in_ragflow(tmp_path: Path) -> None:
    generate_corpus()
    corpus_dir = Path(__file__).resolve().parents[3] / "docflow" / "fixtures" / "corpus"
    pdf_a = (corpus_dir / "ax200_r1.pdf").read_bytes()
    pdf_b = (corpus_dir / "ax200_r2_a.pdf").read_bytes()

    df_pkg = SourcePackageService(storage_dir=tmp_path / "docflow_pkg")
    df_app = create_docflow_app(token_registry=DOCFLOW_TOKENS, package_service=df_pkg)
    df_transport = httpx.ASGITransport(app=df_app)

    async with DocFlowClient(
        base_url="http://docflow.test",
        bearer_token="dev-tenant-a-admin",
        transport=df_transport,
    ) as df_client:
        for label, raw in (("REV-A", pdf_a), ("REV-B", pdf_b)):
            src = await df_client.upload_source(
                filename=f"{label.lower()}.pdf",
                content=raw,
                metadata={
                    "revision_metadata": {
                        "family_code": "CONF-100",
                        "revision_label": label,
                        "status": "approved",
                        "valid_from": "2025-01-01",
                    }
                },
            )
            job = await df_client.create_processing_job(src.source_id, profile="fast")
            df_pkg.execute_job(job.job_id)

    rag_svc = RagFlowService(
        docflow_token="dev-tenant-a-admin",
        docflow_transport=df_transport,
    )
    principal = RAGFLOW_TOKENS["dev-tenant-a-admin"]
    corpus, _ = rag_svc.create_corpus(
        principal,
        CreateCorpusRequest(code="conf-corpus", title="Conflict Test", docflow_base_url="http://docflow.test"),
    )
    sync_job, _ = rag_svc.create_sync_job(principal, corpus.corpus_id, CreateSyncJobRequest())
    done_sync = await rag_svc.execute_sync_job(sync_job.job_id, CreateSyncJobRequest())
    assert done_sync.status == "succeeded"
    assert done_sync.imported_packages == 2

    for k in (1, 2, 3, 5, 10, 20):
        pack = rag_svc.retrieve(
            principal,
            RetrieveRequest(
                corpus_id=corpus.corpus_id,
                query="Rulman Bakım Aralığı kaç saat?",
                scope=QueryScopeInput(family_code="CONF-100"),
                top_k=k,
            ),
        )
        assert pack.status == "conflict", f"Expected conflict for top_k={k}, got {pack.status}"
