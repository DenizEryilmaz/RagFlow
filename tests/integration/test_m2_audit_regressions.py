"""Audit regression tests for RagFlow: dev-token fail-closed gate, mixed embedding profile guard, and Qdrant claim extraction."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from qdrant_client import QdrantClient

from ragflow.api.app import DEFAULT_DEV_TOKENS, load_tokens_from_env
from ragflow.domain.contracts import AnswerRequest, CreateCorpusRequest, CreateSyncJobRequest, IndexProfile
from ragflow.retrieval.hybrid import CharNgramHashEmbedder
from ragflow.retrieval.qdrant_index import QdrantHybridSearchIndex
from ragflow.service import MixedIndexProfileError, RagFlowService


def test_dev_tokens_are_disabled_when_local_dev_is_off_in_ragflow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGFLOW_LOCAL_DEV", "0")
    monkeypatch.delenv("RAGFLOW_TOKENS_FILE", raising=False)
    assert load_tokens_from_env(DEFAULT_DEV_TOKENS) == {}


@pytest.mark.asyncio
async def test_qdrant_backed_ragflow_syncs_from_docflow_and_extracts_numeric_claim_and_guards_profile(
    tmp_path: Path,
) -> None:
    pytest.importorskip("docflow", reason="Sibling docflow checkout required for live cross-service Qdrant sync test")
    import fitz
    from docflow.api.app import DEFAULT_DEV_TOKENS as DOCFLOW_TOKENS, create_app as create_docflow_app
    from docflow.integrations.client import DocFlowClient
    from docflow.packaging.service import SourcePackageService

    def _build_spec_pdf(line: str) -> bytes:
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 90), line, fontsize=12)
        return doc.tobytes()
    df_pkg = SourcePackageService(storage_dir=tmp_path / "df")
    df_app = create_docflow_app(token_registry=DOCFLOW_TOKENS, package_service=df_pkg)
    df_transport = httpx.ASGITransport(app=df_app)

    async with DocFlowClient(
        base_url="http://docflow.test",
        bearer_token="dev-tenant-a-admin",
        transport=df_transport,
    ) as df_client:
        src = await df_client.upload_source(
            filename="el330.pdf",
            content=_build_spec_pdf("EL-330 Short-Circuit Breaking Current: 40 kA"),
        )
        job = await df_client.create_processing_job(src.source_id, profile="fast")
        df_pkg.execute_job(job.job_id)

    q_client = QdrantClient(location=":memory:")
    rag_svc = RagFlowService(
        docflow_token="dev-tenant-a-admin",
        docflow_transport=df_transport,
        index_factory=lambda _prof: QdrantHybridSearchIndex(
            client=q_client,
            collection_name="ragflow_qdrant_test",
            embedder=CharNgramHashEmbedder(dim=384),
        ),
    )
    admin = DEFAULT_DEV_TOKENS["dev-tenant-a-admin"]
    corpus, _ = rag_svc.create_corpus(
        admin,
        CreateCorpusRequest(code="breakers", title="Breakers", docflow_base_url="http://docflow.test"),
    )
    sjob, _ = rag_svc.create_sync_job(admin, corpus.corpus_id, CreateSyncJobRequest())
    done = await rag_svc.execute_sync_job(sjob.job_id, CreateSyncJobRequest())
    assert done.status == "succeeded"

    ans = rag_svc.answer(
        admin,
        AnswerRequest(
            corpus_id=corpus.corpus_id,
            query="What is the EL-330 short-circuit breaking current?",
            provider="extractive",
        ),
    )
    assert ans.status == "ok"
    assert len(ans.claims) == 1
    assert ans.claims[0].numeric_value == Decimal("40")
    assert ans.claims[0].unit == "kA"

    # Upload a 2nd package while tampering 1st package's recorded profile hash -> snapshot publish rejects mixed profile
    async with DocFlowClient(
        base_url="http://docflow.test",
        bearer_token="dev-tenant-a-admin",
        transport=df_transport,
    ) as df_client:
        src2 = await df_client.upload_source(
            filename="el331.pdf",
            content=_build_spec_pdf("EL-331 Breaking Current: 50 kA"),
        )
        job2 = await df_client.create_processing_job(src2.source_id, profile="fast")
        j2_done = df_pkg.execute_job(job2.job_id)

    first_pkg_id = next(iter(rag_svc._packages.keys()))
    rag_svc._package_profile_hash[(corpus.corpus_id, first_pkg_id)] = "0" * 64
    assert j2_done.package_id is not None
    sjob2, _ = rag_svc.create_sync_job(admin, corpus.corpus_id, CreateSyncJobRequest(package_ids=[j2_done.package_id]))
    failed = await rag_svc.execute_sync_job(sjob2.job_id, CreateSyncJobRequest(package_ids=[j2_done.package_id]))
    assert failed.status == "failed"
    assert failed.error_code == "MIXED_INDEX_PROFILE"
