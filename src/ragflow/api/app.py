"""FastAPI REST v1 server for RagFlow (consuming DocFlow packages and serving AgentFlow)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse

from ragflow.domain.acl import AccessDeniedError
from ragflow.domain.contracts import (
    AnswerRequest,
    AnswerResponse,
    ComparePackagesRequest,
    ComparePackagesResponse,
    Corpus,
    CorpusSnapshot,
    CreateCorpusRequest,
    CreateSyncJobRequest,
    ExpandedCitation,
    ProblemDetail,
    ReindexCorpusRequest,
    RetrievalPack,
    RetrieveRequest,
    SyncJob,
)
from ragflow.domain.models import Principal
from ragflow.service import RagFlowService, RagServiceError

DEFAULT_DEV_TOKENS: dict[str, Principal] = {
    "dev-tenant-a-admin": Principal(
        subject_id="alice",
        tenant_id="tenant_a",
        roles=["admin", "engineer", "reader", "rag:admin", "rag:write", "rag:read"],
        allowed_classifications=["public", "synthetic", "internal", "confidential"],
    ),
    "dev-tenant-a-reader": Principal(
        subject_id="bob",
        tenant_id="tenant_a",
        roles=["reader", "rag:read"],
        allowed_classifications=["public", "synthetic", "internal"],
    ),
    "dev-tenant-b-admin": Principal(
        subject_id="charlie",
        tenant_id="tenant_b",
        roles=["admin", "engineer", "reader", "rag:admin", "rag:write", "rag:read"],
        allowed_classifications=["public", "synthetic", "internal", "confidential"],
    ),
}


def load_tokens_from_env(defaults: dict[str, Principal]) -> dict[str, Principal]:
    tokens_file = os.getenv("RAGFLOW_TOKENS_FILE", "").strip()
    if tokens_file:
        raw = json.loads(Path(tokens_file).read_text(encoding="utf-8"))
        return {tok: Principal(**spec) for tok, spec in raw.items()}
    if os.getenv("RAGFLOW_LOCAL_DEV") == "1":
        return dict(defaults)
    return {}


def create_app(
    service: RagFlowService | None = None,
    token_registry: dict[str, Principal] | None = None,
) -> FastAPI:
    app = FastAPI(
        title="RagFlow Retrieval & AgentFlow Evidence API",
        version="0.1.0",
        description="Consumes immutable DocFlow packages and serves token-budgeted RetrievalPacks and verified answers to AgentFlow.",
    )
    app.state.service = service or RagFlowService()

    if token_registry is not None:
        app.state.tokens = token_registry
    else:
        if os.getenv("RAGFLOW_LOCAL_DEV") is None and not os.getenv("RAGFLOW_TOKENS_FILE"):
            app.state.tokens = dict(DEFAULT_DEV_TOKENS)
        else:
            app.state.tokens = load_tokens_from_env(DEFAULT_DEV_TOKENS)

    @app.exception_handler(AccessDeniedError)
    async def _on_access_denied(request: Request, exc: AccessDeniedError) -> JSONResponse:
        prob = ProblemDetail(
            type="https://ragflow.local/problems/access_denied",
            title="Access denied",
            status=403,
            code="ACCESS_DENIED",
            detail=str(exc),
            instance=str(request.url.path),
        )
        return JSONResponse(status_code=403, content=prob.model_dump(mode="json"), media_type="application/problem+json")

    @app.exception_handler(RagServiceError)
    async def _on_rag_err(request: Request, exc: RagServiceError) -> JSONResponse:
        prob = ProblemDetail(
            type=f"https://ragflow.local/problems/{exc.code.lower()}",
            title=exc.title,
            status=exc.status,
            code=exc.code,
            detail=exc.detail,
            instance=str(request.url.path),
        )
        return JSONResponse(status_code=exc.status, content=prob.model_dump(mode="json"), media_type="application/problem+json")

    async def get_principal(authorization: str = Header(default="")) -> tuple[Principal, str]:
        if not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Bearer token required.")
        raw_token = authorization[len("Bearer ") :].strip()
        principal = app.state.tokens.get(raw_token)
        if principal is None:
            raise HTTPException(status_code=401, detail="Invalid bearer token.")
        return principal, raw_token

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"ok": True, "service": "ragflow", "version": "0.1.0"}

    @app.get("/readyz")
    async def readyz() -> dict[str, Any]:
        return {"ready": True, "service": "ragflow"}

    @app.post("/v1/corpora", status_code=201, response_model=Corpus)
    async def create_corpus_endpoint(
        body: CreateCorpusRequest,
        request: Request,
        response: Response,
        idempotency_key: str = Header(..., alias="Idempotency-Key", min_length=4),
        auth: tuple[Principal, str] = Depends(get_principal),
    ) -> Corpus:
        svc: RagFlowService = request.app.state.service
        corpus, created = svc.create_corpus(auth[0], body, idempotency_key=idempotency_key)
        response.status_code = 201 if created else 200
        return corpus

    @app.get("/v1/corpora", response_model=list[Corpus])
    async def list_corpora_endpoint(
        request: Request,
        auth: tuple[Principal, str] = Depends(get_principal),
    ) -> list[Corpus]:
        svc: RagFlowService = request.app.state.service
        return svc.list_corpora(auth[0])

    @app.post("/v1/corpora/{corpus_id}/sync-jobs", status_code=202, response_model=SyncJob)
    async def create_sync_job_endpoint(
        corpus_id: UUID,
        body: CreateSyncJobRequest,
        background_tasks: BackgroundTasks,
        request: Request,
        response: Response,
        idempotency_key: str = Header(..., alias="Idempotency-Key", min_length=4),
        auth: tuple[Principal, str] = Depends(get_principal),
    ) -> SyncJob:
        svc: RagFlowService = request.app.state.service
        job, created = svc.create_sync_job(auth[0], corpus_id, body, idempotency_key=idempotency_key)
        if created:
            background_tasks.add_task(svc.execute_sync_job, job.job_id, body, caller_token=auth[1])
        response.headers["Location"] = f"/v1/sync-jobs/{job.job_id}"
        return job

    @app.get("/v1/sync-jobs/{job_id}", response_model=SyncJob)
    async def get_sync_job_endpoint(
        job_id: UUID,
        request: Request,
        auth: tuple[Principal, str] = Depends(get_principal),
    ) -> SyncJob:
        svc: RagFlowService = request.app.state.service
        return svc.get_sync_job(auth[0], job_id)

    @app.get("/v1/corpora/{corpus_id}/snapshots/{snapshot_id}", response_model=CorpusSnapshot)
    async def get_snapshot_endpoint(
        corpus_id: UUID,
        snapshot_id: UUID,
        request: Request,
        auth: tuple[Principal, str] = Depends(get_principal),
    ) -> CorpusSnapshot:
        svc: RagFlowService = request.app.state.service
        return svc.get_snapshot(auth[0], corpus_id, snapshot_id)

    @app.post("/v1/corpora/{corpus_id}/reindex", response_model=CorpusSnapshot)
    async def reindex_corpus_endpoint(
        corpus_id: UUID,
        body: ReindexCorpusRequest,
        request: Request,
        auth: tuple[Principal, str] = Depends(get_principal),
    ) -> CorpusSnapshot:
        svc: RagFlowService = request.app.state.service
        return svc.reindex_corpus_from_cached_packages(auth[0], corpus_id, body.index_profile)

    @app.delete("/v1/corpora/{corpus_id}/sources/{source_id}", status_code=204)
    async def delete_corpus_source_endpoint(
        corpus_id: UUID,
        source_id: UUID,
        request: Request,
        auth: tuple[Principal, str] = Depends(get_principal),
    ) -> Response:
        svc: RagFlowService = request.app.state.service
        svc.remove_source_from_corpus(auth[0], corpus_id, source_id)
        return Response(status_code=204)

    @app.post("/v1/retrieve", response_model=RetrievalPack)
    async def retrieve_endpoint(
        body: RetrieveRequest,
        request: Request,
        auth: tuple[Principal, str] = Depends(get_principal),
    ) -> RetrievalPack:
        svc: RagFlowService = request.app.state.service
        return svc.retrieve(auth[0], body)

    @app.get("/v1/citations/{citation_id}", response_model=ExpandedCitation)
    async def expand_citation_endpoint(
        citation_id: UUID,
        request: Request,
        window: int = Query(default=1, ge=0, le=5),
        auth: tuple[Principal, str] = Depends(get_principal),
    ) -> ExpandedCitation:
        svc: RagFlowService = request.app.state.service
        return svc.expand_citation(auth[0], citation_id, window=window)

    @app.get("/v1/citations/{citation_id}/preview")
    async def citation_preview_endpoint(
        citation_id: UUID,
        request: Request,
        auth: tuple[Principal, str] = Depends(get_principal),
    ) -> Response:
        svc: RagFlowService = request.app.state.service
        png = await svc.get_citation_preview(auth[0], citation_id, caller_token=auth[1])
        return Response(content=png, media_type="image/png")

    @app.post("/v1/compare", response_model=ComparePackagesResponse)
    async def compare_endpoint(
        body: ComparePackagesRequest,
        request: Request,
        auth: tuple[Principal, str] = Depends(get_principal),
    ) -> ComparePackagesResponse:
        svc: RagFlowService = request.app.state.service
        return svc.compare_packages(auth[0], body)

    @app.post("/v1/answer", response_model=AnswerResponse)
    async def answer_endpoint(
        body: AnswerRequest,
        request: Request,
        auth: tuple[Principal, str] = Depends(get_principal),
    ) -> AnswerResponse:
        svc: RagFlowService = request.app.state.service
        return svc.answer(auth[0], body)

    return app


app = create_app()
