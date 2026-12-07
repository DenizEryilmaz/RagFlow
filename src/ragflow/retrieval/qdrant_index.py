"""Qdrant-backed Hybrid Search Index (Dense + Sparse BM25 IDF + Exact Identifier Pre-Filter + RRF + Reranker)."""
from __future__ import annotations

import hashlib
from typing import Any
from uuid import UUID

from qdrant_client import QdrantClient, models

from ragflow.core.canonical import extract_identifiers
from ragflow.domain.models import EvidenceElement
from ragflow.retrieval.hybrid import (
    CharNgramHashEmbedder,
    DenseEmbedder,
    RetrievalMode,
    ScoredCandidate,
    tokenize_lexical,
)
from ragflow.retrieval.reranker import CandidateReranker


def _token_to_sparse_id(token: str) -> int:
    """Map lexical token deterministically to positive 31-bit integer index for Qdrant SparseVector."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def _build_sparse_tf_vector(tokens: list[str], avg_dl: float = 32.0, k1: float = 1.5, b: float = 0.75) -> models.SparseVector:
    if not tokens:
        return models.SparseVector(indices=[], values=[])
    counts: dict[int, int] = {}
    for tok in tokens:
        idx = _token_to_sparse_id(tok)
        counts[idx] = counts.get(idx, 0) + 1
    dl = len(tokens)
    sorted_items = sorted(counts.items(), key=lambda x: x[0])
    indices = [idx for idx, _ in sorted_items]
    values = [
        float((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))))
        for _, tf in sorted_items
    ]
    return models.SparseVector(indices=indices, values=values)


def _build_sparse_query_vector(tokens: list[str]) -> models.SparseVector:
    if not tokens:
        return models.SparseVector(indices=[], values=[])
    counts: dict[int, float] = {}
    for tok in tokens:
        idx = _token_to_sparse_id(tok)
        counts[idx] = counts.get(idx, 0.0) + 1.0
    sorted_items = sorted(counts.items(), key=lambda x: x[0])
    return models.SparseVector(
        indices=[i for i, _ in sorted_items],
        values=[v for _, v in sorted_items],
    )


class QdrantHybridSearchIndex:
    """Production & benchmark hybrid index powered by Qdrant (remote server or embedded local mode)."""

    sparse_analyzer_version = "qdrant-bm25-idf-tr-en-v1"

    def __init__(
        self,
        *,
        client: QdrantClient | None = None,
        url: str | None = None,
        collection_name: str = "docflow_evidence_v1",
        embedder: DenseEmbedder | None = None,
        vector_dim: int = 384,
        reranker: CandidateReranker | None = None,
    ):
        if client is not None:
            self.client = client
        elif url:
            self.client = QdrantClient(url=url, timeout=15, check_compatibility=False)
        else:
            self.client = QdrantClient(location=":memory:")

        self.collection_name = collection_name
        self.embedder: Any = embedder or CharNgramHashEmbedder(dim=vector_dim)
        self.vector_dim = vector_dim
        self.reranker = reranker
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection_name):
            return
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=self.vector_dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
        for field_name in ("tenant_id", "ingestion_run_id", "revision_id", "identifiers_exact", "element_type"):
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
            except Exception:
                # Embedded :memory: mode accepts filter conditions directly without explicit index creation
                pass

    def _encode_passages(self, texts: list[str]) -> Any:
        try:
            return self.embedder.encode(texts, is_query=False)
        except TypeError:
            return self.embedder.encode(texts)

    def _encode_query(self, query: str) -> list[float]:
        try:
            vec = self.embedder.encode([query], is_query=True)[0]
        except TypeError:
            vec = self.embedder.encode([query])[0]
        return [float(x) for x in vec.tolist()]

    def index_run(self, ingestion_run_id: UUID, elements: list[EvidenceElement]) -> int:
        searchable = [
            el
            for el in elements
            if el.normalized_text.strip() and "needs_review" not in el.quality_flags
        ]
        if not searchable:
            return 0

        dense_mat = self._encode_passages([el.normalized_text for el in searchable])
        tokenized = [tokenize_lexical(el.normalized_text) for el in searchable]
        avg_dl = max(1.0, sum(len(t) for t in tokenized) / len(tokenized))

        points: list[models.PointStruct] = []
        for idx, el in enumerate(searchable):
            sparse_vec = _build_sparse_tf_vector(tokenized[idx], avg_dl=avg_dl)
            dense_vec = [float(x) for x in dense_mat[idx].tolist()]
            points.append(
                models.PointStruct(
                    id=str(el.evidence_id),
                    vector={
                        "dense": dense_vec,
                        "sparse": sparse_vec,
                    },
                    payload={
                        "tenant_id": el.tenant_id,
                        "family_id": str(el.family_id),
                        "revision_id": str(el.revision_id),
                        "ingestion_run_id": str(ingestion_run_id),
                        "page_number": el.page_number,
                        "element_type": el.element_type,
                        "identifiers_exact": list(el.identifiers_exact),
                        "element_json": el.model_dump(mode="json"),
                    },
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
        return len(points)

    def purge_runs(self, ingestion_run_ids: list[UUID]) -> int:
        if not ingestion_run_ids:
            return 0
        run_strs = [str(r) for r in ingestion_run_ids]
        flt = models.Filter(
            must=[
                models.FieldCondition(
                    key="ingestion_run_id",
                    match=models.MatchAny(any=run_strs),
                )
            ]
        )
        cnt = self.client.count(collection_name=self.collection_name, count_filter=flt, exact=True).count
        if cnt > 0:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(filter=flt),
                wait=True,
            )
        return int(cnt)

    def search(
        self,
        *,
        tenant_id: str,
        eligible_run_ids: set[UUID],
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        use_reranker: bool | None = None,
    ) -> list[ScoredCandidate]:
        """Execute strictly pre-filtered Qdrant retrieval (Exact ID + Sparse BM25 + Dense + RRF + optional Rerank)."""
        if not eligible_run_ids or not query.strip():
            return []

        base_must: list[Any] = [
            models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
            models.FieldCondition(
                key="ingestion_run_id",
                match=models.MatchAny(any=[str(r) for r in eligible_run_ids]),
            ),
        ]
        base_filter = models.Filter(must=base_must)

        _, query_exact_ids = extract_identifiers(query)
        q_tokens = tokenize_lexical(query)
        sparse_q = _build_sparse_query_vector(q_tokens)
        dense_q = self._encode_query(query)

        should_rerank = (self.reranker is not None) if use_reranker is None else (use_reranker and self.reranker is not None)
        fetch_limit = max(top_k * 4, 20) if should_rerank else max(top_k * 2, 10)

        # Track per-channel rank signals for diagnostics and downstream relevance gating
        exact_rank_map: dict[str, int] = {}
        bm25_rank_map: dict[str, int] = {}
        dense_rank_map: dict[str, int] = {}
        dense_score_map: dict[str, float] = {}

        if query_exact_ids:
            exact_flt = models.Filter(
                must=[
                    *base_must,
                    models.FieldCondition(
                        key="identifiers_exact",
                        match=models.MatchAny(any=query_exact_ids),
                    ),
                ]
            )
            exact_pts, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=exact_flt,
                limit=fetch_limit,
                with_payload=True,
                with_vectors=False,
            )
            exact_rank_map = {str(pt.id): r_idx + 1 for r_idx, pt in enumerate(exact_pts)}

        if mode in ("bm25", "hybrid") and sparse_q.indices:
            sp_res = self.client.query_points(
                collection_name=self.collection_name,
                query=sparse_q,
                using="sparse",
                query_filter=base_filter,
                limit=fetch_limit,
                with_payload=True,
            ).points
            bm25_rank_map = {str(pt.id): r_idx + 1 for r_idx, pt in enumerate(sp_res)}

        if mode in ("dense", "hybrid"):
            dn_res = self.client.query_points(
                collection_name=self.collection_name,
                query=dense_q,
                using="dense",
                query_filter=base_filter,
                limit=fetch_limit,
                with_payload=True,
            ).points
            dense_rank_map = {str(pt.id): r_idx + 1 for r_idx, pt in enumerate(dn_res)}
            dense_score_map = {str(pt.id): round(float(pt.score), 6) for pt in dn_res}

        if mode == "exact_only":
            if not query_exact_ids:
                return []
            exact_flt = models.Filter(
                must=[
                    *base_must,
                    models.FieldCondition(
                        key="identifiers_exact",
                        match=models.MatchAny(any=query_exact_ids),
                    ),
                ]
            )
            pts = self.client.query_points(
                collection_name=self.collection_name,
                query=dense_q,
                using="dense",
                query_filter=exact_flt,
                limit=fetch_limit,
                with_payload=True,
            ).points
        elif mode == "bm25":
            if not sparse_q.indices:
                return []
            pts = sp_res
        elif mode == "dense":
            pts = dn_res
        else:
            # Native Qdrant RRF across Dense + Sparse + optional Exact-Identifier Prefetch!
            prefetches: list[models.Prefetch] = [
                models.Prefetch(query=dense_q, using="dense", filter=base_filter, limit=fetch_limit),
            ]
            if sparse_q.indices:
                prefetches.append(
                    models.Prefetch(query=sparse_q, using="sparse", filter=base_filter, limit=fetch_limit)
                )
            if query_exact_ids:
                exact_flt = models.Filter(
                    must=[
                        *base_must,
                        models.FieldCondition(
                            key="identifiers_exact",
                            match=models.MatchAny(any=query_exact_ids),
                        ),
                    ]
                )
                prefetches.append(
                    models.Prefetch(query=dense_q, using="dense", filter=exact_flt, limit=fetch_limit)
                )
            pts = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=prefetches,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=base_filter,
                limit=fetch_limit,
                with_payload=True,
            ).points

        candidates: list[ScoredCandidate] = []
        for pt in pts:
            payload = pt.payload or {}
            # Double-check tenant & run eligibility invariant in application code too
            if payload.get("tenant_id") != tenant_id:
                continue
            run_uuid = UUID(str(payload["ingestion_run_id"]))
            if run_uuid not in eligible_run_ids:
                continue
            el = EvidenceElement(**payload["element_json"])
            pid = str(pt.id)
            score = float(pt.score)
            if el.element_type == "table_cell":
                score *= 1.06
            candidates.append(
                ScoredCandidate(
                    element=el,
                    score=round(score, 6),
                    exact_id_rank=exact_rank_map.get(pid),
                    bm25_rank=bm25_rank_map.get(pid),
                    dense_rank=dense_rank_map.get(pid),
                    dense_score=dense_score_map.get(pid),
                )
            )

        candidates.sort(key=lambda c: c.score, reverse=True)

        if should_rerank and self.reranker is not None and candidates:
            return self.reranker.rerank(
                query,
                candidates,
                eligible_run_ids=eligible_run_ids,
                top_k=top_k,
            )
        return candidates[:top_k]
