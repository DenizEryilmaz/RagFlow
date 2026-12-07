"""Filtered hybrid search engine (Exact Identifier + Turkish-aware BM25 + Dense vectors + RRF)."""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Literal, Protocol
from uuid import UUID

import numpy as np

from ragflow.core.canonical import extract_identifiers
from ragflow.domain.models import EvidenceElement

RetrievalMode = Literal["hybrid", "bm25", "dense", "exact_only"]

_TOKEN_RE = re.compile(r"[a-z0-9çğıöşü]+(?:[-.:/][a-z0-9çğıöşü]+)*")

_STOPWORDS_TR_EN = frozenset(
    {
        "ve",
        "veya",
        "için",
        "icin",
        "ile",
        "bu",
        "bir",
        "de",
        "da",
        "mi",
        "mı",
        "mu",
        "mü",
        "ne",
        "nedir",
        "kaç",
        "kac",
        "olan",
        "olarak",
        "the",
        "is",
        "are",
        "of",
        "for",
        "in",
        "on",
        "to",
        "and",
        "or",
        "what",
        "which",
    }
)


def fold_turkish_lower(text: str) -> str:
    """Accurate Turkish/English case-folding avoiding U+0307 combining-dot mismatch."""
    return (text or "").replace("İ", "i").replace("I", "ı").lower()


def tokenize_lexical(text: str) -> list[str]:
    lowered = fold_turkish_lower(text)
    tokens = _TOKEN_RE.findall(lowered)
    return [t for t in tokens if t not in _STOPWORDS_TR_EN and len(t) >= 2]


class DenseEmbedder(Protocol):
    model_id: str
    model_revision: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


class CharNgramHashEmbedder:
    """Fast, zero-network CPU baseline dense embedder (explicitly labeled as non-neural baseline)."""

    model_id = "char-word-ngram-hash-384-baseline"
    model_revision = "v1"

    def __init__(self, dim: int = 384):
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, txt in enumerate(texts):
            clean = fold_turkish_lower(txt)
            words = tokenize_lexical(clean)
            features: list[str] = [f"w:{w}" for w in words]
            padded = f" {clean} "
            for n in (3, 4):
                if len(padded) >= n:
                    features.extend(padded[i : i + n] for i in range(len(padded) - n + 1))
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest, "little")
                bucket = h % self.dim
                sign = 1.0 if ((h >> 32) & 1) == 0 else -1.0
                mat[row_idx, bucket] += sign
            norm = float(np.linalg.norm(mat[row_idx]))
            if norm > 1e-8:
                mat[row_idx] /= norm
        return mat


@dataclass(frozen=True)
class ScoredCandidate:
    element: EvidenceElement
    score: float
    exact_id_rank: int | None = None
    bm25_rank: int | None = None
    dense_rank: int | None = None
    dense_score: float | None = None


@dataclass
class _IndexedEntry:
    element: EvidenceElement
    tokens: list[str]
    tf: dict[str, int]
    dense_vec: np.ndarray


class HybridSearchIndex:
    """In-process filtered hybrid index enforcing strict tenant + eligible_ingestion_run_id isolation."""

    sparse_analyzer_version = "tr-en-bm25-v1"

    def __init__(self, embedder: DenseEmbedder | None = None):
        self.embedder: DenseEmbedder = embedder or CharNgramHashEmbedder()
        self._by_run: dict[UUID, list[_IndexedEntry]] = {}

    def index_run(self, ingestion_run_id: UUID, elements: list[EvidenceElement]) -> int:
        searchable = [
            el
            for el in elements
            if el.normalized_text.strip() and "needs_review" not in el.quality_flags
        ]
        if not searchable:
            self._by_run[ingestion_run_id] = []
            return 0

        vecs = self.embedder.encode([el.normalized_text for el in searchable])
        entries: list[_IndexedEntry] = []
        for idx, el in enumerate(searchable):
            toks = tokenize_lexical(el.normalized_text)
            tf: dict[str, int] = {}
            for tok in toks:
                tf[tok] = tf.get(tok, 0) + 1
            entries.append(_IndexedEntry(element=el, tokens=toks, tf=tf, dense_vec=vecs[idx]))

        self._by_run[ingestion_run_id] = entries
        return len(entries)

    def purge_runs(self, ingestion_run_ids: list[UUID]) -> int:
        removed = 0
        for rid in ingestion_run_ids:
            if rid in self._by_run:
                removed += len(self._by_run.pop(rid))
        return removed

    def search(
        self,
        *,
        tenant_id: str,
        eligible_run_ids: set[UUID],
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        rrf_k: int = 60,
        use_reranker: bool | None = None,
    ) -> list[ScoredCandidate]:
        """Search strictly inside `eligible_run_ids` belonging to `tenant_id`."""
        if not eligible_run_ids or not query.strip():
            return []

        pool: list[_IndexedEntry] = []
        for rid in eligible_run_ids:
            for entry in self._by_run.get(rid, []):
                if entry.element.tenant_id == tenant_id:
                    pool.append(entry)

        if not pool:
            return []

        # Prefer fine-grained evidence elements (`table_cell`, `paragraph`, `list_item`) slightly over whole `table` dumps
        _, query_exact_ids = extract_identifiers(query)
        query_id_set = set(query_exact_ids)

        # Channel 1: Exact Identifier matching (AX-200 != AX-200A!)
        exact_scored: list[tuple[int, float]] = []
        if query_id_set:
            for i, entry in enumerate(pool):
                el_ids = set(entry.element.identifiers_exact)
                overlap = len(query_id_set.intersection(el_ids))
                if overlap > 0:
                    specificity = 1.1 if entry.element.element_type == "table_cell" else 1.0
                    exact_scored.append((i, overlap * specificity))
            exact_scored.sort(key=lambda x: x[1], reverse=True)
        exact_ranks = {i: rank + 1 for rank, (i, _) in enumerate(exact_scored)}

        # Channel 2: BM25 over the eligible pool
        bm25_ranks: dict[int, int] = {}
        bm25_raw: dict[int, float] = {}
        if mode in ("hybrid", "bm25"):
            q_tokens = tokenize_lexical(query)
            if q_tokens:
                n_docs = len(pool)
                avgdl = max(1.0, sum(len(e.tokens) for e in pool) / n_docs)
                df: dict[str, int] = {}
                for q_tok in set(q_tokens):
                    df[q_tok] = sum(1 for e in pool if q_tok in e.tf)

                k1, b = 1.5, 0.75
                scored_bm25: list[tuple[int, float]] = []
                for i, entry in enumerate(pool):
                    dl = len(entry.tokens)
                    score = 0.0
                    for q_tok in q_tokens:
                        f = entry.tf.get(q_tok, 0)
                        if f == 0:
                            continue
                        n_q = df.get(q_tok, 0)
                        idf = math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))
                        denom = f + k1 * (1.0 - b + b * (dl / avgdl))
                        score += idf * ((f * (k1 + 1.0)) / denom)
                    if score > 0.0:
                        if entry.element.element_type == "table_cell":
                            score *= 1.08
                        scored_bm25.append((i, score))
                        bm25_raw[i] = score
                scored_bm25.sort(key=lambda x: x[1], reverse=True)
                bm25_ranks = {i: rank + 1 for rank, (i, _) in enumerate(scored_bm25)}

        # Channel 3: Dense cosine similarity
        dense_ranks: dict[int, int] = {}
        dense_raw: dict[int, float] = {}
        if mode in ("hybrid", "dense"):
            q_vec = self.embedder.encode([query])[0]
            if float(np.linalg.norm(q_vec)) > 1e-8:
                doc_mat = np.vstack([e.dense_vec for e in pool])
                sims = doc_mat @ q_vec
                scored_dense = [(i, float(sims[i])) for i in range(len(pool)) if float(sims[i]) > 0.05]
                scored_dense.sort(key=lambda x: x[1], reverse=True)
                dense_ranks = {i: rank + 1 for rank, (i, _) in enumerate(scored_dense)}
                dense_raw = dict(scored_dense)

        # Combine ranks according to mode
        final_scores: list[ScoredCandidate] = []
        for i, entry in enumerate(pool):
            e_rank = exact_ranks.get(i)
            b_rank = bm25_ranks.get(i)
            d_rank = dense_ranks.get(i)

            if mode == "exact_only":
                if e_rank is None:
                    continue
                s = 1.0 / (rrf_k + e_rank)
            elif mode == "bm25":
                if b_rank is None:
                    continue
                s = bm25_raw[i]
            elif mode == "dense":
                if d_rank is None:
                    continue
                s = dense_raw[i]
            else:
                # Hybrid RRF across Exact Identifier (1.5x weight when matched), BM25, and Dense
                if e_rank is None and b_rank is None and d_rank is None:
                    continue
                s = 0.0
                if e_rank is not None:
                    s += 1.5 / (rrf_k + e_rank)
                if b_rank is not None:
                    s += 1.0 / (rrf_k + b_rank)
                if d_rank is not None:
                    s += 1.0 / (rrf_k + d_rank)

            final_scores.append(
                ScoredCandidate(
                    element=entry.element.model_copy(deep=True),
                    score=round(float(s), 6),
                    exact_id_rank=e_rank,
                    bm25_rank=b_rank,
                    dense_rank=d_rank,
                    dense_score=round(dense_raw[i], 6) if i in dense_raw else None,
                )
            )

        final_scores.sort(key=lambda c: c.score, reverse=True)
        return final_scores[:top_k]
