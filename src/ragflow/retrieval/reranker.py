"""Multilingual Cross-Encoder Reranker enforcing strict eligible-candidate invariants."""
from __future__ import annotations

from typing import Any, Protocol
from uuid import UUID

from ragflow.retrieval.hybrid import ScoredCandidate


class CandidateReranker(Protocol):
    model_id: str

    def rerank(
        self,
        query: str,
        candidates: list[ScoredCandidate],
        *,
        eligible_run_ids: set[UUID],
        top_k: int,
    ) -> list[ScoredCandidate]: ...


class NoOpReranker:
    model_id = "none"

    def rerank(
        self,
        query: str,
        candidates: list[ScoredCandidate],
        *,
        eligible_run_ids: set[UUID],
        top_k: int,
    ) -> list[ScoredCandidate]:
        for c in candidates:
            if c.element.ingestion_run_id not in eligible_run_ids:
                raise ValueError("Reranker input violated eligible_run_ids invariant.")
        return candidates[:top_k]


class CrossEncoderReranker:
    """Multilingual cross-encoder reranker (TR/EN) that strictly reorders within eligible candidates only."""

    def __init__(
        self,
        model_id: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        *,
        device: str | None = None,
        batch_size: int = 16,
    ):
        self.model_id = model_id
        self.batch_size = batch_size
        self._requested_device = device
        self._model: Any = None

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            import torch
            from sentence_transformers import CrossEncoder

            dev = self._requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._model = CrossEncoder(self.model_id, device=dev)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[ScoredCandidate],
        *,
        eligible_run_ids: set[UUID],
        top_k: int,
    ) -> list[ScoredCandidate]:
        if not candidates:
            return []
        input_ids = {c.element.evidence_id for c in candidates}
        for c in candidates:
            if c.element.ingestion_run_id not in eligible_run_ids:
                raise ValueError("Reranker input violated eligible_run_ids invariant.")

        model = self._ensure_loaded()
        pairs = [(query, c.element.normalized_text) for c in candidates]
        raw_scores = model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)

        rescored: list[ScoredCandidate] = []
        for cand, ce_score in zip(candidates, raw_scores):
            # Combine normalized cross-encoder logit with exact-identifier boost if matched
            exact_bonus = 0.35 if cand.exact_id_rank == 1 else (0.20 if cand.exact_id_rank is not None else 0.0)
            cell_bonus = 0.10 if cand.element.element_type == "table_cell" else 0.0
            final_s = float(ce_score) + exact_bonus + cell_bonus
            rescored.append(
                ScoredCandidate(
                    element=cand.element,
                    score=round(final_s, 6),
                    exact_id_rank=cand.exact_id_rank,
                    bm25_rank=cand.bm25_rank,
                    dense_rank=cand.dense_rank,
                    dense_score=cand.dense_score,
                )
            )

        rescored.sort(key=lambda x: x.score, reverse=True)
        out = rescored[:top_k]

        # Post-condition invariant: output must be a strict subset of input eligible candidates
        if not {c.element.evidence_id for c in out}.issubset(input_ids):
            raise AssertionError("Reranker post-condition violated: non-input candidate appeared.")
        return out

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
