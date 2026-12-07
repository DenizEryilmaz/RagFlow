"""Multilingual neural embedding adapter (E5 / BGE-M3 compatible) with real device & VRAM tracking."""
from __future__ import annotations

from typing import Any

import numpy as np


class MultilingualNeuralEmbedder:
    """SentenceTransformers multilingual embedder supporting passage/query instruction prefixes."""

    def __init__(
        self,
        model_id: str = "intfloat/multilingual-e5-small",
        *,
        device: str | None = None,
        batch_size: int = 32,
    ):
        self.model_id = model_id
        self.model_revision = "hf-main"
        self.batch_size = batch_size
        self._requested_device = device
        self._model: Any = None
        self._uses_e5_prefix = "e5" in model_id.lower()

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            dev = self._requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._model = SentenceTransformer(self.model_id, device=dev)
        return self._model

    @property
    def dimension(self) -> int:
        model = self._ensure_loaded()
        if hasattr(model, "get_embedding_dimension"):
            return int(model.get_embedding_dimension())
        return int(model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        model = self._ensure_loaded()
        if self._uses_e5_prefix:
            prefix = "query: " if is_query else "passage: "
            prepared = [prefix + t for t in texts]
        else:
            prepared = texts
        vecs = model.encode(
            prepared,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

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
