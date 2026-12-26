"""Singleton embedding service using Sentence Transformers (all-MiniLM-L6-v2)."""

from __future__ import annotations

import logging
from typing import List, Sequence
import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Loads the SentenceTransformer model once and produces L2-normalized vectors.

    Using L2-normalized vectors means cosine similarity equals the dot product,
    keeping indexing and query embeddings mathematically consistent.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._dimension: int | None = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
            dim_fn = getattr(self._model, "get_embedding_dimension", self._model.get_sentence_embedding_dimension)
            self._dimension = int(dim_fn())
            logger.info(
                "Loaded embedding model %s (dimension=%d)",
                self.model_name,
                self._dimension,
            )
        return self._model

    @property
    def dimension(self) -> int:
        self._load()
        return self._dimension or 384

    def embed_documents(self, texts: Sequence[str], batch_size: int = 64) -> List[List[float]]:
        if not texts:
            return []
        model = self._load()
        vectors = model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vectors.astype(np.float32).tolist()

    def embed_query(self, query: str) -> List[float]:
        model = self._load()
        vector = model.encode(
            query.strip(),
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vector.astype(np.float32).tolist()


_SINGLETON: dict[str, EmbeddingService] = {}


def get_embedding_service(model_name: str = "all-MiniLM-L6-v2") -> EmbeddingService:
    if model_name not in _SINGLETON:
        _SINGLETON[model_name] = EmbeddingService(model_name=model_name)
    return _SINGLETON[model_name]
