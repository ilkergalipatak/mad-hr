"""In-process embedding model (sentence-transformers, default multilingual-e5-large).

The e5 model family expects asymmetric prefixes:
  - passage:  "passage: ..."
  - query:    "query: ..."
These prefixes are model-specific, not language-specific, so they live here.
"""
from __future__ import annotations

import logging

from config.settings import settings

logger = logging.getLogger(__name__)

PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "


class Embedder:
    _instance: "Embedder | None" = None

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        device = settings.embed_device
        try:
            self.model = SentenceTransformer(settings.embed_model, device=device)
        except Exception as exc:  # noqa: BLE001 - fall back to CPU without a GPU
            logger.warning(
                "Could not open embedding device '%s' (%s), falling back to CPU", device, exc
            )
            self.model = SentenceTransformer(settings.embed_model, device="cpu")
        logger.info("Embedding model loaded: %s", settings.embed_model)

    @classmethod
    def get(cls) -> "Embedder":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        prefixed = [f"{PASSAGE_PREFIX}{t}" for t in texts]
        vecs = self.model.encode(
            prefixed, normalize_embeddings=True, show_progress_bar=len(texts) > 64
        )
        return [v.tolist() for v in vecs]

    def embed_query(self, text: str) -> list[float]:
        vec = self.model.encode(f"{QUERY_PREFIX}{text}", normalize_embeddings=True)
        return vec.tolist()
