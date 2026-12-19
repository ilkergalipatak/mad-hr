"""multilingual-e5-large gomme motoru (sentence-transformers, surec-ici).

e5 ailesi asimetrik on-ek bekler:
  - belge:  "passage: ..."
  - sorgu:  "query: ..."
"""
from __future__ import annotations

import logging

from config.settings import settings

logger = logging.getLogger(__name__)


class Embedder:
    _instance: "Embedder | None" = None

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        device = settings.embed_device
        try:
            self.model = SentenceTransformer(settings.embed_model, device=device)
        except Exception as exc:  # noqa: BLE001 - GPU yoksa CPU'ya dus
            logger.warning("Embedding cihazi '%s' acilamadi (%s), CPU'ya dusuluyor", device, exc)
            self.model = SentenceTransformer(settings.embed_model, device="cpu")
        logger.info("Embedding modeli yuklendi: %s", settings.embed_model)

    @classmethod
    def get(cls) -> "Embedder":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        prefixed = [f"passage: {t}" for t in texts]
        vecs = self.model.encode(
            prefixed, normalize_embeddings=True, show_progress_bar=len(texts) > 64
        )
        return [v.tolist() for v in vecs]

    def embed_query(self, text: str) -> list[float]:
        vec = self.model.encode(f"query: {text}", normalize_embeddings=True)
        return vec.tolist()
