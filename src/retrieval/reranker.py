"""Cross-encoder reranking layer.

Why: a bi-encoder (e5) embeds the query and the passage separately and cannot
see their interaction. In a multi-collection setup this lets superficially
similar chunks from the wrong collection into the context. A cross-encoder
scores the pair jointly, so pruning the candidate pool at this stage improves
context quality over the bi-encoder score.

If the model cannot be downloaded or loaded, `Reranker.get()` returns `None`;
the caller falls back to the RRF/bi-encoder score and the event is logged
(no silent degradation).
"""
from __future__ import annotations

import logging

from config.settings import settings

logger = logging.getLogger(__name__)


class Reranker:
    """Singleton cross-encoder wrapper."""

    _instance: "Reranker | None" = None
    _load_failed: bool = False

    def __init__(self) -> None:
        from sentence_transformers import CrossEncoder

        device = settings.reranker_device
        try:
            self.model = CrossEncoder(
                settings.reranker_model,
                max_length=settings.reranker_max_length,
                device=device,
            )
        except Exception as exc:  # noqa: BLE001 - fall back to CPU without a GPU
            logger.warning(
                "Could not open reranker device '%s' (%s), falling back to CPU", device, exc
            )
            self.model = CrossEncoder(
                settings.reranker_model,
                max_length=settings.reranker_max_length,
                device="cpu",
            )
        logger.info("Reranker loaded: %s", settings.reranker_model)

    @classmethod
    def get(cls) -> "Reranker | None":
        """Return the instance if it can be loaded, otherwise None."""
        if not settings.use_reranker:
            return None
        if cls._load_failed:
            return None
        if cls._instance is None:
            try:
                cls._instance = cls()
            except Exception as exc:  # noqa: BLE001
                cls._load_failed = True
                logger.warning(
                    "Reranker could not be loaded (%s). Falling back to RRF scores; "
                    "results will have no rerank contribution.",
                    exc,
                )
                return None
        return cls._instance

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        pairs = [(query, p) for p in passages]
        raw = self.model.predict(pairs, show_progress_bar=False)
        return [float(x) for x in raw]
