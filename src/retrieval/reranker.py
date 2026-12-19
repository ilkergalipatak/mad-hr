"""Cross-encoder yeniden siralama (rerank) katmani.

Neden gerekli: bi-encoder (e5) araması sorgu ve belgeyi ayri ayri gomer;
sorgu-belge etkilesimini goremez. Cok-koleksiyonlu bir mimaride bu, yanlis
koleksiyondan gelen yuzeysel benzer parcalarin baglama girmesine yol acar
(olculen sonuc: context_precision 0.27). Cross-encoder cifti birlikte
degerlendirdigi icin aday havuzunu bu asamada budamak, baglam kalitesini
bi-encoder skorundan belirgin sekilde iyilestirir.

Model indirilemez veya GPU acilamazsa `None` doner; cagiran taraf RRF
skoruna geri duser ve durum loglanir (sessiz degradasyon yok).
"""
from __future__ import annotations

import logging

from config.settings import settings

logger = logging.getLogger(__name__)


class Reranker:
    """Tekil (singleton) cross-encoder sarmalayici."""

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
        except Exception as exc:  # noqa: BLE001 - GPU yoksa CPU'ya dus
            logger.warning(
                "Reranker cihazi '%s' acilamadi (%s), CPU'ya dusuluyor", device, exc
            )
            self.model = CrossEncoder(
                settings.reranker_model,
                max_length=settings.reranker_max_length,
                device="cpu",
            )
        logger.info("Reranker yuklendi: %s", settings.reranker_model)

    @classmethod
    def get(cls) -> "Reranker | None":
        """Yuklenebiliyorsa ornegi, yuklenemiyorsa None doner."""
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
                    "Reranker yuklenemedi (%s). RRF skoruna geri dusuluyor; "
                    "sonuclarda rerank katkisi olmayacak.",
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
