"""MAD-HR RAG uctan uca pipeline.

Akis:  Router  ->  Ortak Retrieval (fusion + rerank + adaptif butce)
       ->  (Savunucu || Karsit  - paralel)  ->  Hakem  ->  Nihai Yanit

v2'de retrieval ajanlarin icinden cikarilip buraya tasindi. Nedeni olcumseldi:
her ajan kendi koleksiyonundan sabit 5 parca cektiginde, cevabin tek
koleksiyonda oldugu sorularda diger 5 parca baglama gurultu olarak giriyordu
(context_precision 0.27; baseline'lar 0.45-0.55). Butceyi ortak dagitmak icin
arama kararinin iki koleksiyonu birlikte gormesi gerekir. Veri izolasyonu
korunur: her ajana YALNIZCA kendi koleksiyonunun parcalari verilir.
"""
from __future__ import annotations

import asyncio
import logging
import time

from config.settings import settings
from src.agents.advocate import AdvocateAgent
from src.agents.judge import Judge
from src.agents.opponent import OpponentAgent
from src.orchestrator.router import Router
from src.retrieval.retriever import Retriever
from src.schemas import PipelineResult
from src.verification.conflict_resolver import analiz_et

logger = logging.getLogger(__name__)


class MADHRPipeline:
    def __init__(self, retriever: Retriever | None = None) -> None:
        self.retriever = retriever or Retriever()
        self.router = Router()
        self.advocate = AdvocateAgent(self.retriever)
        self.opponent = OpponentAgent(self.retriever)
        self.judge = Judge()

    async def run(self, soru: str) -> PipelineResult:
        t0 = time.perf_counter()

        # 1) Router: soruyu iki kanala yonlendir.
        #    Onemli: router cikti sorgulari ham soruyu DEGISTIRMEZ, ona eklenir.
        #    Ablation, yeniden yazilan sorgunun tek basina kullanildiginda
        #    retrieval'i bozdugunu gosterdi (nDCG 0.3024 vs router'siz 0.3836).
        router_out = await self.router.route(soru)

        # 2) Kosullu butce: koleksiyon kotasi yalnizca celiski olasiligi esigin
        #    USTUNDE ise uygulanir. Olculen sebep: kota celiskili sorularda
        #    precision kaybi yaratmiyor (p=0.46) ama celiskisiz sorularda
        #    -0.087 kayba yol aciyor (p=8e-61). Kapi calismazsa taban
        #    konfigurasyon (kota yok) devreye girer ve o zaten naive@10'u tum
        #    metriklerde geciyor.
        min_koleksiyon = None  # None -> settings.min_per_collection (taban: 0)
        if settings.use_conditional_budget and router_out.celiski_olasiligi is not None:
            if router_out.celiski_olasiligi >= settings.conflict_gate_threshold:
                min_koleksiyon = settings.conflict_min_per_collection
                logger.info(
                    "Kosullu butce: celiski olasiligi %.2f >= %.2f -> koleksiyon "
                    "kotasi %d",
                    router_out.celiski_olasiligi,
                    settings.conflict_gate_threshold,
                    min_koleksiyon,
                )

        # 3) Ortak retrieval: cok-sorgulu RRF + cross-encoder rerank + adaptif butce
        genel_chunks, ozel_chunks = self.retriever.search_dual(
            soru,
            genel_queries=[router_out.genel_sorgu],
            ozel_queries=[router_out.ozel_sorgu],
            min_per_collection=min_koleksiyon,
        )
        logger.info(
            "Retrieval: genel=%d ozel=%d parca", len(genel_chunks), len(ozel_chunks)
        )

        # 3) Savunucu ve Karsit ajanlari PARALEL calistir
        t_debate = time.perf_counter()
        savunucu, karsit = await asyncio.gather(
            self.advocate.run(soru, chunks=genel_chunks),
            self.opponent.run(soru, chunks=ozel_chunks),
        )
        debate_sure = time.perf_counter() - t_debate
        logger.info(
            "Paralel munazara: %.1fs (savunucu %.1fs | karsit %.1fs)",
            debate_sure,
            savunucu.latency_s,
            karsit.latency_s,
        )

        # 4) YAPILI ON TESPIT (deterministik, LLM cagrisi YOK)
        #    Olculmus gerekce: ilk tam kosumda LLM tek basina 801 celiskili
        #    soruda 10 tespit uretti (recall 0.012). Deontik kanal precision
        #    0.647 / specificity 0.995 ile kanita dayali bagimsiz bir sinyal
        #    sunuyor; Hakem'e hem prompt girdisi hem karar ortagi olarak verilir.
        yapili = analiz_et(
            [rc.chunk.text for rc in genel_chunks],
            [rc.chunk.text for rc in ozel_chunks],
            [rc.chunk.metadata.kaynak_dosya for rc in genel_chunks],
            [rc.chunk.metadata.kaynak_dosya for rc in ozel_chunks],
            soru=soru,
        )

        # 5) Hakem: kanit temelli celiski tespiti + hiyerarsik cozumleme
        verdict = await self.judge.deliberate(
            soru,
            savunucu,
            karsit,
            genel_chunks,
            ozel_chunks,
            yapili_rapor=yapili.hakeme_metin(),
            yapili_celiski=yapili.celiski_var,
            kapi_olasiligi=router_out.celiski_olasiligi,
        )

        return PipelineResult(
            soru=soru,
            router=router_out,
            savunucu=savunucu,
            karsit=karsit,
            verdict=verdict,
            toplam_latency_s=round(time.perf_counter() - t0, 2),
            # Kapi bu soruda kotayi uyguladi mi (None = kapi devre disi veya
            # router olasilik uretemedi)
            kota_uygulandi=(
                None if min_koleksiyon is None else min_koleksiyon > 0
            ),
        )
