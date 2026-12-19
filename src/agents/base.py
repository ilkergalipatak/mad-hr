"""Ajanlar icin ortak temel: retrieve -> prompt kur -> generate -> AgentResponse."""
from __future__ import annotations

import time

from src.llm.vllm_client import VLLMClient
from src.prompts import load_prompt
from src.schemas import AgentResponse, Citation, RetrievedChunk


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Getirilen chunk'lari LLM'e sunulacak numarali baglam metnine cevirir."""
    if not chunks:
        return "(İlgili madde bulunamadı.)"
    bloklar = []
    for i, rc in enumerate(chunks, 1):
        m = rc.chunk.metadata
        ref = m.kaynak_dosya + (f", {m.madde_no}" if m.madde_no else "")
        bloklar.append(f"[{i}] ({ref})\n{rc.chunk.text}")
    return "\n\n".join(bloklar)


class BaseAgent:
    """Savunucu/Karsit ajanlarin ortak davranisi.

    Alt siniflar `retrieve()` metodunu kendi koleksiyonlarina baglar.
    """

    ajan_adi: str = "ajan"
    system_prompt_name: str = ""

    def __init__(self, llm: VLLMClient | None = None) -> None:
        self.llm = llm or VLLMClient()
        self.system_prompt = load_prompt(self.system_prompt_name)
        self.user_template = load_prompt("agent_user")

    def retrieve(self, sorgu: str) -> list[RetrievedChunk]:
        raise NotImplementedError

    async def run(
        self,
        soru: str,
        arama_sorgusu: str | None = None,
        *,
        chunks: list[RetrievedChunk] | None = None,
    ) -> AgentResponse:
        """Ajani calistirir.

        Args:
            arama_sorgusu: Ajanin kendi koleksiyonunda arayacagi sorgu. Yalnizca
                `chunks` verilmediginde kullanilir (v1 davranisi, ablation
                varyantlari bu yolu kullanmaya devam eder).
            chunks: Pipeline tarafindan onceden getirilmis baglam. Iki
                koleksiyonun butcesi ortak dagitildiginda (adaptif butce) arama
                ajanin degil pipeline'in isidir; bu parametre o yolu acar.
        """
        if chunks is None:
            if arama_sorgusu is None:
                raise ValueError("arama_sorgusu veya chunks verilmelidir")
            chunks = self.retrieve(arama_sorgusu)
        retrieved = chunks
        baglam = format_context(retrieved)
        user = self.user_template.replace("{soru}", soru).replace("{baglam}", baglam)

        t0 = time.perf_counter()
        data = await self.llm.chat_json(self.system_prompt, user)
        latency = time.perf_counter() - t0

        citations = [
            c for c in (Citation.parse(x) for x in data.get("citations", [])) if c
        ]
        return AgentResponse(
            ajan=self.ajan_adi,
            taslak_yanit=str(data.get("taslak_yanit", "")).strip(),
            citations=citations,
            celisen_bilgi=[str(x).strip() for x in data.get("celisen_bilgi", []) if str(x).strip()],
            retrieved=retrieved,
            latency_s=round(latency, 2),
        )
