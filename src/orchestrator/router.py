"""Router & Query Orchestrator — kullanici sorgusunu iki kanala yonlendirir."""
from __future__ import annotations

import logging

from src.llm.vllm_client import VLLMClient
from src.prompts import load_prompt
from src.schemas import RouterOutput

logger = logging.getLogger(__name__)


class Router:
    def __init__(self, llm: VLLMClient | None = None) -> None:
        self.llm = llm or VLLMClient()
        self.system_prompt = load_prompt("router_system")

    async def route(self, soru: str) -> RouterOutput:
        try:
            result = await self.llm.chat_json(
                self.system_prompt,
                f"KULLANICI SORUSU:\n{soru}",
                schema=RouterOutput,
            )
            return result  # type: ignore[return-value]
        except Exception as exc:  # noqa: BLE001 - router bozulursa ham soruya dus
            logger.warning("Router basarisiz (%s), ham soru iki kanala da gonderiliyor", exc)
            return RouterOutput(genel_sorgu=soru, ozel_sorgu=soru)
