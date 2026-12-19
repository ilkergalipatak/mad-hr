"""Router: turns the user question into one query per collection plus a conflict probability."""
from __future__ import annotations

import logging

from src.llm.vllm_client import VLLMClient
from src.profile import get_profile
from src.schemas import RouterOutput

logger = logging.getLogger(__name__)


class Router:
    def __init__(self, llm: VLLMClient | None = None) -> None:
        self.llm = llm or VLLMClient()
        self.system_prompt = get_profile().prompt("router_system")

    async def route(self, question: str) -> RouterOutput:
        try:
            result = await self.llm.chat_json(
                self.system_prompt,
                get_profile().text("user_question", question=question),
                schema=RouterOutput,
            )
            return result  # type: ignore[return-value]
        except Exception as exc:  # noqa: BLE001 - fall back to the raw question
            logger.warning("Router failed (%s); sending the raw question to both collections", exc)
            return RouterOutput(general_query=question, special_query=question)
