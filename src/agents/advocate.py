"""Advocate agent: sees only the general collection."""
from __future__ import annotations

from src.agents.base import BaseAgent
from src.llm.vllm_client import VLLMClient
from src.retrieval.retriever import Retriever
from src.schemas import RetrievedChunk


class AdvocateAgent(BaseAgent):
    agent_name = "advocate"
    system_prompt_name = "advocate_system"

    def __init__(self, retriever: Retriever, llm: VLLMClient | None = None) -> None:
        super().__init__(llm=llm)
        self._retriever = retriever

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        return self._retriever.search_general(query)
