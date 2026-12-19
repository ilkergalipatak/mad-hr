"""Shared base for the advocate and opponent agents: retrieve, build prompt, generate."""
from __future__ import annotations

import time

from src.llm.vllm_client import VLLMClient
from src.profile import get_profile
from src.schemas import AgentResponse, Citation, RetrievedChunk


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Turn retrieved chunks into the numbered context block shown to the LLM."""
    profile = get_profile()
    if not chunks:
        return profile.text("no_context")
    blocks = []
    for i, rc in enumerate(chunks, 1):
        m = rc.chunk.metadata
        ref = m.source_file + (f", {m.article_no}" if m.article_no else "")
        blocks.append(profile.text("context_item", index=i, ref=ref, text=rc.chunk.text))
    return "\n\n".join(blocks)


class BaseAgent:
    """Common behaviour of the advocate and opponent agents.

    Subclasses bind `retrieve()` to their own collection.
    """

    agent_name: str = "agent"
    system_prompt_name: str = ""

    def __init__(self, llm: VLLMClient | None = None) -> None:
        profile = get_profile()
        self.llm = llm or VLLMClient()
        self.system_prompt = profile.prompt(self.system_prompt_name)
        self.user_template = profile.prompt("agent_user")

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        raise NotImplementedError

    async def run(
        self,
        question: str,
        search_query: str | None = None,
        *,
        chunks: list[RetrievedChunk] | None = None,
    ) -> AgentResponse:
        """Run the agent.

        Args:
            search_query: query for the agent's own collection; used only when
                `chunks` is not given.
            chunks: context already retrieved by the pipeline. In the full
                system the context budget of both collections is allocated
                jointly, so retrieval is done by the pipeline, not the agent.
        """
        if chunks is None:
            if search_query is None:
                raise ValueError("Either search_query or chunks must be given")
            chunks = self.retrieve(search_query)
        context = format_context(chunks)
        user = self.user_template.replace("{question}", question).replace("{context}", context)

        t0 = time.perf_counter()
        data = await self.llm.chat_json(self.system_prompt, user)
        latency = time.perf_counter() - t0

        citations = [c for c in (Citation.parse(x) for x in data.get("citations", [])) if c]
        return AgentResponse(
            agent=self.agent_name,
            draft_answer=str(data.get("draft_answer", "")).strip(),
            citations=citations,
            claims=[str(x).strip() for x in data.get("claims", []) if str(x).strip()],
            retrieved=chunks,
            latency_s=round(latency, 2),
        )
