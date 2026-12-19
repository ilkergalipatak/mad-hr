"""MAD-HR end-to-end pipeline.

Router -> joint retrieval (fusion + rerank + adaptive budget)
       -> advocate || opponent (parallel)
       -> deterministic pre-detection
       -> judge (detection, resolution or synthesis, claim gate, grounding)

Retrieval is done once for both collections so that the context budget can
be allocated jointly. Data isolation is kept: each agent receives ONLY the
chunks of its own collection.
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
from src.verification.conflict_resolver import analyze

logger = logging.getLogger(__name__)


class MADHRPipeline:
    def __init__(self, retriever: Retriever | None = None) -> None:
        self.retriever = retriever or Retriever()
        self.router = Router()
        self.advocate = AdvocateAgent(self.retriever)
        self.opponent = OpponentAgent(self.retriever)
        self.judge = Judge()

    async def run(self, question: str) -> PipelineResult:
        t0 = time.perf_counter()

        # 1) Router: one query per collection + conflict probability.
        #    The router queries are added to the raw question, never replace it.
        router_out = await self.router.route(question)

        # 2) Conditional budget: the per-collection quota is applied only when
        #    the conflict probability is at or above the gate threshold. A quota
        #    costs precision on non-conflicting questions, where the answer
        #    usually lives in a single collection.
        min_per_collection = None  # None -> settings.min_per_collection
        if settings.use_conditional_budget and router_out.conflict_probability is not None:
            if router_out.conflict_probability >= settings.conflict_gate_threshold:
                min_per_collection = settings.conflict_min_per_collection
                logger.info(
                    "Conditional budget: conflict probability %.2f >= %.2f -> quota %d per collection",
                    router_out.conflict_probability,
                    settings.conflict_gate_threshold,
                    min_per_collection,
                )

        # 3) Joint retrieval: multi-query RRF + cross-encoder rerank + adaptive budget.
        general_chunks, special_chunks = self.retriever.search_dual(
            question,
            general_queries=[router_out.general_query],
            special_queries=[router_out.special_query],
            min_per_collection=min_per_collection,
        )
        logger.info("Retrieval: general=%d special=%d chunks", len(general_chunks), len(special_chunks))

        # 4) Advocate and opponent run in parallel, each on its own collection.
        t_debate = time.perf_counter()
        advocate, opponent = await asyncio.gather(
            self.advocate.run(question, chunks=general_chunks),
            self.opponent.run(question, chunks=special_chunks),
        )
        logger.info(
            "Parallel debate: %.1fs (advocate %.1fs | opponent %.1fs)",
            time.perf_counter() - t_debate,
            advocate.latency_s,
            opponent.latency_s,
        )

        # 5) Deterministic pre-detection (no LLM call): numeric and deontic
        #    channels on the retrieved evidence. Given to the judge both as
        #    prompt input and as a decision partner.
        structured = analyze(
            [rc.chunk.text for rc in general_chunks],
            [rc.chunk.text for rc in special_chunks],
            [rc.chunk.metadata.source_file for rc in general_chunks],
            [rc.chunk.metadata.source_file for rc in special_chunks],
            question=question,
        )

        # 6) Judge: evidence-based detection + hierarchical resolution.
        verdict = await self.judge.deliberate(
            question,
            advocate,
            opponent,
            general_chunks,
            special_chunks,
            structured_report=structured.to_judge_text(),
            structured_conflict=structured.has_conflict,
            gate_probability=router_out.conflict_probability,
        )

        return PipelineResult(
            question=question,
            router=router_out,
            advocate=advocate,
            opponent=opponent,
            verdict=verdict,
            total_latency_s=round(time.perf_counter() - t0, 2),
            quota_applied=(None if min_per_collection is None else min_per_collection > 0),
        )
