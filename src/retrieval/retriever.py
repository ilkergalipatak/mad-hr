"""Collection-specific vector search, multi-query fusion and adaptive budget.

Data isolation is preserved: the advocate sees only chunks of the general
collection, the opponent only chunks of the special collection. An agent never
reads the other agent's text.

Design choices:

  1. Multi-query search + RRF: the router's rewritten query is added to the
     raw question, it does not replace it. A rewritten query used on its own
     can lose information present in the original question.
  2. Cross-encoder rerank: candidates are retrieved generously and pruned at
     this stage, which improves context precision over bi-encoder scores.
  3. Adaptive budget: a fixed per-collection split fills the context with
     noise when the answer lies in a single collection. The total budget is
     allocated by rerank score, while `min_per_collection` chunks per
     collection can be guaranteed so that conflict questions keep evidence
     from both sides.
  4. Relation-aware slot reservation: under a conflict quota, slots of the
     special budget are reserved for the best candidates that contain a
     norm-relation statement (e.g. "does not replace"), which rerankers tend
     to push down. The pattern comes from the profile lexicon "retrieval".
"""
from __future__ import annotations

import logging
import re
from functools import lru_cache

import chromadb

from config.settings import settings
from src.llm.embedder import Embedder
from src.profile import get_profile
from src.retrieval.reranker import Reranker
from src.schemas import Chunk, ChunkMetadata, RetrievedChunk

logger = logging.getLogger(__name__)

ScoredChunk = tuple[RetrievedChunk, float]


@lru_cache(maxsize=None)
def _compile_relation_pattern(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


def norm_relation_pattern() -> re.Pattern:
    """Regex for norm-relation statements: a special instrument stating that it
    does not replace a general obligation. Searched on the raw chunk text."""
    return _compile_relation_pattern(
        get_profile().lexicon("retrieval")["norm_relation_pattern"]
    )


def _dedup_queries(queries: list[str]) -> list[str]:
    """Drop empty and duplicate queries (case-insensitive), keeping order."""
    out: list[str] = []
    seen: set[str] = set()
    for q in queries:
        q = (q or "").strip()
        if not q:
            continue
        key = q.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(q)
    return out


class Retriever:
    def __init__(self) -> None:
        self._client = chromadb.PersistentClient(path=str(settings.chroma_path))
        self._embedder = Embedder.get()

    # ------------------------------------------------------------------
    # Basic search
    # ------------------------------------------------------------------

    def search(
        self, query: str, collection: str, top_k: int | None = None
    ) -> list[RetrievedChunk]:
        top_k = top_k or settings.top_k
        coll = self._client.get_collection(collection)
        qvec = self._embedder.embed_query(query)
        res = coll.query(query_embeddings=[qvec], n_results=top_k)

        out: list[RetrievedChunk] = []
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        for id_, doc, meta, dist in zip(ids, docs, metas, dists):
            chunk = Chunk(id=id_, text=doc, metadata=ChunkMetadata.from_chroma(meta))
            # cosine distance -> similarity score
            out.append(RetrievedChunk(chunk=chunk, score=round(1.0 - float(dist), 4)))
        return out

    def search_general(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        return self.search(query, settings.collection_general, top_k)

    def search_special(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        return self.search(query, settings.collection_special, top_k)

    def search_all(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Merged top-k over both collections (naive RAG baseline only)."""
        top_k = top_k or settings.top_k
        merged = self.search_general(query, top_k) + self.search_special(query, top_k)
        merged.sort(key=lambda rc: rc.score, reverse=True)
        return merged[:top_k]

    # ------------------------------------------------------------------
    # Multi-query fusion
    # ------------------------------------------------------------------

    def search_multi(
        self,
        queries: list[str],
        collection: str,
        candidate_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Search several queries in one collection and fuse them with RRF.

        Reciprocal Rank Fusion: score = sum(1 / (rrf_k + rank)). It merges
        rankings without normalising the score scales of different queries,
        so a single poor rewritten query cannot spoil the whole result.
        """
        candidate_k = candidate_k or settings.candidate_k
        queries = _dedup_queries(queries)
        if not queries:
            return []
        if len(queries) == 1:
            return self.search(queries[0], collection, candidate_k)

        pool: dict[str, RetrievedChunk] = {}
        rrf: dict[str, float] = {}
        for q in queries:
            results = self.search(q, collection, candidate_k)
            for rank, rc in enumerate(results, start=1):
                cid = rc.chunk.id
                if cid not in pool or rc.score > pool[cid].score:
                    pool[cid] = rc
                rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (settings.rrf_k + rank)

        ranked = sorted(pool.values(), key=lambda rc: rrf[rc.chunk.id], reverse=True)
        return ranked[:candidate_k]

    def _rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[ScoredChunk]:
        """Score candidates with the cross-encoder.

        Without a reranker the bi-encoder score is used, so the ranking falls
        back to plain vector search instead of degrading silently.
        """
        if not candidates:
            return []
        reranker = Reranker.get()
        if reranker is None:
            return [(rc, rc.score) for rc in candidates]
        scores = reranker.score(query, [rc.chunk.text for rc in candidates])
        return list(zip(candidates, scores))

    def search_dual(
        self,
        question: str,
        general_queries: list[str] | None = None,
        special_queries: list[str] | None = None,
        min_per_collection: int | None = None,
        candidate_k: int | None = None,
        final_k_total: int | None = None,
    ) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
        """Build reranked context from both collections under an adaptive budget.

        Args:
            question: The user's raw question. The rerank score is ALWAYS
                computed against the raw question; rewritten queries are only
                used to collect candidates.
            general_queries / special_queries: Extra queries from the router.
                The raw question is added to them automatically.
            min_per_collection: Guaranteed chunks per collection (conflict
                quota); defaults to `settings.min_per_collection`.

        Returns:
            (general_chunks, special_chunks): each agent's context, drawn only
            from its own collection.
        """
        candidate_k = candidate_k or settings.candidate_k
        final_k_total = final_k_total or settings.final_k_total
        min_per_collection = (
            min_per_collection
            if min_per_collection is not None
            else settings.min_per_collection
        )

        if settings.use_multi_query:
            g_qs = _dedup_queries([question, *(general_queries or [])])
            s_qs = _dedup_queries([question, *(special_queries or [])])
        else:
            g_qs = _dedup_queries(general_queries or [question])
            s_qs = _dedup_queries(special_queries or [question])

        general_candidates = self.search_multi(g_qs, settings.collection_general, candidate_k)
        special_candidates = self.search_multi(s_qs, settings.collection_special, candidate_k)

        general_scored = self._rerank(question, general_candidates)
        special_scored = self._rerank(question, special_candidates)

        general_scored.sort(key=lambda t: t[1], reverse=True)
        special_scored.sort(key=lambda t: t[1], reverse=True)

        n_general, n_special = self._allocate_budget(
            [s for _, s in general_scored],
            [s for _, s in special_scored],
            final_k_total,
            min_per_collection,
        )

        # Relation-aware reservation: only when the conflict quota is active
        # (min_per_collection > 0), reserve N slots of the special budget for
        # the best candidates carrying a norm-relation statement.
        if min_per_collection > 0 and settings.relation_aware_slots > 0:
            special_scored = self._reserve_relation_slots(
                special_scored, n_special, settings.relation_aware_slots
            )

        # The rerank score is written back to the chunk so that a single
        # globally ordered list can be built for reporting, and so that the
        # judge's evidence block starts with the strongest chunks.
        general_final = [
            rc.model_copy(update={"score": round(float(s), 4)})
            for rc, s in general_scored[:n_general]
        ]
        special_final = [
            rc.model_copy(update={"score": round(float(s), 4)})
            for rc, s in special_scored[:n_special]
        ]
        logger.debug(
            "search_dual budget: general=%d special=%d (candidates %d/%d)",
            len(general_final),
            len(special_final),
            len(general_candidates),
            len(special_candidates),
        )
        return general_final, special_final

    @staticmethod
    def _reserve_relation_slots(
        scored: list[ScoredChunk],
        n_selected: int,
        n_slots: int,
    ) -> list[ScoredChunk]:
        """Move candidates with a norm-relation statement into the first `n_selected`.

        Only the ORDER changes: no chunk is added to the candidate pool and the
        budget does not grow. If there is no such candidate, the list is
        returned unchanged.
        """
        if n_selected <= 0 or not scored:
            return scored

        pattern = norm_relation_pattern()
        selected = scored[:n_selected]
        rest = scored[n_selected:]
        if any(pattern.search(rc.chunk.text or "") for rc, _ in selected):
            return scored  # a relation statement is already selected

        matches = [
            (i, t) for i, t in enumerate(rest)
            if pattern.search(t[0].chunk.text or "")
        ]
        if not matches:
            return scored

        new_selected = list(selected)
        displaced: list[ScoredChunk] = []
        promoted = [t for _, t in matches[:n_slots]]
        for candidate in promoted:
            if not new_selected:
                break
            # Give the weakest slot to the relation candidate; the displaced
            # chunk stays in the pool (total candidate count is preserved).
            displaced.append(new_selected[-1])
            new_selected[-1] = candidate

        used = {id(t) for t in promoted}
        new_rest = [t for t in rest if id(t) not in used]
        return new_selected + displaced + new_rest

    @staticmethod
    def _allocate_budget(
        general_scores: list[float],
        special_scores: list[float],
        total: int,
        minimum: int,
    ) -> tuple[int, int]:
        """Split the total context budget between the two collections by score.

        Each side first gets `minimum` slots (capped by its candidate count);
        the remaining budget goes to whichever side holds the next-highest
        score. This keeps dual evidence for conflict questions while avoiding
        unnecessary chunks for questions without a conflict.
        """
        n_g = min(minimum, len(general_scores))
        n_s = min(minimum, len(special_scores))
        remaining = max(0, total - n_g - n_s)

        while remaining > 0:
            g_left = n_g < len(general_scores)
            s_left = n_s < len(special_scores)
            if not g_left and not s_left:
                break
            if g_left and not s_left:
                n_g += 1
            elif s_left and not g_left:
                n_s += 1
            elif general_scores[n_g] >= special_scores[n_s]:
                n_g += 1
            else:
                n_s += 1
            remaining -= 1
        return n_g, n_s
