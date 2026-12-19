"""Retriever tests.

The ranking-logic tests need no index and no model. The collection-isolation
test loads the embedding model and needs an indexed ChromaDB with both
collections; it runs only when both exist and RUN_INDEX_TESTS=1 is set.
"""
import os

import chromadb  # noqa: F401 - import before pandas/scipy on Windows
import pytest

from config.settings import settings
from src.profile import get_profile
from src.retrieval.retriever import Retriever, norm_relation_pattern
from src.schemas import Chunk, ChunkMetadata, NormClass, RetrievedChunk


def _indexed() -> bool:
    try:
        client = chromadb.PersistentClient(path=str(settings.chroma_path))
        names = {getattr(c, "name", c) for c in client.list_collections()}
        return {settings.collection_general, settings.collection_special} <= names
    except Exception:
        return False


def _scored(texts: list[str], scores: list[float]) -> list[tuple[RetrievedChunk, float]]:
    out = []
    for i, (text, score) in enumerate(zip(texts, scores)):
        meta = ChunkMetadata(source_file="s.txt", norm_class=NormClass.SPECIAL, hierarchy_level=4)
        rc = RetrievedChunk(chunk=Chunk(id=f"s#{i}", text=text, metadata=meta), score=score)
        out.append((rc, score))
    return out


def test_allocate_budget_by_score_with_minimum():
    assert Retriever._allocate_budget([0.9, 0.8, 0.7], [0.95, 0.1], 3, 0) == (2, 1)
    assert Retriever._allocate_budget([0.9, 0.8, 0.7], [0.1, 0.05], 4, 2) == (2, 2)
    assert Retriever._allocate_budget([0.9], [], 5, 0) == (1, 0)


def test_relation_pattern_matches_profile_example():
    example = get_profile().lexicon("retrieval")["norm_relation_example"]
    assert norm_relation_pattern().search(example)


def test_reserve_relation_slots_promotes_relation_chunk():
    example = get_profile().lexicon("retrieval")["norm_relation_example"]
    scored = _scored(["a", "b", "c", example], [0.9, 0.8, 0.7, 0.1])
    out = Retriever._reserve_relation_slots(scored, n_selected=2, n_slots=1)
    assert [rc.chunk.id for rc, _ in out] == ["s#0", "s#3", "s#1", "s#2"]
    # Nothing to promote: order unchanged.
    plain = _scored(["a", "b", "c"], [0.9, 0.8, 0.7])
    assert Retriever._reserve_relation_slots(plain, 2, 1) == plain


@pytest.mark.skipif(
    os.environ.get("RUN_INDEX_TESTS") != "1", reason="set RUN_INDEX_TESTS=1 to load the embedder"
)
@pytest.mark.skipif(not _indexed(), reason="ChromaDB collections are not indexed yet")
def test_collection_isolation():
    query = get_profile().lexicon("retrieval")["sample_query"]
    retriever = Retriever()
    general = retriever.search_general(query, top_k=3)
    special = retriever.search_special(query, top_k=3)

    assert general and special
    assert all(rc.chunk.metadata.norm_class is NormClass.GENERAL for rc in general)
    assert all(rc.chunk.metadata.norm_class is NormClass.SPECIAL for rc in special)
