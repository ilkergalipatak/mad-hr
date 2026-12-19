"""Retriever koleksiyon izolasyonu testi (indekslenmis ChromaDB gerektirir)."""
import chromadb
import pytest

from config.settings import settings


def _indekslenmis() -> bool:
    try:
        client = chromadb.PersistentClient(path=str(settings.chroma_path))
        adlar = {c.name for c in client.list_collections()}
        return {settings.collection_genel, settings.collection_ozel} <= adlar
    except Exception:
        return False


@pytest.mark.skipif(not _indekslenmis(), reason="ChromaDB henüz indekslenmemiş")
def test_koleksiyon_izolasyonu():
    from src.retrieval.retriever import Retriever

    retriever = Retriever()
    genel = retriever.search_genel("iş sağlığı güvenliği eğitimi", top_k=3)
    ozel = retriever.search_ozel("iş sağlığı güvenliği eğitimi", top_k=3)

    assert genel and ozel
    assert all(rc.chunk.metadata.norm_sinifi.value == "genel" for rc in genel)
    assert all(rc.chunk.metadata.norm_sinifi.value == "ozel" for rc in ozel)
