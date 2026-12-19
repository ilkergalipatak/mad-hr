"""Veri katmanlama ve ChromaDB indeksleme.

`data/raw/genel_mevzuat`  -> koleksiyon_genel_mevzuat  (norm_sinifi=genel)
`data/raw/ozel_esaslar`   -> koleksiyon_ozel_esaslar   (norm_sinifi=ozel)

Veri izolasyonu burada kesinlesir: her ajan yalnizca kendi koleksiyonunu gorur.
120+ dokuman icin batch embedding ve ilerleme cubugu destegi.
"""
from __future__ import annotations

import json
import logging

import chromadb
from tqdm import tqdm

from config.settings import settings
from src.ingestion.clause_chunker import chunk_document
from src.ingestion.pdf_loader import iter_documents, load_document
from src.llm.embedder import Embedder
from src.schemas import Chunk, NormSinifi
from src.utils import setup_console

setup_console()
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Batch embedding boyutu — bellek tasarrrufu icin
EMBED_BATCH_SIZE = 64


def infer_hiyerarsi(filename: str, norm_sinifi: NormSinifi) -> int:
    """Dosya adindan norm hiyerarsi seviyesini tahmin eder (kanun=1 ... ozel_esas=4).

    Yanlis etiketleme cozumun temelini bozar; bu yuzden her atama loglanir ve
    indeksleme sonrasi ornekleme ile dogrulanmalidir.
    """
    name = filename.lower()
    if "kanun" in name:
        return 1
    if "yonetmelik" in name or "yönetmelik" in name:
        return 2
    if "teblig" in name or "tebliğ" in name:
        return 3
    # Varsayilan: genel klasoru -> yonetmelik, ozel klasoru -> isyeri ozel esasi
    return 2 if norm_sinifi is NormSinifi.GENEL else 4


def _build_chunks(directory, norm_sinifi: NormSinifi) -> list[Chunk]:
    chunks: list[Chunk] = []
    doc_paths = list(iter_documents(directory))
    if not doc_paths:
        logger.warning("%s altinda dokuman bulunamadi", directory)
        return chunks

    for path in tqdm(doc_paths, desc=f"Doküman okuma ({norm_sinifi.value})", unit="dosya"):
        try:
            text = load_document(path)
            if not text or len(text.strip()) < 50:
                logger.warning("Atlaniyor (cok kisa): %s", path.name)
                continue
            hiyerarsi = infer_hiyerarsi(path.name, norm_sinifi)
            doc_chunks = chunk_document(text, path.name, norm_sinifi, hiyerarsi)
            logger.info(
                "%s -> %d chunk | norm=%s hiyerarsi=%d",
                path.name,
                len(doc_chunks),
                norm_sinifi.value,
                hiyerarsi,
            )
            chunks.extend(doc_chunks)
        except Exception as exc:  # noqa: BLE001
            logger.error("Dokuman isleme hatasi %s: %s", path.name, exc)
            continue
    return chunks


def _embed_in_batches(chunks: list[Chunk]) -> list[list[float]]:
    """Chunk metinlerini batch halinde embed eder — bellek dostu."""
    embedder = Embedder.get()
    texts = [c.text for c in chunks]
    all_embeddings: list[list[float]] = []

    total = len(texts)
    for i in tqdm(range(0, total, EMBED_BATCH_SIZE), desc="Embedding", unit="batch"):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        vecs = embedder.embed_passages(batch)
        all_embeddings.extend(vecs)

    return all_embeddings


def _index_collection(client, coll_name: str, chunks: list[Chunk], reset: bool) -> None:
    if reset:
        try:
            client.delete_collection(coll_name)
        except Exception:  # noqa: BLE001 - koleksiyon yoksa sorun degil
            pass
    collection = client.get_or_create_collection(
        coll_name, metadata={"hnsw:space": "cosine"}
    )
    if not chunks:
        logger.warning("%s: chunk yok, koleksiyon bos olusturuldu", coll_name)
        return

    # Batch embedding
    print(f"\n{'─' * 40}")
    print(f"  {coll_name}: {len(chunks)} chunk embed ediliyor...")
    embeddings = _embed_in_batches(chunks)

    # ChromaDB'ye batch ekleme (ChromaDB 41666 limitine dikkat)
    CHROMA_BATCH = 5000
    for i in tqdm(range(0, len(chunks), CHROMA_BATCH), desc=f"ChromaDB ({coll_name})", unit="batch"):
        end = min(i + CHROMA_BATCH, len(chunks))
        collection.add(
            ids=[c.id for c in chunks[i:end]],
            documents=[c.text for c in chunks[i:end]],
            embeddings=embeddings[i:end],
            metadatas=[c.metadata.to_chroma() for c in chunks[i:end]],
        )

    logger.info("%s: %d chunk indekslendi", coll_name, len(chunks))


def build_index(reset: bool = True) -> dict:
    """Iki koleksiyonu olusturur/yeniden indeksler. Ozet istatistik dondurur."""
    settings.ensure_dirs()
    client = chromadb.PersistentClient(path=str(settings.chroma_path))

    print("\n" + "═" * 60)
    print("  GENEL MEVZUAT dokümanları okunuyor...")
    print("═" * 60)
    genel_chunks = _build_chunks(settings.raw_genel_dir, NormSinifi.GENEL)

    print("\n" + "═" * 60)
    print("  ÖZEL ESASLAR dokümanları okunuyor...")
    print("═" * 60)
    ozel_chunks = _build_chunks(settings.raw_ozel_dir, NormSinifi.OZEL)

    _index_collection(client, settings.collection_genel, genel_chunks, reset)
    _index_collection(client, settings.collection_ozel, ozel_chunks, reset)

    # Denetim icin islenmis chunk'lari diske de yaz.
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    for name, chunks in (("genel", genel_chunks), ("ozel", ozel_chunks)):
        out = settings.processed_dir / f"chunks_{name}.jsonl"
        with out.open("w", encoding="utf-8") as fh:
            for c in chunks:
                fh.write(c.model_dump_json() + "\n")

    return {
        "genel_chunk": len(genel_chunks),
        "ozel_chunk": len(ozel_chunks),
        "toplam_chunk": len(genel_chunks) + len(ozel_chunks),
    }


if __name__ == "__main__":
    stats = build_index(reset=True)
    print(f"\n{'═' * 60}")
    print("  İNDEKSLEME ÖZETİ")
    print(f"{'═' * 60}")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    if stats["genel_chunk"] == 0 or stats["ozel_chunk"] == 0:
        print(
            "\nUYARI: Koleksiyonlardan biri boş. PDF'leri "
            "data/raw/genel_mevzuat ve data/raw/ozel_esaslar altına koyun."
        )
