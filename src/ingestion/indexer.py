"""Data layering and ChromaDB indexing.

`settings.raw_general_dir` -> `settings.collection_general` (norm_class=general)
`settings.raw_special_dir` -> `settings.collection_special` (norm_class=special)

Data isolation is fixed here: each agent only ever sees its own collection.
Embeddings are computed in batches with a progress bar.

Run with: python -m src.ingestion.indexer
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import chromadb
from tqdm import tqdm

from config.settings import settings
from src.ingestion.clause_chunker import chunk_document
from src.ingestion.pdf_loader import iter_documents, load_document
from src.llm.embedder import Embedder
from src.profile import get_profile
from src.schemas import Chunk, NormClass
from src.utils import setup_console

setup_console()
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Embedding batch size (bounds GPU memory use).
EMBED_BATCH_SIZE = 64
# Chunks per ChromaDB `add` call (ChromaDB rejects very large batches).
CHROMA_BATCH_SIZE = 5000
# Documents with less extracted text than this are skipped.
MIN_DOCUMENT_CHARS = 50


def infer_hierarchy_level(filename: str, norm_class: NormClass) -> int:
    """Infer the hierarchy-of-norms level of a document from its file name.

    The levels and their file-name keywords come from the profile lexicon
    "ingestion" (`hierarchy_levels`, checked in order; smaller = higher-ranking
    norm). Without a keyword match the per-class default is used.

    A wrong level undermines conflict resolution, so every assignment is
    logged and should be spot-checked after indexing.
    """
    lex = get_profile().lexicon("ingestion")
    name = filename.lower()
    for entry in lex["hierarchy_levels"]:
        if any(keyword.lower() in name for keyword in entry["keywords"]):
            return int(entry["level"])
    return int(lex["default_hierarchy_level"][norm_class.value])


def _build_chunks(directory: Path, norm_class: NormClass) -> list[Chunk]:
    chunks: list[Chunk] = []
    doc_paths = list(iter_documents(directory))
    if not doc_paths:
        logger.warning("No documents found under %s", directory)
        return chunks

    for path in tqdm(doc_paths, desc=f"Reading documents ({norm_class.value})", unit="file"):
        try:
            text = load_document(path)
            if not text or len(text.strip()) < MIN_DOCUMENT_CHARS:
                logger.warning("Skipping (too short): %s", path.name)
                continue
            level = infer_hierarchy_level(path.name, norm_class)
            doc_chunks = chunk_document(text, path.name, norm_class, level)
            logger.info(
                "%s -> %d chunks | norm_class=%s hierarchy_level=%d",
                path.name,
                len(doc_chunks),
                norm_class.value,
                level,
            )
            chunks.extend(doc_chunks)
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to process document %s: %s", path.name, exc)
            continue
    return chunks


def _embed_in_batches(chunks: list[Chunk]) -> list[list[float]]:
    """Embed chunk texts batch by batch to bound memory use."""
    embedder = Embedder.get()
    texts = [c.text for c in chunks]
    all_embeddings: list[list[float]] = []

    for i in tqdm(range(0, len(texts), EMBED_BATCH_SIZE), desc="Embedding", unit="batch"):
        all_embeddings.extend(embedder.embed_passages(texts[i : i + EMBED_BATCH_SIZE]))

    return all_embeddings


def _index_collection(client, collection_name: str, chunks: list[Chunk], reset: bool) -> None:
    if reset:
        try:
            client.delete_collection(collection_name)
        except Exception:  # noqa: BLE001 - a missing collection is fine
            pass
    collection = client.get_or_create_collection(
        collection_name, metadata={"hnsw:space": "cosine"}
    )
    if not chunks:
        logger.warning("%s: no chunks, created an empty collection", collection_name)
        return

    print(f"\n{'─' * 40}")
    print(f"  {collection_name}: embedding {len(chunks)} chunks...")
    embeddings = _embed_in_batches(chunks)

    for i in tqdm(
        range(0, len(chunks), CHROMA_BATCH_SIZE), desc=f"ChromaDB ({collection_name})", unit="batch"
    ):
        end = min(i + CHROMA_BATCH_SIZE, len(chunks))
        collection.add(
            ids=[c.id for c in chunks[i:end]],
            documents=[c.text for c in chunks[i:end]],
            embeddings=embeddings[i:end],
            metadatas=[c.metadata.to_chroma() for c in chunks[i:end]],
        )

    logger.info("%s: indexed %d chunks", collection_name, len(chunks))


def build_index(reset: bool = True) -> dict:
    """Build (or rebuild) both collections and return summary statistics."""
    settings.ensure_dirs()
    client = chromadb.PersistentClient(path=str(settings.chroma_path))

    print("\n" + "═" * 60)
    print(f"  Reading general documents from {settings.raw_general_dir} ...")
    print("═" * 60)
    general_chunks = _build_chunks(settings.raw_general_dir, NormClass.GENERAL)

    print("\n" + "═" * 60)
    print(f"  Reading special documents from {settings.raw_special_dir} ...")
    print("═" * 60)
    special_chunks = _build_chunks(settings.raw_special_dir, NormClass.SPECIAL)

    _index_collection(client, settings.collection_general, general_chunks, reset)
    _index_collection(client, settings.collection_special, special_chunks, reset)

    # Also write the processed chunks to disk for auditing.
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    for norm_class, chunks in (
        (NormClass.GENERAL, general_chunks),
        (NormClass.SPECIAL, special_chunks),
    ):
        out = settings.processed_dir / f"chunks_{norm_class.value}.jsonl"
        with out.open("w", encoding="utf-8") as fh:
            for c in chunks:
                fh.write(c.model_dump_json() + "\n")

    return {
        "general_chunks": len(general_chunks),
        "special_chunks": len(special_chunks),
        "total_chunks": len(general_chunks) + len(special_chunks),
    }


if __name__ == "__main__":
    stats = build_index(reset=True)
    print(f"\n{'═' * 60}")
    print("  INDEXING SUMMARY")
    print(f"{'═' * 60}")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    if stats["general_chunks"] == 0 or stats["special_chunks"] == 0:
        print(
            "\nWARNING: one of the collections is empty. Put the documents under "
            f"{settings.raw_general_dir} and {settings.raw_special_dir}."
        )
