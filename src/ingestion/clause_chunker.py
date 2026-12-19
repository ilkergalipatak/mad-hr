"""Clause-based dynamic chunking.

Legislation is organised in numbered articles. Each article becomes a single
chunk so that a provision is never split from its context. An article longer
than `max_chunk_chars` is split into overlapping sub-chunks. The most recent
section/part heading before an article is prepended as a context prefix.

The article-heading pattern, the article labels and the section-heading
keywords come from the active profile (lexicon namespace "chunker").
"""
from __future__ import annotations

import re
from functools import lru_cache

from config.settings import settings
from src.profile import get_profile
from src.schemas import Chunk, ChunkMetadata, NormClass

# Bodies shorter than this are dropped (page numbers, stray headings).
MIN_BODY_CHARS = 20
# Text before the first article is kept only if it is at least this long.
MIN_PREAMBLE_CHARS = 80
# Lines of this length or longer are never treated as section headings.
MAX_HEADING_CHARS = 120


def _lexicon() -> dict:
    return get_profile().lexicon("chunker")


@lru_cache(maxsize=None)
def _compile_article_pattern(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE | re.MULTILINE)


def article_pattern() -> re.Pattern:
    """Compiled article-heading regex of the active profile.

    Group 1 is the optional transitional-article marker, group 2 the number.
    """
    return _compile_article_pattern(_lexicon()["article_heading_pattern"])


def _format_article_no(match: re.Match) -> str:
    key = "transitional_article_label" if match.group(1) else "article_label"
    return _lexicon()[key].format(number=match.group(2))


def _find_section_title(text: str, pos: int) -> str | None:
    """Return the last section/part heading that occurs before `pos`."""
    keywords = _lexicon()["section_heading_keywords"]
    found: str | None = None
    for line in text[:pos].splitlines():
        s = line.strip()
        if s and len(s) < MAX_HEADING_CHARS and any(k in s.upper() for k in keywords):
            found = s
    return found


def _split_with_overlap(text: str) -> list[str]:
    max_chars = settings.max_chunk_chars
    if len(text) <= max_chars:
        return [text]
    step = max(1, int(max_chars * (1 - settings.chunk_overlap_ratio)))
    pieces: list[str] = []
    i = 0
    while i < len(text):
        pieces.append(text[i : i + max_chars])
        if i + max_chars >= len(text):
            break
        i += step
    return pieces


def chunk_document(
    text: str,
    source_file: str,
    norm_class: NormClass,
    hierarchy_level: int,
) -> list[Chunk]:
    """Convert the full text of one document into a list of article chunks."""
    stem = source_file.rsplit(".", 1)[0]
    matches = list(article_pattern().finditer(text))
    chunks: list[Chunk] = []
    counter = 0

    def _add(body: str, article_no: str | None, title: str | None) -> None:
        nonlocal counter
        body = body.strip()
        if len(body) < MIN_BODY_CHARS:
            return
        for piece in _split_with_overlap(body):
            prefix = f"{title}\n" if title else ""
            chunks.append(
                Chunk(
                    id=f"{stem}#{counter}",
                    text=f"{prefix}{piece}".strip(),
                    metadata=ChunkMetadata(
                        source_file=source_file,
                        article_no=article_no,
                        title=title,
                        norm_class=norm_class,
                        hierarchy_level=hierarchy_level,
                        chunk_index=counter,
                    ),
                )
            )
            counter += 1

    if not matches:
        # No article structure: plain overlapping split.
        _add(text, None, None)
        return chunks

    # Preamble before the first article (title, purpose, etc.).
    preamble = text[: matches[0].start()].strip()
    if len(preamble) >= MIN_PREAMBLE_CHARS:
        _add(preamble, None, None)

    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        _add(text[start:end], _format_article_no(m), _find_section_title(text, start))

    return chunks
