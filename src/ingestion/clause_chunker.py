"""Madde tabanli (clause-based) dinamik parcalama.

Turk mevzuati "MADDE n" yapisindadir. Her madde, idari butunlugu korumak icin
tek bir chunk olur. Bir madde cok uzunsa %15 ortusmeli alt-parcalara bolunur.
Her chunk'a ait oldugu Bolum/Kisim basligi baglam on-eki olarak eklenir.
"""
from __future__ import annotations

import re

from config.settings import settings
from src.schemas import Chunk, ChunkMetadata, NormSinifi

# "MADDE 4", "MADDE 4-", "MADDE 4 –", "Madde 4 —", "GECICI MADDE 1"
_MADDE_RE = re.compile(
    r"^[ \t]*(GE[Çç][İıiI]C[İıiI])?[ \t]*"
    r"MADDE[ \t]*[-–—]?[ \t]*(\d+)\b",
    re.IGNORECASE | re.MULTILINE,
)


def _format_madde_no(match: re.Match) -> str:
    no = match.group(2)
    return f"Gecici Madde {no}" if match.group(1) else f"Madde {no}"


def _find_baslik(text: str, pos: int) -> str | None:
    """`pos` konumundan onceki son Bolum/Kisim basligini bulur."""
    found: str | None = None
    for line in text[:pos].splitlines():
        s = line.strip()
        if s and len(s) < 120 and ("BÖLÜM" in s.upper() or "KISIM" in s.upper()):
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
    kaynak_dosya: str,
    norm_sinifi: NormSinifi,
    hiyerarsi_seviyesi: int,
) -> list[Chunk]:
    """Bir dokumanin tam metnini madde bazli chunk listesine cevirir."""
    stem = kaynak_dosya.rsplit(".", 1)[0]
    matches = list(_MADDE_RE.finditer(text))
    chunks: list[Chunk] = []
    counter = 0

    def _add(body: str, madde_no: str | None, baslik: str | None) -> None:
        nonlocal counter
        body = body.strip()
        if len(body) < 20:
            return
        for piece in _split_with_overlap(body):
            prefix = f"{baslik}\n" if baslik else ""
            chunks.append(
                Chunk(
                    id=f"{stem}#{counter}",
                    text=f"{prefix}{piece}".strip(),
                    metadata=ChunkMetadata(
                        kaynak_dosya=kaynak_dosya,
                        madde_no=madde_no,
                        baslik=baslik,
                        norm_sinifi=norm_sinifi,
                        hiyerarsi_seviyesi=hiyerarsi_seviyesi,
                        chunk_index=counter,
                    ),
                )
            )
            counter += 1

    if not matches:
        # MADDE yapisi yok: duz ortusmeli parcalama
        _add(text, None, None)
        return chunks

    # Ilk maddeden onceki onsoz (baslik/amac vb.)
    preamble = text[: matches[0].start()].strip()
    if len(preamble) >= 80:
        _add(preamble, None, None)

    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        _add(text[start:end], _format_madde_no(m), _find_baslik(text, start))

    return chunks
