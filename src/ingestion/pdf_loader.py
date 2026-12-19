"""Raw text extraction from PDF, DOCX and plain-text files.

Digital PDFs are read with pdfplumber; a page without a text layer (scanned
PDF) falls back to pytesseract OCR. DOCX files are read with python-docx.
The OCR language comes from the active profile (lexicon "ingestion").
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from src.profile import get_profile

logger = logging.getLogger(__name__)

# A page with fewer extracted characters than this is treated as scanned.
MIN_CHARS_PER_PAGE = 50

SUPPORTED_SUFFIXES = (".pdf", ".txt", ".docx")

# Default Tesseract install location on Windows.
_WIN_TESSERACT_DIR = r"C:\Program Files\Tesseract-OCR"


def load_document(path: Path) -> str:
    """Return the raw text of one document (.pdf, .txt or .docx)."""
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".docx":
        return _load_docx(path)
    raise ValueError(f"Unsupported file type: {path}")


def _load_pdf(path: Path) -> str:
    import pdfplumber

    pages: list[str] = []
    ocr_pages = 0
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            if len(text.strip()) < MIN_CHARS_PER_PAGE:
                ocr = _ocr_page(page, path, i)
                if len(ocr.strip()) > len(text.strip()):
                    text = ocr
                    ocr_pages += 1
            pages.append(text)

    full = "\n".join(pages)
    if ocr_pages:
        logger.info("%s: OCR used on %d page(s)", path.name, ocr_pages)
    if len(full.strip()) < MIN_CHARS_PER_PAGE:
        logger.warning(
            "%s: very little text extracted (%d characters); check the source quality",
            path.name,
            len(full.strip()),
        )
    return full


def _load_docx(path: Path) -> str:
    """Extract paragraph and table text from a DOCX file with python-docx."""
    try:
        from docx import Document
    except ImportError:
        raise ImportError(
            "DOCX support requires python-docx: pip install python-docx"
        )

    doc = Document(str(path))
    paragraphs: list[str] = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            paragraphs.append(text)

    # Table text as well, one row per line.
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                paragraphs.append(" | ".join(cells))

    full = "\n".join(paragraphs)
    if len(full.strip()) < MIN_CHARS_PER_PAGE:
        logger.warning(
            "%s: very little text extracted from DOCX (%d characters)",
            path.name,
            len(full.strip()),
        )
    return full


def _ocr_page(page, path: Path, idx: int) -> str:
    try:
        import pytesseract

        # Windows: use Tesseract from the default install location if present.
        exe = os.path.join(_WIN_TESSERACT_DIR, "tesseract.exe")
        if os.name == "nt" and os.path.exists(exe):
            pytesseract.pytesseract.tesseract_cmd = exe
            os.environ.setdefault("TESSDATA_PREFIX", os.path.join(_WIN_TESSERACT_DIR, "tessdata"))

        language = get_profile().lexicon("ingestion")["ocr_language"]
        image = page.to_image(resolution=300).original
        return pytesseract.image_to_string(image, lang=language)
    except Exception as exc:  # noqa: BLE001 - OCR is best-effort
        logger.warning("%s page %d: OCR failed (%s)", path.name, idx + 1, exc)
        return ""


def iter_documents(directory: Path):
    """Yield all .pdf, .txt and .docx files of a directory in name order."""
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path
