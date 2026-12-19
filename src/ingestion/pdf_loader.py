"""PDF / DOCX / metin dosyalarindan ham metin cikarma.

pdfplumber ile dijital PDF'lerden metin alinir; bir sayfada metin yoksa
(taranmis PDF) pytesseract OCR yedegine dusulur.
python-docx ile DOCX dosyalarindan metin cikarilir.
"""
from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Bu esigin altinda metin iceren sayfa "taranmis" kabul edilir.
MIN_CHARS_PER_PAGE = 50


def load_document(path: Path) -> str:
    """Tek bir dokumandan ham metni dondurur (.pdf, .txt veya .docx)."""
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".docx":
        return _load_docx(path)
    raise ValueError(f"Desteklenmeyen dosya turu: {path}")


def _load_pdf(path: Path) -> str:
    import pdfplumber

    pages: list[str] = []
    ocr_sayfa = 0
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            if len(text.strip()) < MIN_CHARS_PER_PAGE:
                ocr = _ocr_page(page, path, i)
                if len(ocr.strip()) > len(text.strip()):
                    text = ocr
                    ocr_sayfa += 1
            pages.append(text)

    full = "\n".join(pages)
    if ocr_sayfa:
        logger.info("%s: %d sayfada OCR kullanildi", path.name, ocr_sayfa)
    if len(full.strip()) < MIN_CHARS_PER_PAGE:
        logger.warning(
            "%s: cok az metin cikarildi (%d karakter) — kalite kontrolu gerekli",
            path.name,
            len(full.strip()),
        )
    return full


def _load_docx(path: Path) -> str:
    """python-docx ile DOCX dosyalarindan paragraf metinlerini cikarir."""
    try:
        from docx import Document
    except ImportError:
        raise ImportError(
            "DOCX desteği için python-docx yüklü olmalı: pip install python-docx"
        )

    doc = Document(str(path))
    paragraphs: list[str] = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            paragraphs.append(text)

    # Tablolardan da metin cikar
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                paragraphs.append(" | ".join(cells))

    full = "\n".join(paragraphs)
    if len(full.strip()) < MIN_CHARS_PER_PAGE:
        logger.warning(
            "%s: DOCX'ten cok az metin cikarildi (%d karakter)",
            path.name,
            len(full.strip()),
        )
    return full


def _ocr_page(page, path: Path, idx: int) -> str:
    try:
        import pytesseract
        import os
        
        # Windows: varsayilan kurulum yolunda Tesseract varsa onu kullan.
        win = r"C:\Program Files\Tesseract-OCR"
        if os.name == "nt" and os.path.exists(os.path.join(win, "tesseract.exe")):
            pytesseract.pytesseract.tesseract_cmd = os.path.join(win, "tesseract.exe")
            os.environ.setdefault("TESSDATA_PREFIX", os.path.join(win, "tessdata"))

        image = page.to_image(resolution=300).original
        return pytesseract.image_to_string(image, lang="tur")
    except Exception as exc:  # noqa: BLE001 - OCR best-effort
        logger.warning("%s sayfa %d: OCR basarisiz (%s)", path.name, idx + 1, exc)
        return ""


def iter_documents(directory: Path):
    """Bir dizindeki tum .pdf, .txt ve .docx dosyalarini ad sirasiyla gezer."""
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() in (".pdf", ".txt", ".docx"):
            yield path
