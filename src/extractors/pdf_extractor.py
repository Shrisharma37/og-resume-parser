"""
src/extractors/pdf_extractor.py
High-performance PDF text and hyperlink extraction using PyMuPDF (fitz)
with two-column layout-aware reconstruction and conditional fallback to pdfplumber.
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    import pymupdf as fitz
    PYMUPDF_AVAILABLE = True
except ImportError:
    try:
        import fitz
        PYMUPDF_AVAILABLE = True
    except ImportError:
        fitz = None
        PYMUPDF_AVAILABLE = False

logger = logging.getLogger(__name__)


def _cluster_words_into_lines(words: List[Tuple[Any, ...]], y_tolerance: float = 3.0) -> List[str]:
    """Group word tuples (x0, y0, x1, y1, text, ...) into reading-order lines."""
    if not words:
        return []

    sorted_words = sorted(words, key=lambda w: (round(w[1] / y_tolerance), w[0]))
    lines: List[List[Tuple[Any, ...]]] = []
    current_line: List[Tuple[Any, ...]] = []
    current_y: Optional[float] = None

    for w in sorted_words:
        y0 = float(w[1])
        if current_y is None or abs(y0 - current_y) <= y_tolerance:
            current_line.append(w)
            if current_y is None:
                current_y = y0
        else:
            lines.append(sorted(current_line, key=lambda item: item[0]))
            current_line = [w]
            current_y = y0

    if current_line:
        lines.append(sorted(current_line, key=lambda item: item[0]))

    return [" ".join(str(w[4]) for w in line_words).strip() for line_words in lines if line_words]


def _extract_two_column_page_text(page: Any) -> Optional[str]:
    """
    Detect a clear vertical column gutter on a PDF page and reconstruct
    top banner + left column + right column in reading order.
    Returns None if the page is single-column or ambiguous.
    """
    page_width = float(getattr(page.rect, "width", 0.0) or 0.0)
    if page_width < 250.0:
        return None

    words = page.get_text("words")
    if not words or len(words) < 30:
        return None

    # Search for a vertical gutter between 30% and 65% of page width
    best_split_x: Optional[float] = None
    min_crossing = len(words)
    start_x = int(page_width * 0.30)
    end_x = int(page_width * 0.65)

    for candidate_x in range(start_x, end_x, 8):
        crossing = sum(1 for w in words if w[0] < candidate_x - 2 < w[2])
        if crossing < min_crossing:
            min_crossing = crossing
            best_split_x = float(candidate_x)
            if crossing == 0:
                break

    if best_split_x is None:
        return None

    # Separate any full-width banner lines at the very top that cross the gutter
    banner_bottom_y = 0.0
    crossing_words = [w for w in words if w[0] < best_split_x - 2 < w[2]]
    if crossing_words:
        # Only allow banner crossing near top (< 28% page height)
        page_height = float(getattr(page.rect, "height", 800.0) or 800.0)
        if any(w[1] > page_height * 0.28 for w in crossing_words):
            return None
        if len(crossing_words) > max(4, int(len(words) * 0.08)):
            return None
        banner_bottom_y = max(float(w[3]) for w in crossing_words) + 2.0

    banner_words = [w for w in words if w[1] < banner_bottom_y]
    body_words = [w for w in words if w[1] >= banner_bottom_y]

    left_words = [w for w in body_words if w[2] <= best_split_x + 2]
    right_words = [w for w in body_words if w[0] >= best_split_x - 2]

    if len(left_words) < 10 or len(right_words) < 10:
        return None

    # Ensure both columns span multiple distinct vertical lines (not an inline table row)
    left_lines_y = {round(w[1] / 6.0) for w in left_words}
    right_lines_y = {round(w[1] / 6.0) for w in right_words}
    if len(left_lines_y) < 4 or len(right_lines_y) < 4:
        return None

    chunks: List[str] = []
    if banner_words:
        chunks.extend(_cluster_words_into_lines(banner_words))
    chunks.extend(_cluster_words_into_lines(left_words))
    chunks.extend(_cluster_words_into_lines(right_words))
    return "\n".join(line for line in chunks if line)


def _extract_page_text_and_status(
    page: Any, page_num: int
) -> Tuple[str, bool, bool, str, Optional[float]]:
    """
    Extracts text for an individual PDF page with two-column layout awareness
    and selective OCR fallback when the page is scanned or low-density.
    Tracks original scanned state separately from OCR attempt/success/failure so
    successful OCR never erases scanned-source metadata.
    Returns: (extracted_text, was_scanned, ocr_applied, method, ocr_confidence)
    """
    two_col_text = _extract_two_column_page_text(page)
    page_text = two_col_text if two_col_text else page.get_text("text", sort=True).strip()
    if page_text:
        page_text = re.sub(r"\(cid:\d+\)", "•", page_text)

    # Detect whether the source page itself was scanned / low-density
    images = []
    try:
        images = page.get_images()
    except Exception:
        pass

    is_low_density = len(page_text.strip()) < 50
    has_images = len(images) > 0
    was_scanned = (is_low_density and has_images) or (len(page_text.strip()) < 15)

    ocr_applied = False
    method = "native"
    ocr_confidence: Optional[float] = None

    if was_scanned:
        method = "failed"
        # 1. Attempt selective per-page OCR via PyMuPDF native Tesseract interface
        try:
            tp = page.get_textpage_ocr(dpi=150, full=True)
            ocr_text = page.get_text(textpage=tp).strip()
            if ocr_text and len(ocr_text) > len(page_text.strip()):
                page_text = re.sub(r"\(cid:\d+\)", "•", ocr_text)
                ocr_applied = True
                method = "ocr_pymupdf"
        except Exception as ocr_err:
            logger.debug("PyMuPDF selective OCR not available on page %d: %s", page_num, ocr_err)

        # 2. Secondary fallback: render page pixmap and OCR via pytesseract (includes word confidence)
        if not ocr_applied:
            try:
                from src.extractors.image_extractor import (
                    extract_text_with_confidence,
                    is_tesseract_available,
                )
                if is_tesseract_available():
                    pix = page.get_pixmap(dpi=150)
                    img_bytes = pix.tobytes("png")
                    pytes_text, pytes_conf = extract_text_with_confidence(img_bytes, preprocess=True)
                    if pytes_text and len(pytes_text.strip()) > len(page_text.strip()):
                        page_text = re.sub(r"\(cid:\d+\)", "•", pytes_text)
                        ocr_applied = True
                        method = "ocr_tesseract"
                        ocr_confidence = pytes_conf
            except Exception as pytes_err:
                logger.debug("Pytesseract fallback not available on page %d: %s", page_num, pytes_err)

    return page_text, was_scanned, ocr_applied, method, ocr_confidence


def _extract_with_pymupdf(file_bytes: bytes) -> Dict[str, Any]:
    """
    Extracts text using PyMuPDF's layout/column-aware reconstruction,
    along with per-page selective OCR fallback, page metadata, and embedded hyperlinks.
    """
    extracted_pages: List[str] = []
    pages_meta: List[Dict[str, Any]] = []
    hyperlinks: Set[str] = set()
    scanned_pages: List[int] = []
    ocr_applied_pages: List[int] = []
    unresolved_ocr_pages: List[int] = []

    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        page_count = len(doc)
        for page_num, page in enumerate(doc):
            for link in page.get_links():
                uri = link.get("uri")
                if uri and uri.startswith(("http://", "https://", "mailto:")):
                    hyperlinks.add(uri.strip())

            page_text, was_scanned, ocr_applied, method, ocr_conf = _extract_page_text_and_status(
                page, page_num
            )
            ocr_attempted = was_scanned
            is_unreadable = was_scanned and not ocr_applied
            if was_scanned:
                scanned_pages.append(page_num)
                if method == "failed":
                    unresolved_ocr_pages.append(page_num + 1)
            if ocr_applied:
                ocr_applied_pages.append(page_num)

            pages_meta.append({
                "page_number": page_num + 1,
                "text": page_text,
                "method": method,
                "ocr_confidence": ocr_conf,
                "is_scanned": was_scanned,
                "ocr_attempted": ocr_attempted,
                "ocr_succeeded": ocr_applied,
                "unreadable": is_unreadable,
            })

            if page_text:
                extracted_pages.append(page_text)

    full_text = "\n\n".join(extracted_pages)
    is_doc_scanned = len(scanned_pages) == page_count if page_count > 0 else (len(full_text.strip()) < 50)

    return {
        "text": full_text,
        "page_count": page_count,
        "page_texts": extracted_pages,
        "pages": pages_meta,
        "hyperlinks": hyperlinks,
        "scanned_pages": scanned_pages,
        "unresolved_ocr_pages": unresolved_ocr_pages,
        "ocr_applied": len(ocr_applied_pages) > 0,
        "ocr_applied_pages": ocr_applied_pages,
        "is_scanned": is_doc_scanned,
    }


def _extract_with_pdfplumber_fallback(file_bytes: bytes) -> Dict[str, Any]:
    """
    Conditional fallback using pdfplumber when PyMuPDF yields empty or corrupted text.
    """
    try:
        import pdfplumber
    except ImportError:
        logger.warning("pdfplumber is not installed. Skipping fallback.")
        return {"text": "", "page_count": 0, "hyperlinks": set()}

    extracted_pages: List[str] = []
    hyperlinks: Set[str] = set()
    page_count = 0

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        page_count = len(pdf.pages)
        for page in pdf.pages:
            text = page.extract_text(layout=True)
            if text and text.strip():
                text = re.sub(r"\(cid:\d+\)", "•", text.strip())
                extracted_pages.append(text)

            for link in getattr(page, "hyperlinks", []) or []:
                uri = link.get("uri")
                if uri and uri.startswith(("http://", "https://", "mailto:")):
                    hyperlinks.add(uri.strip())

    return {
        "text": "\n\n".join(extracted_pages),
        "page_count": page_count,
        "hyperlinks": hyperlinks,
    }


def extract_pdf_data(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    """
    High-speed PDF extractor.
    Uses PyMuPDF as the primary engine (<15ms) and falls back to pdfplumber
    only if extraction fails or returns fewer than 50 characters.
    """
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    file_size = len(file_bytes)

    result: Dict[str, Any] = {"text": "", "page_count": 0, "hyperlinks": set()}
    used_fallback = False

    if PYMUPDF_AVAILABLE:
        try:
            result = _extract_with_pymupdf(file_bytes)
        except Exception as exc:
            logger.warning("PyMuPDF failed on %s: %s. Switching to fallback.", filename, exc)
            result = _extract_with_pdfplumber_fallback(file_bytes)
            used_fallback = True
    else:
        result = _extract_with_pdfplumber_fallback(file_bytes)
        used_fallback = True

    raw_text = result["text"]
    hyperlinks = result["hyperlinks"]

    if not used_fallback and len(raw_text.strip()) < 50:
        fallback_result = _extract_with_pdfplumber_fallback(file_bytes)
        if len(fallback_result["text"].strip()) > len(raw_text.strip()):
            raw_text = fallback_result["text"]
            hyperlinks.update(fallback_result["hyperlinks"])
            result["page_count"] = fallback_result.get("page_count", result.get("page_count", 0))

    is_scanned = result.get("is_scanned") if "is_scanned" in result else (len(raw_text.strip()) < 50)

    if hyperlinks:
        raw_text += "\n\nEmbedded Links:\n" + "\n".join(sorted(hyperlinks))

    return {
        "text": raw_text,
        "is_scanned": is_scanned,
        "file_hash": file_hash,
        "file_size": file_size,
        "file_name": filename,
        "page_count": result.get("page_count", 1),
        "page_texts": result.get("page_texts", []),
        "pages": result.get("pages", []),
        "scanned_pages": result.get("scanned_pages", []),
        "unresolved_ocr_pages": result.get("unresolved_ocr_pages", []),
        "ocr_applied": result.get("ocr_applied", False),
        "ocr_applied_pages": result.get("ocr_applied_pages", []),
        "hyperlinks": hyperlinks,
    }


# Backwards compatibility alias
extract_pdf = extract_pdf_data
