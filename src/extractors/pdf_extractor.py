"""
src/extractors/pdf_extractor.py
High-performance PDF text and hyperlink extraction using PyMuPDF (fitz)
with two-column layout-aware reconstruction and conditional fallback to pdfplumber.

Flow Role:
    orchestrator.extract_document_data() [.pdf]
      -> extract_pdf_data()
         1. _extract_with_pymupdf() -> per-page TextPage + 2-col sweep + dual-tier OCR fallback
         2. _extract_with_pdfplumber_fallback() [only if PyMuPDF failed or < 50 chars]
         3. Append Embedded Links block -> Flows into text_normalizer.normalize_resume_text()
"""

from __future__ import annotations

import hashlib
import io
import logging
import math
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
_CID_RE = re.compile(r"\(cid:\d+\)")


# =========================================================================
# SECTION 1: Layout-Aware Reading Order & Two-Column Reconstruction
# =========================================================================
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


def _extract_two_column_page_text(
    page: Any,
    words: Optional[List[Tuple[Any, ...]]] = None,
) -> Optional[str]:
    """
    Detect a clear vertical column gutter on a PDF page and reconstruct
    top banner + left column + right column in reading order.
    Uses an O(W + B) difference-array sweep over vertical gutter buckets.
    Returns None if the page is single-column or ambiguous.
    """
    page_width = float(getattr(page.rect, "width", 0.0) or 0.0)
    if page_width < 250.0:
        return None

    if words is None:
        words = page.get_text("words")
    if not words or len(words) < 30:
        return None

    # Search for a vertical gutter between 30% and 65% of page width in O(W + B)
    best_split_x: Optional[float] = None
    min_crossing = len(words)
    start_x = int(page_width * 0.30)
    end_x = int(page_width * 0.65)

    if end_x > start_x:
        num_buckets = ((end_x - start_x - 1) // 8) + 1
        diff = [0] * (num_buckets + 1)
        for w in words:
            lo = float(w[0]) + 2.0
            hi = float(w[2]) + 2.0
            k_start = max(0, (int(math.floor(lo - start_x)) // 8) + 1)
            k_end = min(num_buckets, int(math.ceil((hi - start_x) / 8.0)))
            if k_start < k_end:
                diff[k_start] += 1
                diff[k_end] -= 1

        crossing = 0
        for k in range(num_buckets):
            crossing += diff[k]
            if crossing < min_crossing:
                min_crossing = crossing
                best_split_x = float(start_x + k * 8)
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


# =========================================================================
# SECTION 2: Per-Page Extraction & Scanned-PDF Dual-Tier OCR Fallback
# =========================================================================
def _extract_page_text_and_status(
    page: Any, page_num: int
) -> Tuple[str, bool, bool, str, Optional[float]]:
    """
    Extracts text for an individual PDF page with two-column layout awareness
    and selective OCR fallback when the page is scanned or low-density.
    Builds a single PyMuPDF TextPage per page to cut extraction CPU and memory.
    Returns: (extracted_text, was_scanned, ocr_applied, method, ocr_confidence)
    """
    tp = None
    words: Optional[List[Tuple[Any, ...]]] = None
    try:
        tp = page.get_textpage()
        words = tp.extractWORDS()
    except Exception:
        tp = None
        words = None

    two_col_text = _extract_two_column_page_text(page, words=words)
    if two_col_text:
        page_text = two_col_text
    elif tp is not None:
        page_text = page.get_text("text", sort=True, textpage=tp).strip()
    else:
        page_text = page.get_text("text", sort=True).strip()

    # Release TextPage reference promptly to minimize peak C memory across multi-page PDFs
    tp = None

    if page_text:
        page_text = _CID_RE.sub("•", page_text)

    # Detect whether the source page itself was scanned / low-density
    stripped_len = len(page_text.strip())
    is_low_density = stripped_len < 50
    has_images = False
    if is_low_density:
        try:
            has_images = len(page.get_images()) > 0
        except Exception:
            has_images = False

    was_scanned = (is_low_density and has_images) or (stripped_len < 15)

    ocr_applied = False
    method = "native"
    ocr_confidence: Optional[float] = None

    if was_scanned:
        method = "failed"
        # 1. Attempt selective per-page OCR via PyMuPDF native Tesseract interface
        try:
            ocr_tp = page.get_textpage_ocr(dpi=150, full=True)
            ocr_text = page.get_text(textpage=ocr_tp).strip()
            if ocr_text and len(ocr_text) > stripped_len:
                page_text = _CID_RE.sub("•", ocr_text)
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
                    if pytes_text and len(pytes_text.strip()) > stripped_len:
                        page_text = _CID_RE.sub("•", pytes_text)
                        ocr_applied = True
                        method = "ocr_tesseract"
                        ocr_confidence = pytes_conf
            except Exception as pytes_err:
                logger.debug("Pytesseract fallback not available on page %d: %s", page_num, pytes_err)

    return page_text, was_scanned, ocr_applied, method, ocr_confidence


# =========================================================================
# SECTION 3: Engine Backends (PyMuPDF Primary, pdfplumber Conditional) & Entrypoint
# Next -> Output dict ('text', 'pages', 'scanned_pages', ...) flows to text_normalizer.
# =========================================================================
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


def render_pdf_page_images(
    file_bytes: bytes,
    page_numbers: Optional[List[int]] = None,
    dpi: int = 150,
    max_pages: int = 5,
) -> List[Dict[str, Any]]:
    """
    Render specified 0-based PDF pages (or all pages up to max_pages) as PNG bytes
    for vision/OCR inspection on scanned or low-density PDFs.
    """
    if not PYMUPDF_AVAILABLE or fitz is None:
        return []
    images: List[Dict[str, Any]] = []
    try:
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            targets = (
                [p for p in page_numbers if 0 <= p < len(doc)]
                if page_numbers is not None
                else list(range(len(doc)))
            )
            for p_idx in targets[:max_pages]:
                pix = doc[p_idx].get_pixmap(dpi=dpi)
                images.append({
                    "page_number": p_idx + 1,
                    "png_bytes": pix.tobytes("png"),
                })
    except Exception as exc:
        logger.debug("Failed rendering PDF page images: %s", exc)
    return images


# Backwards compatibility alias
extract_pdf = extract_pdf_data
