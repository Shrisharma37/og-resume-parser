"""
src/normalization/text_normalizer.py
Consistent text normalization pipeline between document extraction and section parsing.
Preserves original extracted text untouched for evidence traceability alongside cleaned
normalized text and structured section chunks.

Flow Role:
    orchestrator.parse() [Step 1b]
      -> normalize_resume_text(raw_text, doc_type, page_texts, pages_metadata)
      -> Branches into normalize_pdf_text() or normalize_docx_text()
      -> Returns NormalizedDocument(original_text, normalized_text, pages)
      -> normalized_text feeds segment_resume_sections(); original_text anchors evidence validation.
"""

from __future__ import annotations

import re
import time
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field

DocType = Literal["pdf", "docx", "image", "text"]

# Explicit typography ligature table (avoids destructive NFKC rewrites on math/units)
# =========================================================================
# SECTION 1: Typography Lookup Tables & Regex Artifacts
# =========================================================================
_LIGATURE_MAP = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "ft",
    "\ufb06": "st",
    "\ua732": "AA",
    "\ua733": "aa",
}

# Invisible/zero-width characters and non-breaking spaces
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\u200e\u200f\ufeff\u00ad\u2060]")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd]")
_NBSP_RE = re.compile(r"[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]")

# Decorative bullet glyphs to standardize to clean bullet prefix
_WEIRD_BULLET_RE = re.compile(r"(?m)^\s*(?:[\u00b7\u25aa\u25ab\u25e6\u25cf\u27a2\u27a4\u2756\u25b8\u25ba\uf0b7\uf0a7\uf0d8]|\(cid:\d+\))\s*")
_CID_INLINE_RE = re.compile(r"\(cid:\d+\)")

# Smart quotes & punctuation consistency
_PUNCT_MAP = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201b": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u201f": '"',
    "\u2026": "...",
})

# Hyphenated line break (e.g. "develop-\nment")
_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})")

# Page numbers / page markers commonly emitted in multi-page PDFs
_PAGE_NUMBER_LINE_RE = re.compile(
    r"^\s*(?:page\s+\d+(?:\s*(?:of|/)\s*\d+)?|-\s*\d+\s*-|\d+\s*/\s*\d+)\s*$",
    re.IGNORECASE,
)

# Bullet / numbered list / header / pipe guards for safe line-wrap unwrapping
_LIST_START_RE = re.compile(r"^(?:[•\-\*▪▫◦]|\d+[\.\)]|[A-Za-z]\))\s+")
_ALL_CAPS_HEADER_RE = re.compile(r"^[A-Z0-9\s&/\-]{3,50}:?$")
_URL_OR_EMAIL_RE = re.compile(r"(?:https?://|www\.|mailto:|@)", re.IGNORECASE)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"(?<=\w)\s+([,;:])(?=\s|$)")
_SPACE_BEFORE_PERIOD_RE = re.compile(r"(?<=[A-Za-z0-9])\s+\.(?=\s|$)")


class NormalizedDocument(BaseModel):
    """
    Holds the three text representations required by downstream stages:
    1. original_text: Raw extracted text (never mutated or overwritten).
    2. normalized_text: Cleaned text fed to section mapper and deterministic parsers.
    3. sections: Optional segmented section map populated after section mapping.
    """

    original_text: str
    normalized_text: str
    doc_type: DocType = "pdf"
    sections: Dict[str, str] = Field(default_factory=dict)
    pages: List[Dict[str, Any]] = Field(default_factory=list)
    stats: Dict[str, Any] = Field(default_factory=dict)


# =========================================================================
# SECTION 2: Unicode Cleanup, Whitespace Normalization & Line Unwrapping
# =========================================================================
def normalize_unicode(text: str) -> str:
    """
    Applies safe NFC Unicode normalization, ligature expansion, invisible-character removal,
    non-breaking space replacement, encoding artifact cleanup, and punctuation standardization
    while preserving math operators and technical symbols (C++, C#, .NET, ×, ≤, ≥).
    """
    if not text:
        return ""

    out = text
    # 1. Expand known Latin ligatures without corrupting math superscripts/operators
    for lig, replacement in _LIGATURE_MAP.items():
        if lig in out:
            out = out.replace(lig, replacement)

    # 2. NFC canonical composition
    out = unicodedata.normalize("NFC", out)

    # 3. Convert non-breaking and exotic horizontal whitespace to ASCII space
    out = _NBSP_RE.sub(" ", out)

    # 4. Strip zero-width, soft-hyphen, and control artifacts
    out = _INVISIBLE_CHARS_RE.sub("", out)
    out = _CONTROL_CHARS_RE.sub("", out)

    # 5. Standardize curly quotes / ellipsis
    out = out.translate(_PUNCT_MAP)

    # 6. Normalize (cid:N) glyphs and decorative bullets cleanly
    out = _WEIRD_BULLET_RE.sub("• ", out)
    out = _CID_INLINE_RE.sub("•", out)

    return out


def _should_unwrap_lines(prev_line: str, next_line: str) -> bool:
    """
    Checks whether a newline between two non-empty lines represents broken mid-sentence
    line wrapping rather than a paragraph break, section header, table row, or bullet.
    """
    if not prev_line or not next_line:
        return False

    # Never unwrap across table pipes, bullets, URLs, emails, or explicit headings
    if "|" in prev_line or "|" in next_line:
        return False
    if _LIST_START_RE.match(next_line):
        return False
    if _ALL_CAPS_HEADER_RE.match(prev_line) or _ALL_CAPS_HEADER_RE.match(next_line):
        return False
    if prev_line.endswith((":", ".", "!", "?", ";", "|")):
        return False
    if _URL_OR_EMAIL_RE.search(prev_line) and _URL_OR_EMAIL_RE.search(next_line):
        return False

    # Unwrap when prev_line is prose-length (>= 25 chars) and next_line begins lowercase
    # or begins with continuation punctuation
    first_char = next_line[0]
    if len(prev_line) >= 20 and (first_char.islower() or first_char in (",", ";", ")")):
        return True

    return False


def normalize_whitespace(text: str, unwrap_broken_lines: bool = True) -> str:
    """
    Cleans tabs, repeated horizontal spaces, excessive blank lines, inconsistent indentation,
    spurious spaces before punctuation, and mid-sentence line wraps while preserving
    paragraph and section boundaries.
    """
    if not text:
        return ""

    # Normalize CRLF / CR line endings
    out = text.replace("\r\n", "\n").replace("\r", "\n")

    cleaned_lines: List[str] = []
    for raw_line in out.splitlines():
        # Convert tabs cleanly; collapse runs of tabs/multiple spaces
        line = raw_line.replace("\t", " ")
        line = re.sub(r"[ ]{2,}", " ", line).strip()

        if line:
            # Clean unnecessary spaces around commas/semicolons/colons/periods in prose
            line = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", line)
            line = _SPACE_BEFORE_PERIOD_RE.sub(".", line)
            # Standardize list markers like "-item" -> "- item" or "•item" -> "• item"
            line = re.sub(r"^•(\S)", r"• \1", line)

        cleaned_lines.append(line)

    # Conditionally unwrap broken line wraps while preserving blank lines
    if unwrap_broken_lines:
        unwrapped_lines: List[str] = []
        for line in cleaned_lines:
            if (
                line
                and unwrapped_lines
                and unwrapped_lines[-1]
                and _should_unwrap_lines(unwrapped_lines[-1], line)
            ):
                unwrapped_lines[-1] = f"{unwrapped_lines[-1]} {line}"
            else:
                unwrapped_lines.append(line)
        cleaned_lines = unwrapped_lines

    out = "\n".join(cleaned_lines)
    # Collapse 3+ blank lines to max 2 newlines (paragraph separator)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


# =========================================================================
# SECTION 3: Multi-Page Edge Artifact Removal & Document Entrypoints
# Next -> orchestrator feeds NormalizedDocument.normalized_text into segment_resume_sections().
# =========================================================================
def _detect_repeated_headers_footers(page_texts: List[str]) -> set[str]:
    """
    Detects lines appearing identically at the top or bottom edge across >= 2 pages,
    typically representing running PDF headers/footers.
    """
    if len(page_texts) < 2:
        return set()

    edge_counts: Counter[str] = Counter()
    for p_text in page_texts:
        non_empty = [ln.strip() for ln in p_text.splitlines() if ln.strip()]
        if not non_empty:
            continue
        edges = set(non_empty[:2] + non_empty[-2:])
        for edge in edges:
            # Never treat long narrative lines or short bullet/skills as running header/footer
            if 3 <= len(edge) <= 80 and not _LIST_START_RE.match(edge):
                edge_counts[edge] += 1

    return {line for line, count in edge_counts.items() if count >= 2}


def _strip_page_artifacts(text: str, repeated_edges: set[str]) -> Tuple[str, int, int]:
    """Removes repeated edge headers/footers and standalone page number markers."""
    removed_headers = 0
    removed_page_nums = 0
    kept_lines: List[str] = []

    lines = text.splitlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped and stripped in repeated_edges:
            removed_headers += 1
            continue
        if _PAGE_NUMBER_LINE_RE.match(stripped):
            removed_page_nums += 1
            continue
        # Isolated numeric line right at page boundary (between blank lines or edge)
        if re.fullmatch(r"\d{1,3}", stripped):
            prev_blank = idx == 0 or not lines[idx - 1].strip()
            next_blank = idx == len(lines) - 1 or not lines[idx + 1].strip()
            if prev_blank and next_blank:
                removed_page_nums += 1
                continue
        kept_lines.append(line)

    return "\n".join(kept_lines), removed_headers, removed_page_nums


def normalize_pdf_text(
    text: str, page_texts: Optional[List[str]] = None
) -> Tuple[str, Dict[str, Any]]:
    """
    Applies Unicode normalization, de-hyphenation across line wraps, repeated header/footer
    removal, page-number removal, and whitespace normalization for PDFs.
    """
    unicode_clean = normalize_unicode(text)

    # Rejoin hyphenated words split across lines (e.g. "develop-\nment")
    hyphen_fixes = len(_HYPHEN_WRAP_RE.findall(unicode_clean))
    dehyphenated = _HYPHEN_WRAP_RE.sub(r"\1\2", unicode_clean)

    # Detect repeated headers/footers across pages if per-page texts provided
    normalized_pages = [normalize_unicode(pt) for pt in page_texts] if page_texts else []
    repeated_edges = _detect_repeated_headers_footers(normalized_pages)

    stripped_text, removed_headers, removed_page_nums = _strip_page_artifacts(
        dehyphenated, repeated_edges
    )

    final_text = normalize_whitespace(stripped_text, unwrap_broken_lines=True)

    stats = {
        "hyphenations_joined": hyphen_fixes,
        "repeated_headers_removed": removed_headers,
        "page_numbers_removed": removed_page_nums,
    }
    return final_text, stats


def normalize_docx_text(text: str) -> Tuple[str, Dict[str, Any]]:
    """
    Applies Unicode normalization and whitespace/bullet/table normalization for DOCX files.
    Preserves pipe-delimited table rows and explicit paragraph boundaries.
    """
    unicode_clean = normalize_unicode(text)

    # Normalize spacing around table cell pipes cleanly while avoiding wrapping across table rows
    lines: List[str] = []
    for raw_line in unicode_clean.splitlines():
        if "|" in raw_line:
            cells = [re.sub(r"[ ]{2,}", " ", c.strip()) for c in raw_line.split("|")]
            lines.append(" | ".join(c for c in cells if c))
        else:
            lines.append(raw_line)

    joined = "\n".join(lines)
    final_text = normalize_whitespace(joined, unwrap_broken_lines=True)
    return final_text, {"table_rows_normalized": sum(1 for ln in lines if " | " in ln)}


def normalize_resume_text(
    raw_text: str,
    doc_type: DocType = "pdf",
    page_texts: Optional[List[str]] = None,
    pages_metadata: Optional[List[Dict[str, Any]]] = None,
) -> NormalizedDocument:
    """
    Main normalization entrypoint. Preserves `original_text` untouched and returns a
    `NormalizedDocument` ready for section segmentation and parsing.
    """
    t0 = time.perf_counter()
    original = raw_text or ""

    if doc_type == "docx":
        norm_text, doc_stats = normalize_docx_text(original)
    elif doc_type in ("pdf", "image"):
        norm_text, doc_stats = normalize_pdf_text(original, page_texts=page_texts)
    else:
        norm_text = normalize_whitespace(normalize_unicode(original), unwrap_broken_lines=True)
        doc_stats = {}

    normalized_pages: List[Dict[str, Any]] = []
    if pages_metadata:
        for p in pages_metadata:
            p_orig = p.get("text", "")
            p_norm, _ = normalize_pdf_text(p_orig) if doc_type == "pdf" else normalize_docx_text(p_orig)
            normalized_pages.append({
                "page_number": p.get("page_number"),
                "original_text": p_orig,
                "normalized_text": p_norm,
                "method": p.get("method", "native"),
                "ocr_confidence": p.get("ocr_confidence"),
                "is_scanned": p.get("is_scanned", False),
            })

    latency_ms = round((time.perf_counter() - t0) * 1000, 3)
    stats = {
        **doc_stats,
        "original_length": len(original),
        "normalized_length": len(norm_text),
        "latency_ms": latency_ms,
    }

    return NormalizedDocument(
        original_text=original,
        normalized_text=norm_text,
        doc_type=doc_type,
        pages=normalized_pages,
        stats=stats,
    )
