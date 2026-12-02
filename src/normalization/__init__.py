"""
src/normalization/__init__.py
Dedicated text normalization package preserving raw, normalized, and section-level text.
"""

from src.normalization.data_normalizer import normalize_resume_data
from src.normalization.text_normalizer import (
    NormalizedDocument,
    normalize_docx_text,
    normalize_pdf_text,
    normalize_resume_text,
    normalize_unicode,
    normalize_whitespace,
)

__all__ = [
    "NormalizedDocument",
    "normalize_unicode",
    "normalize_whitespace",
    "normalize_pdf_text",
    "normalize_docx_text",
    "normalize_resume_text",
    "normalize_resume_data",
]
