"""
src/extractors/image_extractor.py
High-precision image-based resume text extraction using Tesseract OCR (pytesseract)
and Pillow (PIL) preprocessing. Supports standalone image resumes (.png, .jpg, .jpeg,
.webp, .tiff, .bmp) with automatic Tesseract path discovery, contrast optimization,
and standard document extraction metadata.

Flow Role:
    Used in two places:
      1. Direct image uploads via orchestrator.extract_document_data() -> extract_image_data()
      2. Scanned PDF page fallback via pdf_extractor._extract_page_text_and_status()
    Next -> Cleaned OCR text + confidence flows to text_normalizer.normalize_resume_text()
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Optional, Set, Union

try:
    from PIL import Image, ImageEnhance, ImageFilter
    PILLOW_AVAILABLE = True
except ImportError:
    Image = None  # type: ignore
    PILLOW_AVAILABLE = False

try:
    import pytesseract
    PYTESSERACT_AVAILABLE = True
except ImportError:
    pytesseract = None  # type: ignore
    PYTESSERACT_AVAILABLE = False

logger = logging.getLogger(__name__)

# Standard binary lookup paths on Windows, Linux, and macOS
# =========================================================================
# SECTION 1: Tesseract Binary Discovery & Environment Readiness
# =========================================================================
_COMMON_TESSERACT_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    "/usr/bin/tesseract",
    "/usr/local/bin/tesseract",
    "/opt/homebrew/bin/tesseract",
]

SUPPORTED_IMAGE_EXTENSIONS: Set[str] = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".tiff",
    ".tif",
    ".bmp",
}


def find_tesseract_binary() -> Optional[str]:
    """
    Locates the Tesseract executable path via:
    1. TESSERACT_CMD environment variable
    2. System PATH (shutil.which)
    3. Common operating-system installation directories
    """
    env_path = os.getenv("TESSERACT_CMD")
    if env_path and os.path.isfile(env_path):
        return env_path

    which_path = shutil.which("tesseract")
    if which_path:
        return which_path

    for candidate in _COMMON_TESSERACT_PATHS:
        if candidate and os.path.isfile(candidate):
            return candidate

    return None


def configure_tesseract() -> bool:
    """Configures pytesseract with discovered executable path if available."""
    if not PYTESSERACT_AVAILABLE or pytesseract is None:
        return False

    tess_path = find_tesseract_binary()
    if tess_path:
        pytesseract.pytesseract.tesseract_cmd = tess_path
        return True
    return False


def is_tesseract_available() -> bool:
    """Checks whether both pytesseract and the underlying Tesseract binary are ready."""
    if not PYTESSERACT_AVAILABLE or pytesseract is None:
        return False
    configured = configure_tesseract()
    if not configured:
        return False

    # Check execution capability
    try:
        ver = pytesseract.get_tesseract_version()
        return bool(ver)
    except Exception:
        return False


# =========================================================================
# SECTION 2: Image Preprocessing (Grayscale, Upsampling, Contrast) & OCR
# Next -> Output dict flows into text_normalizer.normalize_resume_text(doc_type="image").
# =========================================================================
def preprocess_image_for_ocr(image: Any) -> Any:
    """
    Applies image preprocessing to optimize OCR precision:
    - Normalizes color channels (converting CMYK/RGBA to Grayscale L)
    - Upsamples low-resolution images (< 1500px width/height)
    - Applies subtle contrast enhancement to sharpen text glyphs
    """
    if image is None:
        return None

    # Convert to grayscale
    if image.mode != "L":
        image = image.convert("L")

    # Upsample small images to ensure character height is sufficient for OCR
    w, h = image.size
    min_dimension = 1500
    if max(w, h) < min_dimension and max(w, h) > 0:
        scale_factor = min_dimension / float(max(w, h))
        new_w = int(w * scale_factor)
        new_h = int(h * scale_factor)
        # Use Resampling.LANCZOS if available, else fallback
        resample_filter = getattr(Image, "Resampling", Image).LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
        image = image.resize((new_w, new_h), resample=resample_filter)

    # Mild contrast boost to distinguish faint fonts
    try:
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(1.4)
    except Exception:
        pass

    return image


def _compute_tesseract_confidence(image: Any, custom_config: str) -> Optional[float]:
    """
    Extracts word-level Tesseract confidence scores when available.
    Returns mean confidence normalized to 0.0-1.0, or None if unavailable.
    """
    if not PYTESSERACT_AVAILABLE or pytesseract is None or not find_tesseract_binary():
        return None
    try:
        Output = getattr(pytesseract, "Output", None)
        if Output is None or not hasattr(pytesseract, "image_to_data"):
            return None
        data = pytesseract.image_to_data(image, config=custom_config, output_type=Output.DICT)
        if not isinstance(data, dict):
            return None
        confs = []
        for c, txt in zip(data.get("conf", []), data.get("text", [])):
            if not str(txt or "").strip():
                continue
            try:
                c_val = float(c)
                if c_val >= 0:
                    confs.append(c_val)
            except (TypeError, ValueError):
                continue
        if not confs:
            return None
        return round(sum(confs) / (len(confs) * 100.0), 3)
    except Exception:
        return None


def extract_text_with_confidence(
    file_path_or_bytes: Union[str, Path, bytes],
    preprocess: bool = True,
    psm: int = 3,
) -> Tuple[str, Optional[float]]:
    """
    Performs OCR on an image file or raw image bytes using Tesseract and returns
    (cleaned_text, mean_confidence_0_to_1).
    """
    if not PILLOW_AVAILABLE or Image is None:
        raise RuntimeError("Pillow is required for image extraction. Please install 'pillow'.")

    if not PYTESSERACT_AVAILABLE or pytesseract is None:
        raise RuntimeError(
            "pytesseract is required for image OCR. Please install 'pytesseract'."
        )

    configure_tesseract()

    try:
        if isinstance(file_path_or_bytes, bytes):
            image = Image.open(io.BytesIO(file_path_or_bytes))
        else:
            image = Image.open(str(file_path_or_bytes))
    except Exception as img_err:
        raise ValueError(f"Failed to load image for OCR: {img_err}") from img_err

    if preprocess:
        image = preprocess_image_for_ocr(image)

    custom_config = f"--psm {psm} --oem 3"
    try:
        raw_text = pytesseract.image_to_string(image, config=custom_config)
    except Exception as ocr_err:
        tess_bin = find_tesseract_binary()
        if not tess_bin:
            raise RuntimeError(
                "Tesseract OCR executable was not found. Please install Tesseract "
                "(e.g., 'winget install UB-Mannheim.TesseractOCR' on Windows or "
                "'sudo apt install tesseract-ocr' on Linux) or configure TESSERACT_CMD."
            ) from ocr_err
        raise RuntimeError(f"Tesseract OCR extraction failed: {ocr_err}") from ocr_err

    confidence = _compute_tesseract_confidence(image, custom_config)

    # Clean text artifacts
    cleaned_text = re.sub(r"\(cid:\d+\)", "•", raw_text)
    cleaned_text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", cleaned_text)
    return cleaned_text.strip(), confidence


def extract_text_from_image(
    file_path_or_bytes: Union[str, Path, bytes],
    preprocess: bool = True,
    psm: int = 3,
) -> str:
    """
    Performs OCR on an image file or raw image bytes using Tesseract.
    Returns:
        Cleaned, extracted text string.
    """
    text, _ = extract_text_with_confidence(file_path_or_bytes, preprocess=preprocess, psm=psm)
    return text


def extract_image_data(
    file_path_or_bytes: Union[str, Path, bytes], filename: str
) -> Dict[str, Any]:
    """
    High-level extractor for resume image files (.png, .jpg, .jpeg, etc.).
    Produces document metadata structure compatible with extract_pdf_data and extract_docx_data.
    """
    if isinstance(file_path_or_bytes, bytes):
        data_bytes = file_path_or_bytes
    elif isinstance(file_path_or_bytes, (str, Path)) and os.path.exists(str(file_path_or_bytes)):
        with open(file_path_or_bytes, "rb") as f:
            data_bytes = f.read()
    else:
        data_bytes = bytes(file_path_or_bytes)

    extracted_text = extract_text_from_image(data_bytes, preprocess=True)
    ocr_confidence: Optional[float] = None
    if PILLOW_AVAILABLE and Image is not None and find_tesseract_binary():
        try:
            img_obj = Image.open(io.BytesIO(data_bytes))
            img_obj = preprocess_image_for_ocr(img_obj)
            ocr_confidence = _compute_tesseract_confidence(img_obj, "--psm 3 --oem 3")
        except Exception:
            ocr_confidence = None

    hyperlinks: Set[str] = set(re.findall(r"https?://[^\s,;)\]>\"']+", extracted_text))
    has_readable = bool(extracted_text.strip())

    return {
        "text": extracted_text,
        "page_count": 1,
        "page_texts": [extracted_text] if has_readable else [],
        "pages": [
            {
                "page_number": 1,
                "text": extracted_text,
                "method": "ocr_tesseract" if has_readable else "failed",
                "ocr_confidence": ocr_confidence,
                "is_scanned": True,
            }
        ],
        "hyperlinks": hyperlinks,
        "scanned_pages": [] if has_readable else [0],
        "unresolved_ocr_pages": [] if has_readable else [1],
        "ocr_applied": True,
        "ocr_applied_pages": [0] if has_readable else [],
        "ocr_confidence": ocr_confidence,
        "is_scanned": True,
        "file_name": filename,
        "file_hash": hashlib.sha256(data_bytes).hexdigest(),
        "file_size": len(data_bytes),
        "ocr_engine": "tesseract",
    }
