"""
tests/test_image_extractor.py
Unit tests for Tesseract OCR image extraction, preprocessing,
binary resolution, and orchestrator image format routing.
"""

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from src.extractors.image_extractor import (
    SUPPORTED_IMAGE_EXTENSIONS,
    extract_image_data,
    extract_text_from_image,
    find_tesseract_binary,
    preprocess_image_for_ocr,
)
from src.orchestrator import ProcessingMode, ResumeParserOrchestrator


def _create_dummy_image(width: int = 400, height: int = 300, color: str = "white") -> bytes:
    """Creates an in-memory PNG image bytes buffer for testing."""
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_supported_image_extensions():
    assert ".png" in SUPPORTED_IMAGE_EXTENSIONS
    assert ".jpg" in SUPPORTED_IMAGE_EXTENSIONS
    assert ".jpeg" in SUPPORTED_IMAGE_EXTENSIONS
    assert ".webp" in SUPPORTED_IMAGE_EXTENSIONS
    assert ".tiff" in SUPPORTED_IMAGE_EXTENSIONS
    assert ".bmp" in SUPPORTED_IMAGE_EXTENSIONS


def test_find_tesseract_binary_env_var(monkeypatch, tmp_path):
    mock_tess = tmp_path / "mock_tesseract.exe"
    mock_tess.write_text("binary")
    monkeypatch.setenv("TESSERACT_CMD", str(mock_tess))

    found = find_tesseract_binary()
    assert found == str(mock_tess)


def test_preprocess_image_for_ocr():
    img = Image.new("RGB", (200, 150), color="blue")
    processed = preprocess_image_for_ocr(img)

    assert processed is not None
    assert processed.mode == "L"
    # Low-res image should be upsampled to >= 1500px on the longest edge
    assert max(processed.size) >= 1500


@patch("src.extractors.image_extractor.pytesseract.image_to_string")
@patch("src.extractors.image_extractor.find_tesseract_binary")
def test_extract_text_from_image_mocked(mock_find, mock_ocr):
    mock_find.return_value = "/usr/bin/tesseract"
    sample_text = (
        "Devansh Rao\n"
        "candidate.sample@example.com | +91 9000000001\n"
        "Skills: Python, PyTorch, React, Docker\n"
    )
    mock_ocr.return_value = sample_text

    img_bytes = _create_dummy_image(800, 600)
    result = extract_text_from_image(img_bytes)

    assert "Devansh Rao" in result
    assert "+91 9000000001" in result
    assert "Python" in result


@patch("src.extractors.image_extractor.extract_text_from_image")
def test_extract_image_data_structure(mock_extract):
    mock_extract.return_value = "Sample Resume Text via OCR\nhttps://linkedin.com/in/sample"
    img_bytes = _create_dummy_image()

    data = extract_image_data(img_bytes, "scanned_resume.jpg")

    assert data["file_name"] == "scanned_resume.jpg"
    assert data["page_count"] == 1
    assert data["is_scanned"] is True
    assert data["ocr_applied"] is True
    assert data["ocr_engine"] == "tesseract"
    assert "https://linkedin.com/in/sample" in data["hyperlinks"]
    assert "Sample Resume Text" in data["text"]


@patch("src.orchestrator.extract_image_data")
def test_orchestrator_routes_image_files(mock_img_extract):
    mock_img_extract.return_value = {
        "text": "Extracted image resume",
        "page_count": 1,
        "hyperlinks": set(),
        "scanned_pages": [],
        "ocr_applied": True,
        "is_scanned": True,
        "file_name": "resume_photo.png",
        "file_hash": "dummyhash",
        "file_size": 1234,
        "ocr_engine": "tesseract",
    }

    orchestrator = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    dummy_bytes = _create_dummy_image()
    doc_data = orchestrator.extract_document_data(dummy_bytes, "resume_photo.png")

    assert doc_data["file_name"] == "resume_photo.png"
    assert doc_data["text"] == "Extracted image resume"
    assert doc_data["ocr_applied"] is True
    mock_img_extract.assert_called_once()
