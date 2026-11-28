import time
import pytest
import fitz  # PyMuPDF

# 1. Ensure the import matches your actual source path:
# Use 'src.extractors.pdf_extractor' (or 'src.parsers.pdf_extractor' if you renamed the folder)
from src.extractors.pdf_extractor import extract_pdf_data


@pytest.fixture
def sample_pdf_bytes() -> bytes:
    """Generates a valid single-page PDF in memory matching test assertions."""
    doc = fitz.open()
    page = doc.new_page()

    # Insert candidate text
    page.insert_text(
        fitz.Point(72, 72),
        "Jane Doe\njane.doe@example.com\nSenior Software Engineer",
        fontsize=12,
    )

    # Insert an embedded link annotation
    link_rect = fitz.Rect(72, 120, 250, 140)
    page.insert_link({
        "kind": fitz.LINK_URI,
        "from": link_rect,
        "uri": "https://linkedin.com/in/janedoe",
    })

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_pdf_extraction_speed_under_50ms(sample_pdf_bytes: bytes):
    """
    Verifies that PyMuPDF extraction completes within an acceptable benchmark threshold.
    Includes a warm-up pass to eliminate initial dynamic C-library loading overhead.
    """
    # Warm-up run
    _ = extract_pdf_data(sample_pdf_bytes, "warmup.pdf")

    # Timed benchmark run
    start = time.perf_counter()
    data = extract_pdf_data(sample_pdf_bytes, "test_resume.pdf")
    duration_ms = (time.perf_counter() - start) * 1000

    # Assertions
    # If running in shared CI/Docker, consider relaxing the bound (e.g. 100.0ms)
    assert duration_ms < 50.0, f"Extraction was too slow: {duration_ms:.2f}ms"
    assert "Jane Doe" in data["text"]
    assert "jane.doe@example.com" in data["text"]
    assert "https://linkedin.com/in/janedoe" in data["text"]
    assert data["is_scanned"] is False
    assert data["page_count"] == 1
    assert data["file_name"] == "test_resume.pdf"


def test_multi_page_pdf_with_scanned_page_detection():
    """Verifies that a multi-page PDF identifies individual scanned/raster pages."""
    doc = fitz.open()

    # Page 0: Digital text
    page1 = doc.new_page()
    page1.insert_text(
        fitz.Point(72, 72),
        "Alex Mercer\nBackend Cloud Engineer\nExtensive experience with distributed systems and Kubernetes.",
        fontsize=12,
    )

    # Page 1: Raster/image scan simulation (empty or minimal text under threshold)
    page2 = doc.new_page()
    # Insert tiny dot text to simulate low-density scan artifact
    page2.insert_text(fitz.Point(72, 72), ".", fontsize=6)

    pdf_bytes = doc.tobytes()
    doc.close()

    data = extract_pdf_data(pdf_bytes, "mixed_resume.pdf")

    assert data["page_count"] == 2
    assert 1 in data["scanned_pages"]
    assert 0 not in data["scanned_pages"]
    # Document as a whole is not marked fully scanned because Page 0 has full text
    assert data["is_scanned"] is False
    assert "Alex Mercer" in data["text"]


def test_completely_scanned_pdf_detection():
    """Verifies that an entirely empty or raster PDF is marked as is_scanned=True."""
    doc = fitz.open()
    page = doc.new_page()
    # Blank page without digital text
    pdf_bytes = doc.tobytes()
    doc.close()

    data = extract_pdf_data(pdf_bytes, "scanned_doc.pdf")

    assert data["page_count"] == 1
    assert data["is_scanned"] is True
    assert data["scanned_pages"] == [0]
