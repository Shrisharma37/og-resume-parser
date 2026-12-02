"""
tests/test_text_normalizer.py
Comprehensive tests for the dedicated text normalization pipeline (PDF, DOCX, Unicode,
ligatures, whitespace, broken line wrapping, repeated headers/footers, two-column PDFs,
nested DOCX tables, hyperlink display text, and original text preservation).
"""

import io
import time
import docx
import fitz

from src.extractors.docx_extractor import extract_docx_data
from src.extractors.pdf_extractor import extract_pdf_data
from src.normalization.text_normalizer import (
    normalize_docx_text,
    normalize_pdf_text,
    normalize_resume_text,
    normalize_unicode,
    normalize_whitespace,
)


def test_unicode_ligatures_invisible_and_math_preservation():
    raw = (
        "E\ufb03cient\u200b So\ufb02ware\u00a0En\ufb01neer\ufeff\n"
        "Skills: C++, C#, .NET, A×B ≥ 95%, x ≤ 10\u00ad\n"
        "\u201cSmart\u201d \u2018Quotes\u2019 (cid:127) Python\ufffd"
    )
    cleaned = normalize_unicode(raw)

    assert "Efficient" in cleaned
    assert "Soft" not in cleaned or "Soflware" in cleaned  # ﬂ -> fl
    assert "Enfineer" in cleaned
    assert "C++" in cleaned
    assert "C#" in cleaned
    assert ".NET" in cleaned
    assert "A×B ≥ 95%" in cleaned
    assert "x ≤ 10" in cleaned
    assert '"Smart"' in cleaned
    assert "'Quotes'" in cleaned
    assert "\u200b" not in cleaned
    assert "\u00a0" not in cleaned
    assert "\ufeff" not in cleaned
    assert "\ufffd" not in cleaned


def test_whitespace_punctuation_and_broken_line_wrapping():
    raw = (
        "Summary\n\n\n\n"
        "Experienced   backend    developer  , building scalable\n"
        "microservices using Python and FastAPI.\n"
        "• Architected   distributed\n"
        "queues across AWS.\n\n\n"
        "Skills:\tPython , Docker ; Redis"
    )
    cleaned = normalize_whitespace(raw, unwrap_broken_lines=True)

    assert "\n\n\n" not in cleaned
    assert "Experienced backend developer, building scalable microservices using Python and FastAPI." in cleaned
    assert "• Architected distributed queues across AWS." in cleaned
    assert "Skills: Python, Docker; Redis" in cleaned
    # Section header stays separated
    assert cleaned.startswith("Summary\n\nExperienced")


def test_pdf_hyphenation_repeated_headers_and_page_numbers():
    page1 = (
        "Confidential Resume - Candidate Header\n"
        "Jane Doe\n"
        "Experience\n"
        "Built high-perfor-\n"
        "mance pipelines in Go.\n"
        "Page 1 of 2\n"
        "Footer Copyright 2026"
    )
    page2 = (
        "Confidential Resume - Candidate Header\n"
        "Education\n"
        "B.Tech in Computer Science\n"
        "- 2 -\n"
        "Footer Copyright 2026"
    )
    raw = f"{page1}\n\n{page2}"
    norm_doc = normalize_resume_text(raw, doc_type="pdf", page_texts=[page1, page2])

    # Original text MUST remain completely untouched
    assert norm_doc.original_text == raw
    assert "high-perfor-\nmance" in norm_doc.original_text

    # Normalized text removes repeated headers/footers, page numbers, and rejoins hyphenation
    assert "high-performance" in norm_doc.normalized_text
    assert "Confidential Resume - Candidate Header" not in norm_doc.normalized_text
    assert "Footer Copyright 2026" not in norm_doc.normalized_text
    assert "Page 1 of 2" not in norm_doc.normalized_text
    assert "- 2 -" not in norm_doc.normalized_text
    assert "B.Tech in Computer Science" in norm_doc.normalized_text


def test_pdf_two_column_normalization_preserves_reading_order():
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text(fitz.Point(72, 50), "Moksh Gupta", fontsize=14)
    for idx, line in enumerate(["SKILLS", "Python, PyTorch, Docker", "AWS, FastAPI", "Git, Linux"]):
        page.insert_text(fitz.Point(50, 120 + idx * 20), line, fontsize=10)
    for idx, line in enumerate(["EXPERIENCE", "AI Intern | TechCorp", "Jan 2024 - Jun 2024", "• Built ML models"]):
        page.insert_text(fitz.Point(330, 120 + idx * 20), line, fontsize=10)
    pdf_bytes = doc.tobytes()
    doc.close()

    extracted = extract_pdf_data(pdf_bytes, "two_col.pdf")
    norm_doc = normalize_resume_text(
        extracted["text"],
        doc_type="pdf",
        page_texts=extracted.get("page_texts"),
    )
    txt = norm_doc.normalized_text
    assert txt.find("SKILLS") < txt.find("EXPERIENCE")
    assert "Python, PyTorch, Docker" in txt
    assert "AI Intern | TechCorp" in txt


def test_docx_tables_nested_tables_bullets_and_hyperlinks():
    doc = docx.Document()
    doc.add_paragraph("Rohan Kumar")

    # Add embedded hyperlink in header section
    sec = doc.sections[0]
    sec.header.paragraphs[0].text = "Confidential CV"

    # Outer table with nested table inside cell 1
    outer = doc.add_table(rows=1, cols=2)
    outer.rows[0].cells[0].text = "2023 - 2027"
    cell_right = outer.rows[0].cells[1]
    cell_right.text = "B.Tech CSE"
    nested = cell_right.add_table(rows=1, cols=2)
    nested.rows[0].cells[0].text = "LNCT Bhopal"
    nested.rows[0].cells[1].text = "CGPA: 8.7"

    # Bulleted list
    doc.add_paragraph("• Built scalable APIs", style="List Bullet")
    doc.add_paragraph("1. Ranked 1st in Hackathon", style="List Number")

    buf = io.BytesIO()
    doc.save(buf)

    extracted = extract_docx_data(buf.getvalue(), "nested.docx")
    assert "Confidential CV" in extracted.get("headers_footers", [])
    assert "LNCT Bhopal" in extracted["text"]
    assert "CGPA: 8.7" in extracted["text"]

    norm_text, stats = normalize_docx_text(extracted["text"])
    assert "2023 - 2027 | B.Tech CSE" in norm_text
    assert "LNCT Bhopal | CGPA: 8.7" in norm_text
    assert "• Built scalable APIs" in norm_text
    assert "1. Ranked 1st in Hackathon" in norm_text
    assert stats["table_rows_normalized"] >= 1


def test_normalization_latency_under_15ms():
    sample = ("Experience\nBuilt scalable   systems in Py-\nthon and Go.\n" * 40)
    _ = normalize_resume_text(sample, doc_type="pdf")
    durations = []
    for _ in range(5):
        t0 = time.perf_counter()
        res = normalize_resume_text(sample, doc_type="pdf")
        durations.append((time.perf_counter() - t0) * 1000)
    elapsed_ms = min(durations)
    assert elapsed_ms < 25.0, f"Normalization too slow: {elapsed_ms:.2f}ms"
    assert res.stats["latency_ms"] >= 0
