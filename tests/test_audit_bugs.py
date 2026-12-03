"""
tests/test_audit_bugs.py
Regression tests verifying the resolution of the six confirmed audit bugs
and parser accuracy edge cases for Niyukti.
"""

import py_compile
from pathlib import Path
import pytest

from src.orchestrator import ProcessingMode, ResumeParserOrchestrator
from src.parsers.date_parser import parse_date_details, parse_date_range
from src.parsers.education_parser import extract_degree_and_field
from src.parsers.heuristic_parser import extract_profile
from src.parsers.section_mapper import split_into_sections
from src.parsers.skills_parser import extract_skills


def test_bug1_streamlit_compiles_without_syntax_error():
    """Bug 1: Streamlit file must compile cleanly without IndentationError or syntax issues."""
    app_path = Path("ui/streamlit_app.py")
    assert app_path.exists()
    compiled = py_compile.compile(str(app_path), doraise=True)
    assert compiled is not None


def test_bug2_skills_not_empty_between_section_mapper_and_orchestrator():
    """
    Bug 2: split_into_sections emits canonical skills and orchestrator must extract
    the skills list properly rather than returning empty.
    """
    raw_resume = (
        "John Doe\njohn@example.com\n\n"
        "Technical Skills\n"
        "Python, Docker, React, PostgreSQL\n\n"
        "Education\n"
        "B.Tech in Computer Science\n"
    )
    sections = split_into_sections(raw_resume)
    assert "skills" in sections or "technical_skills" in sections
    assert sections.get("skills") == "Python, Docker, React, PostgreSQL"
    assert sections.get("technical_skills") == "Python, Docker, React, PostgreSQL"

    orchestrator = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    # Mock text extraction to return raw_resume
    orchestrator.extract_document_data = lambda *args, **kwargs: {
        "text": raw_resume,
        "file_name": "resume.pdf",
        "file_hash": "testhash",
        "file_size": 1024,
        "is_scanned": False,
    }
    result, _ = orchestrator.parse(b"dummy", "resume.pdf", mode=ProcessingMode.LOCAL_FAST)
    skills = result.technical_skills.technologies
    assert "Python" in skills
    assert "Docker" in skills
    assert "React" in skills
    assert "PostgreSQL" in skills


def test_bug3_learning_mention_and_company_name_not_counted_as_skill():
    """
    Bug 3: 'Interested in learning Docker. Worked at Go Corp.' must not return Docker or Go.
    """
    test_text = "Interested in learning Docker. Worked at Go Corp."
    extracted = extract_skills(test_text)
    all_extracted_skills = [s for sublist in extracted.values() for s in sublist]

    assert "Docker" not in all_extracted_skills
    assert "Go" not in all_extracted_skills
    assert len(all_extracted_skills) == 0

    # Ensure actual skill list still extracts correctly
    valid_text = "Skills: Python, Go, Docker, React"
    valid_extracted = extract_skills(valid_text)
    valid_skills = [s for sublist in valid_extracted.values() for s in sublist]
    assert "Python" in valid_skills
    assert "Docker" in valid_skills
    assert "Go" in valid_skills
    assert "React" in valid_skills


def test_bug4_phone_regex_does_not_match_dates_and_grades():
    """
    Bug 4: Academic year ranges and grade batches must never be captured as phone numbers.
    """
    text1 = "B.Tech 2022 - 2026 | CGPA 8.5"
    p1 = extract_profile(text1)
    assert p1.phone is None

    text2 = "Batch 2019-2023 (8.2/10)"
    p2 = extract_profile(text2)
    assert p2.phone is None

    # Real phone numbers must still be captured
    text3 = "Candidate Name\nEmail: candidate@example.com\nPhone: +91 9000000002\nBatch 2020-2024 (8.5/10)"
    p3 = extract_profile(text3)
    assert p3.phone == "+91 9000000002"

    text4 = "Alex Mercer\nContact: (555) 123-4567\nB.Tech 2022 - 2026"
    p4 = extract_profile(text4)
    assert p4.phone == "(555) 123-4567"


def test_bug5_single_date_graduation_context():
    """
    Bug 5: 'Expected graduation: May 2027' must be classified with semantic graduation context.
    """
    text = "Expected graduation: May 2027"
    details = parse_date_details(text)
    assert details["graduation_date"] == "May 2027"
    assert details["is_expected"] is True
    assert details["date_type"] == "expected_graduation"

    # parse_date_range backward compatibility
    start, end = parse_date_range(text)
    assert end == "May 2027"


def test_bug6_pymupdf_present_in_requirements_and_importable():
    """Bug 6: PyMuPDF must be specified in requirements.txt and importable."""
    req_text = Path("requirements.txt").read_text(encoding="utf-8")
    assert "pymupdf" in req_text.lower()

    import fitz
    assert fitz.__version__ is not None


def test_reading_bug_be_degree_does_not_match_word_be():
    """Reading bug: Degree regex must not match the common English word 'be'."""
    degree, field = extract_degree_and_field("Will be graduating soon from LNCT University")
    assert degree is None

    # Valid degree must still match
    degree_valid, field_valid = extract_degree_and_field("Bachelor of Engineering (B.E. in Computer Science)")
    assert degree_valid in ("Bachelor of Engineering", "B.E.")
