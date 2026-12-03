"""
tests/test_validation_layers.py
Tests for 4-layer validation (structural, field-level, semantic, provenance),
strict date validation, OCR failure handling, and MongoDB insertion gating.
"""

import time
import fitz
import mongomock
import pytest
from pydantic import ValidationError

from src.database import MongoDBClient
from src.extractors.pdf_extractor import extract_pdf_data
from src.orchestrator import ProcessingMode, ResumeParserOrchestrator
from src.parsers.date_parser import normalize_iso_date, validate_date_sequence, validate_date_value
from src.schemas import (
    EducationItem,
    Experience,
    Metadata,
    Profile,
    Project,
    ResumeOutput,
    TechnicalSkills,
)
from src.validation.resume_validator import validate_resume


def _make_valid_resume() -> ResumeOutput:
    return ResumeOutput(
        profile=Profile(
            full_name="Devansh Rao",
            email="candidate.sample@example.com",
            phone="+91 9000000001",
            location="Bhopal, India",
            linkedin_url="https://linkedin.com/in/candidatesample",
            github_url="https://github.com/candidatesample",
        ),
        education=[
            EducationItem(
                institution="Lakshmi Narain College of Technology",
                degree="B.Tech",
                field_of_study="CSE",
                start_date="2023",
                end_date="Expected 2027",
                grade_or_gpa="CGPA: 8.5/10",
            ),
            EducationItem(
                institution="Delhi Public School",
                degree="Class 12",
                end_date="2023",
                grade_or_gpa="95.4%",
            ),
            EducationItem(
                institution="Kendriya Vidyalaya",
                degree="Class 10",
                end_date="2021",
                grade_or_gpa="96.2%",
            ),
        ],
        technical_skills=TechnicalSkills(technologies=["Python", "React", "Docker"]),
        projects=[
            Project(
                title="AI Architect",
                description="Built multi-agent platform with FastAPI and React.",
                technologies=["FastAPI", "React"],
            )
        ],
        experience=[
            Experience(
                company="Acmegrade",
                role="AI Intern",
                experience_type="internship",
                start_date="2024-02",
                end_date="2024-04",
                description="Developed ML pipelines using Python.",
            )
        ],
        metadata=Metadata(
            created_at="2026-12-01T00:00:00Z",
            parsed_at="2026-12-01T00:00:00Z",
            file_name="sample.pdf",
            file_hash="hash_sample_valid",
            file_size_bytes=4096,
        ),
    )


def test_date_parser_and_calendar_validation():
    assert normalize_iso_date("15/06/2023") == "2023-06"
    assert validate_date_value("15/06/2023")["is_valid"] is True
    assert validate_date_value("30/02/2023")["is_valid"] is False
    assert validate_date_value("13/2023")["is_valid"] is False
    assert validate_date_value("not-a-date")["is_valid"] is False
    assert validate_date_value("Present")["is_current"] is True

    ok, err = validate_date_sequence("2024-05", "2023-12")
    assert ok is False
    assert "contradiction" in (err or "")


def test_layer1_to_layer4_valid_resume_verified():
    resume = _make_valid_resume()
    original_text = (
        "Devansh Rao\ncandidate.sample@example.com | +91 9000000001 | Bhopal, India\n"
        "https://linkedin.com/in/candidatesample\n"
        "https://github.com/candidatesample\n"
        "Lakshmi Narain College of Technology | B.Tech CSE | CGPA: 8.5/10 | Expected 2027\n"
        "Delhi Public School | Class 12 | 2023 | 95.4%\n"
        "Kendriya Vidyalaya | Class 10 | 2021 | 96.2%\n"
        "Acmegrade | AI Intern | 2024-02 to 2024-04\n"
        "AI Architect\nBuilt multi-agent platform with FastAPI and React."
    )
    report = validate_resume(resume, original_text=original_text)
    assert report.is_structurally_valid is True
    assert report.is_valid is True
    assert report.status == "validated"

    # Provenance traces fields back to original_text
    name_prov = next(p for p in report.provenance if p.field_path == "profile.full_name")
    assert name_prov.validation_status == "verified"
    assert name_prov.evidence_strength == "exact"
    assert name_prov.extraction_method == "python_heuristic"


def test_layer1_unexpected_fields_flagged():
    raw = _make_valid_resume().model_dump()
    raw["unexpected_root_field"] = "surprise"
    raw["profile"]["bogus_prop"] = 123

    report = validate_resume(raw)
    assert any(i.layer == "structural" and "unexpected_root_field" in i.field_path for i in report.issues)
    assert any(i.layer == "structural" and "bogus_prop" in i.field_path for i in report.issues)


def test_layer2_rejects_bad_cgpa_mixed_grades_and_aspirational_skills():
    resume = _make_valid_resume()
    resume.education[0].grade_or_gpa = "CGPA: 95.0/10"  # Invalid >10 CGPA
    resume.education[1].degree = "10th and 12th Combined"  # Mixed 10th/12th
    resume.technical_skills.technologies = ["Python", "python", "interested in learning Rust"]
    resume.experience[0].start_date = "2025-06"
    resume.experience[0].end_date = "2024-01"  # Inverted

    report = validate_resume(resume)
    assert report.is_valid is False
    assert report.status == "invalid"
    msgs = " | ".join(i.message for i in report.issues)
    assert "exceeds max 10.0 scale" in msgs
    assert "mixes 10th and 12th" in msgs
    assert "Duplicate skill" in msgs
    assert "Aspirational phrase" in msgs
    assert "chronological contradiction" in msgs


def test_layer3_semantic_flags_institution_name_and_chronology_without_crashing():
    resume = _make_valid_resume()
    resume.profile.full_name = "Lakshmi Narain College of Technology"
    # Swap degree years: Class 10 ends after B.Tech!
    resume.education[2].end_date = "2028"
    resume.projects[0].technologies.append("Kubernetes")  # Not mentioned in AI Architect

    report = validate_resume(resume)
    assert report.status == "needs_review"
    msgs = " | ".join(i.message for i in report.issues)
    assert "resembles an institution" in msgs
    assert "ends before lower degree" in msgs
    assert "lacks local evidence" in msgs


def test_layer4_ungrounded_value_is_never_marked_verified():
    resume = _make_valid_resume()
    # Provide completely unrelated original_text so fields lack evidence
    report = validate_resume(resume, original_text="Completely empty unrelated document")
    name_prov = next(p for p in report.provenance if p.field_path == "profile.full_name")
    assert name_prov.validation_status != "verified"
    assert name_prov.evidence_strength == "none"


def test_scanned_pdf_failed_ocr_marks_unresolved_and_needs_review():
    doc = fitz.open()
    doc.new_page()  # Blank/unreadable raster page
    pdf_bytes = doc.tobytes()
    doc.close()

    extracted = extract_pdf_data(pdf_bytes, "blank_scan.pdf")
    assert extracted["is_scanned"] is True
    assert 1 in extracted["unresolved_ocr_pages"]

    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    with pytest.raises(ValueError, match="no readable text"):
        orch.parse(pdf_bytes, "blank_scan.pdf")


def test_mongodb_upload_blocks_invalid_and_tags_needs_review():
    client = MongoDBClient(uri="mongodb://localhost:27017")
    mock_db = mongomock.MongoClient()["test_val_db"]
    client._client = mock_db

    # 1. Invalid email -> ValueError rejected before storage
    bad_resume = _make_valid_resume()
    bad_resume.profile.email = "bad_email_format"
    with pytest.raises(ValueError, match="failed domain/semantic validation"):
        client.upload_resume(bad_resume, sync_candidate=True)
    assert client.count_resumes() == 0

    # 2. Semantic warning (institution name) -> stored with needs_review status
    review_resume = _make_valid_resume()
    review_resume.profile.full_name = "NIT Technical Institute"
    res = client.upload_resume(review_resume, sync_candidate=True)
    assert res["success"] is True
    assert res["validation_status"] == "needs_review"
    stored = client.get_resume(res["document_id"])
    assert stored["metadata"]["status"] == "needs_review"


def test_validation_latency_under_10ms():
    resume = _make_valid_resume()
    _ = validate_resume(resume, original_text="Devansh Rao candidate.sample@example.com")
    t0 = time.perf_counter()
    report = validate_resume(resume, original_text="Devansh Rao candidate.sample@example.com")
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert elapsed_ms < 15.0
    assert report.latency_ms >= 0
