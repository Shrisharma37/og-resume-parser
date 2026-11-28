"""
tests/test_schema_migration.py
Unit tests verifying schema versioning, CanonicalResume domain models,
bidirectional LegacyResumeAdapter conversions, and mongomock database operations.
"""

from typing import Any, Dict
import mongomock
import pytest
from pydantic import ValidationError

from src.adapters.legacy_resume_adapter import LegacyResumeAdapter, _parse_grade
from src.database import MongoDBClient
from src.domain_models import CanonicalResume, Contact, Grade, Profile as CanonicalProfile, Skill
from src.schemas import (
    CURRENT_SCHEMA_VERSION,
    EducationItem,
    Experience,
    Metadata,
    Profile,
    Project,
    ResumeOutput,
    TechnicalSkills,
)


@pytest.fixture
def sample_legacy_resume() -> ResumeOutput:
    """Provides a fully populated legacy ResumeOutput instance."""
    return ResumeOutput(
        profile=Profile(
            full_name="Alex Mercer",
            email="alex.mercer@example.com",
            phone="+1-555-0199",
            location="San Francisco, CA",
            linkedin_url="https://linkedin.com/in/alexmercer",
            github_url="https://github.com/alexmercer",
            portfolio_url="https://alexmercer.dev",
            summary="Experienced cloud and full-stack software engineer.",
        ),
        education=[
            EducationItem(
                institution="State University",
                degree="Bachelor of Technology in Computer Science",
                field_of_study="Computer Science",
                start_date="2018",
                end_date="2022",
                grade_or_gpa="8.5/10",
            ),
            EducationItem(
                institution="High School",
                degree="Higher Secondary Class XII",
                field_of_study=None,
                start_date="2016",
                end_date="2018",
                grade_or_gpa="85%",
            ),
            EducationItem(
                institution="Online Academy",
                degree="Self-Paced Learning",
                field_of_study=None,
                start_date="2022",
                end_date="2023",
                grade_or_gpa=None,
            ),
        ],
        technical_skills=TechnicalSkills(
            technologies=["Python", "Django", "PostgreSQL", "Docker", "UncategorizedToolXYZ"]
        ),
        projects=[
            Project(
                title="Airlines Reservation Platform",
                role="Lead Developer",
                description="Distributed booking service with FastAPI and Redis.",
                technologies=["FastAPI", "Redis", "Celery"],
                link="https://github.com/alexmercer/airlines",
            )
        ],
        experience=[
            Experience(
                company="Acme Corporation",
                role="Backend Engineer",
                experience_type="contract",
                start_date="2022-06",
                end_date="Present",
                description="Designed high-throughput data processing microservices.",
                technologies=["Go", "Kubernetes", "Kafka"],
            )
        ],
        certifications=["AWS Certified Solutions Architect"],
        achievements=["National Coding Champion 2021"],
        metadata=Metadata(
            parser_version="2.0",
            status="completed",
            created_at="2026-11-28T10:00:00Z",
            parsed_at="2026-11-28T10:00:00Z",
            file_name="alex_resume.pdf",
            file_hash="mock_hash_alex_123",
            file_size_bytes=4096,
            ai_called_for_projects_or_experience=False,
            ai_used=False,
            is_scanned_pdf=False,
        ),
    )


def test_legacy_converts_to_canonical_and_enforces_schema_version(sample_legacy_resume):
    """Verifies that ResumeOutput cleanly converts to CanonicalResume with schema_version='2.0'."""
    canonical = LegacyResumeAdapter.to_canonical(sample_legacy_resume)

    assert isinstance(canonical, CanonicalResume)
    assert canonical.profile.full_name == "Alex Mercer"
    assert str(canonical.profile.contact.email) == "alex.mercer@example.com"
    assert canonical.profile.contact.phone_raw == "+1-555-0199"
    assert canonical.profile.contact.location == "San Francisco, CA"
    assert str(canonical.profile.contact.linkedin_url) == "https://linkedin.com/in/alexmercer"
    assert canonical.metadata.get("schema_version") == CURRENT_SCHEMA_VERSION


def test_cgpa_with_scale_inference():
    """Verifies that '8.5/10' with CGPA context parses as value=8.5, scale=10.0, kind='cgpa'."""
    grade = _parse_grade("8.5/10", context="CGPA B.Tech Computer Science")
    assert grade is not None
    assert grade.raw == "8.5/10"
    assert grade.value == 8.5
    assert grade.scale == 10.0
    assert grade.kind == "cgpa"


def test_percentage_grade_inference():
    """Verifies that '85%' parses as value=85.0, scale=100.0, kind='percentage'."""
    grade = _parse_grade("85%")
    assert grade is not None
    assert grade.raw == "85%"
    assert grade.value == 85.0
    assert grade.scale == 100.0
    assert grade.kind == "percentage"


def test_missing_grade_remains_none():
    """Verifies that empty, whitespace, or None grade string returns None."""
    assert _parse_grade(None) is None
    assert _parse_grade("") is None
    assert _parse_grade("   ") is None


def test_skills_mapping_preserves_canonical_names_and_categorizes():
    """Verifies global technical skills map into Skill models with preserved canonical names."""
    legacy = ResumeOutput(
        profile=Profile(full_name="Coder"),
        education=[],
        technical_skills=TechnicalSkills(technologies=["Python", "Django", "UnknownTool123"]),
        projects=[],
        experience=[],
        certifications=[],
        achievements=[],
        metadata=Metadata(
            created_at="now", parsed_at="now", file_name="f.pdf", file_hash="h1", file_size_bytes=100
        ),
    )
    canonical = LegacyResumeAdapter.to_canonical(legacy)
    skill_names = [s.canonical_name for s in canonical.skills]
    assert skill_names == ["Python", "Django", "UnknownTool123"]

    # Verify categories
    py_skill = next(s for s in canonical.skills if s.canonical_name == "Python")
    django_skill = next(s for s in canonical.skills if s.canonical_name == "Django")
    unknown_skill = next(s for s in canonical.skills if s.canonical_name == "UnknownTool123")

    assert py_skill.category == "languages"
    assert django_skill.category == "frameworks_libraries"
    assert unknown_skill.category == "other"


def test_local_technologies_are_not_merged_into_global_skills(sample_legacy_resume):
    """
    Verifies item-level experience and project technologies remain strictly isolated
    and are not leaked into the global skills list.
    """
    canonical = LegacyResumeAdapter.to_canonical(sample_legacy_resume)

    global_skill_names = {s.canonical_name for s in canonical.skills}
    # Global skills in fixture: Python, Django, PostgreSQL, Docker, UncategorizedToolXYZ
    assert "FastAPI" not in global_skill_names
    assert "Redis" not in global_skill_names
    assert "Go" not in global_skill_names
    assert "Kafka" not in global_skill_names

    # But item-level lists retain their specific tools
    assert canonical.projects[0].technologies == ["FastAPI", "Redis", "Celery"]
    assert canonical.experience[0].technologies == ["Go", "Kubernetes", "Kafka"]


def test_experience_type_defaults_to_full_time_only_when_absent():
    """Verifies experience_type preserves existing types (contract) and defaults only when empty."""
    legacy = ResumeOutput(
        profile=Profile(full_name="Tester"),
        education=[],
        technical_skills=TechnicalSkills(),
        projects=[],
        experience=[
            Experience(company="Co A", role="Dev", experience_type="internship"),
            Experience(company="Co B", role="Dev", experience_type=None),
        ],
        certifications=[],
        achievements=[],
        metadata=Metadata(
            created_at="now", parsed_at="now", file_name="f.pdf", file_hash="h2", file_size_bytes=100
        ),
    )
    canonical = LegacyResumeAdapter.to_canonical(legacy)
    assert canonical.experience[0].experience_type == "internship"
    assert canonical.experience[1].experience_type == "full_time"


def test_round_trip_conversion_preserves_data(sample_legacy_resume):
    """Verifies that converting legacy -> canonical -> legacy preserves all core fields without data loss."""
    canonical = LegacyResumeAdapter.to_canonical(sample_legacy_resume)
    restored_legacy = LegacyResumeAdapter.to_legacy(canonical)

    assert restored_legacy.profile.full_name == sample_legacy_resume.profile.full_name
    assert restored_legacy.profile.email == sample_legacy_resume.profile.email
    assert restored_legacy.profile.phone == sample_legacy_resume.profile.phone
    assert restored_legacy.profile.location == sample_legacy_resume.profile.location
    assert restored_legacy.profile.linkedin_url == sample_legacy_resume.profile.linkedin_url
    assert restored_legacy.profile.github_url == sample_legacy_resume.profile.github_url
    assert restored_legacy.profile.portfolio_url == sample_legacy_resume.profile.portfolio_url
    assert restored_legacy.profile.summary == sample_legacy_resume.profile.summary

    assert len(restored_legacy.education) == len(sample_legacy_resume.education)
    assert restored_legacy.education[0].grade_or_gpa == sample_legacy_resume.education[0].grade_or_gpa
    assert restored_legacy.education[1].grade_or_gpa == sample_legacy_resume.education[1].grade_or_gpa

    assert (
        restored_legacy.technical_skills.technologies
        == sample_legacy_resume.technical_skills.technologies
    )
    assert restored_legacy.projects[0].technologies == sample_legacy_resume.projects[0].technologies
    assert (
        restored_legacy.experience[0].technologies
        == sample_legacy_resume.experience[0].technologies
    )
    assert restored_legacy.metadata.schema_version == CURRENT_SCHEMA_VERSION


def test_database_loads_legacy_document_without_schema_version():
    """
    Verifies that older MongoDB documents stored without schema_version
    remain readable by both get_legacy_resume and get_canonical_resume.
    """
    client = MongoDBClient(uri="mongodb://localhost:27017")
    mock_db = mongomock.MongoClient()["test_db"]
    client._client = mock_db

    # Insert raw MongoDB document simulating v1 format without schema_version
    v1_raw_doc = {
        "profile": {"full_name": "Old Candidate", "email": "old@example.com"},
        "education": [{"institution": "Old Univ", "degree": "B.Sc", "grade_or_gpa": "3.5/4.0"}],
        "technical_skills": {"technologies": ["C++", "Java"]},
        "projects": [],
        "experience": [],
        "certifications": [],
        "achievements": [],
        "metadata": {
            "created_at": "2026-01-01T00:00:00Z",
            "parsed_at": "2026-01-01T00:00:00Z",
            "file_name": "old_resume.pdf",
            "file_hash": "legacy_hash_999",
            "file_size_bytes": 1000,
            "ai_called_for_projects_or_experience": False,
            # Notice: schema_version is deliberately absent
        },
    }
    insert_res = client.collection.insert_one(v1_raw_doc)
    doc_id = str(insert_res.inserted_id)

    # 1. Read as legacy representation
    legacy_loaded = client.get_legacy_resume(doc_id)
    assert legacy_loaded is not None
    assert legacy_loaded.profile.full_name == "Old Candidate"
    assert legacy_loaded.metadata.schema_version == CURRENT_SCHEMA_VERSION

    # 2. Read as canonical representation
    canonical_loaded = client.get_canonical_resume(doc_id)
    assert canonical_loaded is not None
    assert canonical_loaded.profile.full_name == "Old Candidate"
    assert str(canonical_loaded.profile.contact.email) == "old@example.com"
    assert canonical_loaded.education[0].grade is not None
    assert canonical_loaded.education[0].grade.value == 3.5
    assert canonical_loaded.education[0].grade.scale == 4.0


def test_database_upload_validates_against_resume_output_and_sets_version(sample_legacy_resume):
    """
    Verifies upload_resume still strictly validates against ResumeOutput and
    ensures schema_version='2.0' is persisted.
    """
    client = MongoDBClient(uri="mongodb://localhost:27017")
    mock_db = mongomock.MongoClient()["test_db"]
    client._client = mock_db

    # Valid upload succeeds and persists schema_version
    res = client.upload_resume(sample_legacy_resume)
    assert res["success"] is True

    persisted = client.get_resume(res["document_id"])
    assert persisted is not None
    assert persisted["metadata"]["schema_version"] == CURRENT_SCHEMA_VERSION

    # Invalid document raises ValidationError
    with pytest.raises(ValidationError):
        client.upload_resume({"invalid_payload": True})


def test_smoke_mongomock_full_pipeline(sample_legacy_resume):
    """
    Smoke test using mongomock verifying upload, get_legacy_resume,
    get_canonical_resume, and query by hash.
    """
    client = MongoDBClient(uri="mongodb://localhost:27017")
    mock_db = mongomock.MongoClient()["smoke_db"]
    client._client = mock_db

    upload_info = client.upload_resume(sample_legacy_resume)
    doc_id = upload_info["document_id"]
    file_hash = upload_info["file_hash"]

    # Query by ID
    leg_by_id = client.get_legacy_resume(doc_id)
    can_by_id = client.get_canonical_resume(doc_id)
    assert leg_by_id is not None
    assert can_by_id is not None
    assert leg_by_id.profile.full_name == "Alex Mercer"
    assert can_by_id.profile.full_name == "Alex Mercer"

    # Query by hash
    leg_by_hash = client.get_legacy_resume(file_hash)
    can_by_hash = client.get_canonical_resume(file_hash)
    assert leg_by_hash is not None
    assert can_by_hash is not None
    assert leg_by_hash.profile.email == "alex.mercer@example.com"
    assert str(can_by_hash.profile.contact.email) == "alex.mercer@example.com"

    # Non-existent query returns None safely without raising or leaking
    assert client.get_legacy_resume("non_existent_id") is None
    assert client.get_canonical_resume("non_existent_id") is None
