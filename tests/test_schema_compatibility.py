"""
Baseline & post-upgrade schema compatibility contract test for ResumeJSONSchema.

Verifies that all top-level keys, nested object structures, field names, and field
types of ResumeJSONSchema remain strictly unchanged, with the ONLY permitted
structural difference being removal of generic `description` fields.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.schemas import (
    EducationItem,
    Experience,
    Metadata,
    Profile,
    Project,
    ResumeJSONSchema,
    ResumeOutput,
    TechnicalSkills,
    to_target_resume_json,
)

# Exact baseline ResumeJSONSchema keys captured in Phase 0
BASELINE_TOP_LEVEL_KEYS = {
    "profile",
    "education",
    "technical_skills",
    "projects",
    "experience",
    "achievements",
    "certifications",
}

BASELINE_NESTED_KEYS = {
    "profile": {"full_name", "summary", "contact", "links"},
    "profile.contact": {"email", "phone", "location"},
    "profile.links": {"github", "linkedin", "portfolio"},
    "education": {"degree", "schooling", "entries"},
    "education.degree": {
        "institution", "Course", "specialization", "start_year", "end_year", "cgpa", "backlogs"
    },
    "education.schooling": {
        "class_10_percentage", "class_12_percentage", "class_10_school",
        "class_12_school", "class_10_year", "class_12_year",
    },
    "education.entries[]": {
        "institution", "degree", "course", "specialization", "start_year",
        "end_year", "graduation_year", "cgpa", "percentage", "backlogs",
    },
    "technical_skills": {"skills", "categories"},
    # Note: "description" is the ONLY field permitted to be removed in Phase 2
    "projects[]": {
        "name", "subtitle", "role", "problem_statement", "technologies",
        "features", "implementation_details", "contributions", "achievements", "url",
    },
    "experience[]": {
        "company", "organization", "role", "employment_type", "start_date",
        "end_date", "responsibilities", "technologies", "achievements",
    },
    "achievements[]": {
        "title", "organization", "position", "score", "year",
        "associated_project", "category", "raw", "source_evidence",
    },
    "certifications[]": {
        "name", "issuing_organization", "issue_date", "year",
        "expiration_date", "credential_id", "credential_url", "skills",
    },
}


def _sample_resume_output() -> ResumeOutput:
    return ResumeOutput(
        profile=Profile(
            full_name="Aarav Sharma",
            email="aarav@example.com",
            phone="+91-9876543210",
            location="Indore, MP",
            github_url="https://github.com/aarav",
            linkedin_url="https://linkedin.com/in/aarav",
            portfolio_url="https://aarav.dev",
            summary="Backend engineer.",
        ),
        education=[
            EducationItem(
                institution="IET DAVV",
                degree="B.Tech",
                field_of_study="Computer Science",
                start_date="2021",
                end_date="2025",
                grade_or_gpa="8.5/10",
            )
        ],
        technical_skills=TechnicalSkills(technologies=["Python", "FastAPI", "MongoDB"]),
        projects=[
            Project(
                title="Attendance System",
                role="Backend Developer",
                technologies=["Python", "MongoDB"],
                features=["QR Code Attendance"],
                achievements=["Deployed for 500 students"],
                url="https://github.com/aarav/attendance",
            )
        ],
        experience=[
            Experience(
                company="Acme Tech",
                role="Backend Intern",
                experience_type="internship",
                start_date="2024-05",
                end_date="2024-08",
                responsibilities=["Built REST APIs with FastAPI"],
                technologies=["Python", "FastAPI"],
            )
        ],
        certifications=["AWS Cloud Practitioner (2024)"],
        achievements=["SIH Finalist (2024)"],
        metadata=Metadata(
            created_at="2026-12-10T00:00:00Z",
            parsed_at="2026-12-10T00:00:00Z",
            file_name="sample.pdf",
            file_hash="abc123",
            file_size_bytes=1024,
        ),
    )


def test_schema_compatibility_contract():
    out = to_target_resume_json(_sample_resume_output())
    assert set(out.keys()) == BASELINE_TOP_LEVEL_KEYS
    assert set(out["profile"].keys()) == BASELINE_NESTED_KEYS["profile"]
    assert set(out["profile"]["contact"].keys()) == BASELINE_NESTED_KEYS["profile.contact"]
    assert set(out["profile"]["links"].keys()) == BASELINE_NESTED_KEYS["profile.links"]
    assert set(out["education"].keys()) == BASELINE_NESTED_KEYS["education"]
    assert set(out["education"]["degree"].keys()) == BASELINE_NESTED_KEYS["education.degree"]
    assert set(out["education"]["schooling"].keys()) == BASELINE_NESTED_KEYS["education.schooling"]
    assert set(out["education"]["entries"][0].keys()) == BASELINE_NESTED_KEYS["education.entries[]"]
    assert set(out["technical_skills"].keys()) == BASELINE_NESTED_KEYS["technical_skills"]

    # After Phase 2 description removal, allowed optional removal is "description"
    assert set(out["projects"][0].keys()) - {"description"} == BASELINE_NESTED_KEYS["projects[]"]
    assert set(out["experience"][0].keys()) - {"description"} == BASELINE_NESTED_KEYS["experience[]"]
    assert set(out["achievements"][0].keys()) - {"description"} == BASELINE_NESTED_KEYS["achievements[]"]
    assert set(out["certifications"][0].keys()) == BASELINE_NESTED_KEYS["certifications[]"]

    validated = ResumeJSONSchema.model_validate(out)
    assert isinstance(validated.technical_skills.skills, list)
    assert isinstance(validated.technical_skills.categories, dict)


if __name__ == "__main__":
    test_schema_compatibility_contract()
    print("SCHEMA COMPATIBILITY TEST PASSED")
