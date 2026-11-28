"""
tests/test_candidate_resolver.py
Unit tests verifying deterministic candidate ID generation, identifier extraction,
and multi-resume profile, skill, and history aggregation.
"""

import pytest

from src.candidate_resolver import (
    build_candidate_from_resume,
    extract_candidate_identifiers,
    generate_candidate_id,
    merge_resume_into_candidate,
)
from src.domain_models import Candidate, CanonicalResume, Contact, Education, Experience, Profile as CanonicalProfile, Skill
from src.schemas import CURRENT_SCHEMA_VERSION, EducationItem, Metadata, Profile, ResumeOutput, TechnicalSkills


def test_deterministic_candidate_id_from_email():
    """Different email casing and surrounding whitespace must yield the exact same candidate ID."""
    id1 = generate_candidate_id({"profile": {"email": "Alex.Mercer@Example.Com "}})
    id2 = generate_candidate_id({"profile": {"email": "alex.mercer@example.com"}})
    id3 = generate_candidate_id({"profile": {"email": "  ALEX.MERCER@EXAMPLE.COM\n"}})

    assert id1 == id2 == id3
    assert id1.startswith("cand_email_")
    assert len(id1) == len("cand_email_") + 16


def test_deterministic_candidate_id_from_phone():
    """When email is missing, phone variations should resolve to the same candidate ID."""
    id1 = generate_candidate_id({"profile": {"phone": "+1 (555) 019-2834"}})
    id2 = generate_candidate_id({"profile": {"phone": "+15550192834"}})
    id3 = generate_candidate_id({"profile": {"phone": "+1-555-019-2834"}})

    assert id1 == id2 == id3
    assert id1.startswith("cand_phone_")


def test_deterministic_candidate_id_from_linkedin():
    """When email and phone are absent, LinkedIn URL variations must yield the same candidate ID."""
    id1 = generate_candidate_id({"profile": {"linkedin_url": "https://www.linkedin.com/in/alex-mercer/"}})
    id2 = generate_candidate_id({"profile": {"linkedin_url": "http://linkedin.com/in/alex-mercer"}})
    id3 = generate_candidate_id({"profile": {"linkedin_url": "https://linkedin.com/in/alex-mercer?ref=jobboard"}})

    assert id1 == id2 == id3
    assert id1.startswith("cand_linkedin_")


def test_candidate_id_priority_hierarchy():
    """Email must take precedence over phone, which takes precedence over LinkedIn."""
    payload_all = {
        "profile": {
            "email": "alex@example.com",
            "phone": "+15550192834",
            "linkedin_url": "https://linkedin.com/in/alex",
        }
    }
    id_all = generate_candidate_id(payload_all)
    assert id_all.startswith("cand_email_")

    payload_no_email = {
        "profile": {
            "phone": "+15550192834",
            "linkedin_url": "https://linkedin.com/in/alex",
        }
    }
    id_no_email = generate_candidate_id(payload_no_email)
    assert id_no_email.startswith("cand_phone_")


def test_fallback_candidate_id_from_name_and_hash():
    """When contact signals are missing, uses full_name + location + hash."""
    payload = {"profile": {"full_name": "John Doe", "location": "Austin, TX"}}
    id1 = generate_candidate_id(payload, file_hash="hash_abc_123")
    id2 = generate_candidate_id(payload, file_hash="hash_abc_123")
    assert id1 == id2
    assert id1.startswith("cand_name_")


def test_build_candidate_from_resume():
    """Verify Candidate instance creation from a ResumeOutput."""
    resume = ResumeOutput(
        profile=Profile(
            full_name="Sara Connor",
            email="sara.connor@sky.net",
            phone="+1234567890",
            location="Los Angeles, CA",
            summary="Cybersecurity and robotics specialist.",
        ),
        education=[
            EducationItem(
                institution="Caltech",
                degree="B.S. Computer Engineering",
                end_date="2020",
                grade_or_gpa="3.9/4.0",
            )
        ],
        technical_skills=TechnicalSkills(technologies=["Python", "C++", "Linux", "Robotics"]),
        projects=[],
        experience=[],
        metadata=Metadata(
            created_at="2026-11-28T00:00:00Z",
            parsed_at="2026-11-28T00:00:00Z",
            file_name="sara_resume_v1.pdf",
            file_hash="sara_hash_001",
            file_size_bytes=1024,
        ),
    )

    candidate = build_candidate_from_resume(resume, resume_id="doc_sara_01")

    assert candidate.candidate_id.startswith("cand_email_")
    assert candidate.primary_profile.full_name == "Sara Connor"
    assert str(candidate.primary_profile.contact.email) == "sara.connor@sky.net"
    assert candidate.resume_ids == ["doc_sara_01"]
    assert candidate.latest_resume_id == "doc_sara_01"
    assert candidate.file_hashes == ["sara_hash_001"]
    assert "Python" in candidate.aggregated_skills
    assert "C++" in candidate.aggregated_skills
    assert len(candidate.education_history) == 1
    assert candidate.education_history[0].institution == "Caltech"


def test_merge_resume_into_candidate():
    """
    Simulate uploading a 2nd updated resume for an existing candidate.
    Verifies that skills union, education/experience are aggregated,
    and resume tracking is updated.
    """
    resume_1 = ResumeOutput(
        profile=Profile(
            full_name="Sara Connor",
            email="sara.connor@sky.net",
            phone="+1234567890",
        ),
        education=[
            EducationItem(
                institution="Caltech",
                degree="B.S. Computer Engineering",
                end_date="2020",
            )
        ],
        technical_skills=TechnicalSkills(technologies=["Python", "Linux"]),
        projects=[],
        experience=[],
        metadata=Metadata(
            created_at="2025-01-01T00:00:00Z",
            parsed_at="2025-01-01T00:00:00Z",
            file_name="sara_2025.pdf",
            file_hash="hash_2025",
            file_size_bytes=1000,
        ),
    )

    candidate = build_candidate_from_resume(resume_1, resume_id="doc_2025")

    # Resume 2 uploaded a year later with new skills, updated company experience, and new hash
    resume_2 = ResumeOutput(
        profile=Profile(
            full_name="Sara Connor",
            email="sara.connor@sky.net",
            phone="+1234567890",
            location="San Francisco, CA",  # New enriched location
            linkedin_url="https://linkedin.com/in/saraconnor",  # New enriched link
        ),
        education=[
            # Same degree (should be deduplicated)
            EducationItem(
                institution="Caltech",
                degree="B.S. Computer Engineering",
                end_date="2020",
            ),
            # New Master's degree
            EducationItem(
                institution="Stanford University",
                degree="M.S. Artificial Intelligence",
                end_date="2022",
            ),
        ],
        technical_skills=TechnicalSkills(technologies=["Python", "PyTorch", "CUDA", "Kubernetes"]),
        projects=[],
        experience=[],
        metadata=Metadata(
            created_at="2026-11-28T00:00:00Z",
            parsed_at="2026-11-28T00:00:00Z",
            file_name="sara_2026.pdf",
            file_hash="hash_2026",
            file_size_bytes=1200,
        ),
    )

    merged = merge_resume_into_candidate(candidate, resume_2, new_resume_id="doc_2026")

    # Identifiers
    assert merged.candidate_id == candidate.candidate_id
    assert merged.resume_ids == ["doc_2025", "doc_2026"]
    assert merged.latest_resume_id == "doc_2026"
    assert merged.file_hashes == ["hash_2025", "hash_2026"]

    # Enriched contact
    assert merged.primary_profile.contact.location == "San Francisco, CA"
    assert "linkedin.com/in/saraconnor" in str(merged.primary_profile.contact.linkedin_url)

    # Aggregated skills: Python, Linux, PyTorch, CUDA, Kubernetes
    skills_set = set(merged.aggregated_skills)
    assert {"Python", "Linux", "PyTorch", "CUDA", "Kubernetes"}.issubset(skills_set)

    # Aggregated Education: exactly 2 degrees (B.S. deduplicated, M.S. added)
    assert len(merged.education_history) == 2
    institutions = {e.institution for e in merged.education_history}
    assert institutions == {"Caltech", "Stanford University"}
