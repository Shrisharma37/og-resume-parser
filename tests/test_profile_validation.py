"""
tests/test_profile_validation.py
Unit and integration tests for Niyukti Profile Information Validation:
  - Unicode-aware candidate name validation (letters, spaces, hyphens, apostrophes; rejecting digits/symbols/emails/phones)
  - LinkedIn URL validation with/without https://, host/path rules, and unrelated/malformed rejection
  - GitHub URL validation with/without https://, exact github.com/www.github.com check, and repository URL rejection
  - Extraction, normalization, validation, and MongoDB persistence separation
"""

import mongomock
import pytest

from src.database import MongoDBClient
from src.normalization.data_normalizer import normalize_resume_data
from src.parsers.heuristic_parser import extract_profile
from src.schemas import Metadata, Profile, ResumeOutput, TechnicalSkills
from src.validation.profile_validator import (
    validate_full_name,
    validate_github_url,
    validate_linkedin_url,
)
from src.validation.resume_validator import validate_resume


def _build_resume_with_profile(profile: Profile) -> ResumeOutput:
    return ResumeOutput(
        profile=profile,
        education=[],
        technical_skills=TechnicalSkills(technologies=[]),
        projects=[],
        experience=[],
        metadata=Metadata(
            created_at="2026-12-03T00:00:00Z",
            parsed_at="2026-12-03T00:00:00Z",
            file_name="profile_test.pdf",
            file_hash="hash_profile_test_001",
            file_size_bytes=512,
        ),
    )


# =========================================================================
# 1. Candidate Name Validation Tests
# =========================================================================

@pytest.mark.parametrize(
    "raw_name,expected_norm",
    [
        ("Aarav Mehta", "Aarav Mehta"),
        ("Aman Kumar", "Aman Kumar"),
        ("Anne-Marie", "Anne-Marie"),
        ("O'Connor", "O'Connor"),
        ("Mary O\u2019Connor", "Mary O\u2019Connor"),
        ("  Aarav   Mehta  ", "Aarav Mehta"),
        # Unicode names across scripts & diacritics
        ("José García", "José García"),
        ("Åsa Lindqvist", "Åsa Lindqvist"),
        ("François-Xavier Dupont", "François-Xavier Dupont"),
        ("किरण शर्मा", "किरण शर्मा"),
    ],
)
def test_valid_candidate_names(raw_name, expected_norm):
    res = validate_full_name(raw_name)
    assert res.is_valid is True
    assert res.is_missing is False
    assert res.normalized_value == expected_norm


@pytest.mark.parametrize(
    "bad_name",
    [
        "Rahul123",
        "User@123",
        "123456",
        "@#$%",
        "sample@example.com",
        "+91 9000000010",
        "https://example.com/sample",
        "Aarav_Mehta",
        "Aman & Co",
        "Anne-",
        "-Marie",
        "O''Connor",
        "A",
    ],
)
def test_invalid_candidate_names_rejected(bad_name):
    res = validate_full_name(bad_name)
    assert res.is_valid is False
    assert res.normalized_value is None
    assert res.original_value == bad_name
    assert res.reason


def test_empty_and_null_profile_fields():
    assert validate_full_name(None).is_missing is True
    assert validate_full_name("   ").is_missing is True
    assert validate_linkedin_url(None).is_missing is True
    assert validate_linkedin_url("").is_missing is True
    assert validate_github_url(None).is_missing is True
    assert validate_github_url("   ").is_missing is True

    prof = extract_profile("Skills\nPython, SQL\n")
    assert prof.full_name is None
    assert prof.linkedin_url is None
    assert prof.github_url is None


def test_email_phone_or_invalid_tokens_never_extracted_as_name():
    # Email/phone on top lines without a real name must yield None, not a guessed name
    p1 = extract_profile("user123@example.org\n+91 9000000010\nSkills\nPython")
    assert p1.full_name is None

    p2 = extract_profile("Rahul123\nrahul@example.com")
    assert p2.full_name is None

    p3 = extract_profile("User@123\n@#$%\n123456")
    assert p3.full_name is None

    # Valid Unicode name is extracted properly
    p4 = extract_profile("José García\njose.garcia@example.com\nlinkedin.com/in/jose-garcia\ngithub.com/josegarcia")
    assert p4.full_name == "José García"
    assert p4.linkedin_url == "https://linkedin.com/in/jose-garcia"
    assert p4.github_url == "https://github.com/josegarcia"


# =========================================================================
# 2. LinkedIn URL Validation Tests
# =========================================================================

@pytest.mark.parametrize(
    "raw_url,expected",
    [
        ("https://www.linkedin.com/in/sample-candidate/", "https://www.linkedin.com/in/sample-candidate"),
        ("linkedin.com/in/sample-candidate", "https://linkedin.com/in/sample-candidate"),
        ("http://linkedin.com/in/sample-candidate", "https://linkedin.com/in/sample-candidate"),
        ("https://in.linkedin.com/in/sample-candidate?trk=public", "https://in.linkedin.com/in/sample-candidate"),
        ("linkedin.com/pub/aman-kumar/12/34/56", "https://linkedin.com/pub/aman-kumar/12/34/56"),
    ],
)
def test_valid_linkedin_urls(raw_url, expected):
    res = validate_linkedin_url(raw_url)
    assert res.is_valid is True
    assert res.normalized_value == expected


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://github.com/samplecandidate",
        "https://example.com/profile",
        "https://example.com/linkedin.com/in/sample",
        "https://evil-linkedin.com/in/sample",
        "linkedin is my profile",
        "linkedin.com",
        "https://linkedin.com/in/",
        "https://linkedin.com/company/openai",
        "ftp://linkedin.com/in/sample",
    ],
)
def test_invalid_linkedin_urls_rejected(bad_url):
    res = validate_linkedin_url(bad_url)
    assert res.is_valid is False
    assert res.normalized_value is None
    assert res.original_value == bad_url
    assert res.reason


# =========================================================================
# 3. GitHub URL Validation Tests
# =========================================================================

@pytest.mark.parametrize(
    "raw_url,expected",
    [
        ("https://github.com/samplecandidate", "https://github.com/samplecandidate"),
        ("github.com/samplecandidate", "https://github.com/samplecandidate"),
        ("https://www.github.com/sample-candidate/", "https://www.github.com/sample-candidate"),
        ("http://github.com/Aman01", "https://github.com/Aman01"),
    ],
)
def test_valid_github_urls(raw_url, expected):
    res = validate_github_url(raw_url)
    assert res.is_valid is True
    assert res.normalized_value == expected


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://linkedin.com/in/sample",
        "https://example.com/sample",
        "github is my profile",
        "https://gist.github.com/samplecandidate",
        "https://github.com/samplecandidate/resume-parser",  # Repository URL rejected for personal profile field
        "https://github.com/",
        "https://github.com/explore",
        "https://github.com/-invalid-",
        "ftp://github.com/samplecandidate",
    ],
)
def test_invalid_github_urls_rejected(bad_url):
    res = validate_github_url(bad_url)
    assert res.is_valid is False
    assert res.normalized_value is None
    assert res.original_value == bad_url
    assert res.reason


def test_extraction_ignores_github_repo_links_and_prose_mentions():
    text = (
        "Aarav Mehta\n"
        "sample@example.com\n"
        "linkedin is my profile\n"
        "github is my profile\n"
        "Projects\n"
        "AI Tool — https://github.com/samplecandidate/ai-tool\n"
    )
    prof = extract_profile(text)
    assert prof.full_name == "Aarav Mehta"
    assert prof.linkedin_url is None
    assert prof.github_url is None


# =========================================================================
# 4. Separation of Normalization, Validation, Provenance & Persistence
# =========================================================================

def test_invalid_profile_preserved_for_audit_and_blocked_from_verified_candidates():
    resume = _build_resume_with_profile(
        Profile(
            full_name="User@123",
            email="sample@example.com",
            linkedin_url="https://example.com/profile",
            github_url="https://github.com/sample/some-repo",
        )
    )

    # 1. Normalization must NOT guess "User" from "User@123"; preserves original for audit
    norm, norm_report = normalize_resume_data(resume)
    assert norm["profile"]["full_name"] is None
    assert norm["profile"]["linkedin_url"] is None
    assert norm["profile"]["github_url"] is None
    assert norm["profile"]["original_values"]["full_name"] == "User@123"
    assert norm["profile"]["original_values"]["linkedin_url"] == "https://example.com/profile"
    assert norm["profile"]["original_values"]["github_url"] == "https://github.com/sample/some-repo"
    assert len(norm_report["warnings"]) >= 3

    # 2. Validation marks all three fields as INVALID (errors)
    val_report = validate_resume(resume)
    assert val_report.is_valid is False
    assert val_report.status == "invalid"
    assert val_report.field_states["profile.full_name"] == "INVALID"
    assert val_report.field_states["profile.linkedin_url"] == "INVALID"
    assert val_report.field_states["profile.github_url"] == "INVALID"

    # 3. Persistence gate rejects invalid upload by default, and if reject_invalid=False,
    # saves resume as needs_review WITHOUT syncing into verified candidates collection.
    client = MongoDBClient(uri="mongodb://localhost:27017")
    client._client = mongomock.MongoClient()["test_profile_gate_db"]

    with pytest.raises(ValueError, match="failed domain/semantic validation"):
        client.upload_resume(resume, sync_candidate=True, reject_invalid=True)
    assert client.count_resumes() == 0
    assert client.count_candidates() == 0

    stored_res = client.upload_resume(resume, sync_candidate=True, reject_invalid=False)
    assert stored_res["validation_status"] == "invalid"
    assert stored_res["candidate_id"] is None
    assert client.count_candidates() == 0
    saved_doc = client.get_resume(stored_res["document_id"])
    assert saved_doc["profile"]["full_name"] == "User@123"
    assert saved_doc["metadata"]["status"] == "needs_review"


def test_valid_url_format_without_source_text_is_not_marked_verified():
    resume = _build_resume_with_profile(
        Profile(
            full_name="Aarav Mehta",
            email="sample@example.com",
            linkedin_url="https://www.linkedin.com/in/sample-candidate/",
            github_url="https://github.com/samplecandidate",
        )
    )
    # Document source text omits URLs -> syntax validation alone does NOT mark profile URLs verified
    report = validate_resume(resume, original_text="Aarav Mehta sample@example.com")
    assert report.is_valid is True
    li_prov = next(p for p in report.provenance if p.field_path == "profile.linkedin_url")
    gh_prov = next(p for p in report.provenance if p.field_path == "profile.github_url")
    assert li_prov.validation_status == "needs_review"
    assert gh_prov.validation_status == "needs_review"
