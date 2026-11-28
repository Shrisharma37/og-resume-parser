"""
tests/test_database_candidates.py
Integration tests using mongomock verifying candidate persistence,
upsertion, resume linking, and querying.
"""

import mongomock
import pytest

from src.database import MongoDBClient
from src.schemas import (
    EducationItem,
    Metadata,
    Profile,
    ResumeOutput,
    TechnicalSkills,
)


@pytest.fixture
def mock_mongo_client():
    client = MongoDBClient(uri="mongodb://localhost:27017")
    mock_db = mongomock.MongoClient()["test_resume_db"]
    client._client = mock_db
    return client


@pytest.fixture
def sample_resume():
    return ResumeOutput(
        profile=Profile(
            full_name="Elena Rostova",
            email="elena.rostova@example.com",
            phone="+1-555-888-9999",
            location="Seattle, WA",
            linkedin_url="https://linkedin.com/in/elenarostova",
        ),
        education=[
            EducationItem(
                institution="University of Washington",
                degree="B.S. Computer Science",
                end_date="2021",
                grade_or_gpa="3.8/4.0",
            )
        ],
        technical_skills=TechnicalSkills(technologies=["Python", "FastAPI", "MongoDB"]),
        projects=[],
        experience=[],
        metadata=Metadata(
            created_at="2026-11-28T10:00:00Z",
            parsed_at="2026-11-28T10:00:00Z",
            file_name="elena_resume.pdf",
            file_hash="hash_elena_001",
            file_size_bytes=2048,
        ),
    )


def test_upsert_candidate_creates_new_record_in_mongomock(mock_mongo_client, sample_resume):
    """Directly upserting candidate from resume creates record in candidates collection."""
    res = mock_mongo_client.upsert_candidate_from_resume(sample_resume, resume_id="res_doc_101")

    assert res["action"] == "inserted"
    assert res["candidate_id"].startswith("cand_email_")
    assert res["resume_ids"] == ["res_doc_101"]

    # Verify query by candidate_id
    cand = mock_mongo_client.get_candidate(res["candidate_id"])
    assert cand is not None
    assert cand["candidate_id"] == res["candidate_id"]
    assert cand["primary_profile"]["full_name"] == "Elena Rostova"
    assert "FastAPI" in cand["aggregated_skills"]


def test_upload_resume_with_sync_candidate(mock_mongo_client, sample_resume):
    """upload_resume(..., sync_candidate=True) stores resume and links candidate in candidates collection."""
    upload_res = mock_mongo_client.upload_resume(sample_resume, sync_candidate=True)

    assert upload_res["success"] is True
    assert upload_res["candidate_id"] is not None
    assert upload_res["candidate_id"].startswith("cand_email_")

    # Document should exist in resumes collection
    resume_in_db = mock_mongo_client.get_resume(upload_res["document_id"])
    assert resume_in_db is not None

    # Candidate should exist in candidates collection
    cand_in_db = mock_mongo_client.get_candidate(upload_res["candidate_id"])
    assert cand_in_db is not None
    assert upload_res["document_id"] in cand_in_db["resume_ids"]


def test_multiple_resumes_same_candidate_merged_in_database(mock_mongo_client, sample_resume):
    """
    Uploading two distinct resumes for the same candidate (same email) results in:
    - 2 resume documents in 'resumes' collection
    - Exactly 1 consolidated candidate record in 'candidates' collection with both resume_ids
    """
    # 1. Upload first resume
    res1 = mock_mongo_client.upload_resume(sample_resume, sync_candidate=True)
    doc_id_1 = res1["document_id"]
    cand_id_1 = res1["candidate_id"]

    # 2. Upload second resume (different file, added skill, updated location)
    second_resume = ResumeOutput(
        profile=Profile(
            full_name="Elena Rostova",
            email="elena.rostova@example.com",  # Same email!
            phone="+1-555-888-9999",
            location="San Jose, CA",  # Updated location
            linkedin_url="https://linkedin.com/in/elenarostova",
        ),
        education=[
            EducationItem(
                institution="University of Washington",
                degree="B.S. Computer Science",
                end_date="2021",
            )
        ],
        technical_skills=TechnicalSkills(technologies=["Python", "Docker", "Kubernetes"]),
        projects=[],
        experience=[],
        metadata=Metadata(
            created_at="2026-11-28T12:00:00Z",
            parsed_at="2026-11-28T12:00:00Z",
            file_name="elena_updated_resume.pdf",
            file_hash="hash_elena_002",  # Different file hash
            file_size_bytes=2500,
        ),
    )

    res2 = mock_mongo_client.upload_resume(second_resume, sync_candidate=True)
    doc_id_2 = res2["document_id"]
    cand_id_2 = res2["candidate_id"]

    # Candidate ID must be identical
    assert cand_id_1 == cand_id_2

    # Resumes collection has 2 distinct docs
    assert mock_mongo_client.count_resumes() == 2

    # Candidates collection has exactly 1 candidate!
    assert mock_mongo_client.count_candidates() == 1

    cand = mock_mongo_client.get_candidate(cand_id_1)
    assert cand is not None
    assert set(cand["resume_ids"]) == {doc_id_1, doc_id_2}
    assert cand["latest_resume_id"] == doc_id_2
    assert set(cand["file_hashes"]) == {"hash_elena_001", "hash_elena_002"}

    # Skills merged
    assert "FastAPI" in cand["aggregated_skills"]
    assert "Kubernetes" in cand["aggregated_skills"]


def test_get_candidate_by_email_and_resume_id(mock_mongo_client, sample_resume):
    """Verify lookup by email and by resume_ids."""
    upload_res = mock_mongo_client.upload_resume(sample_resume, sync_candidate=True)
    doc_id = upload_res["document_id"]

    cand_by_email = mock_mongo_client.get_candidate_by_email("ELENA.ROSTOVA@example.com")
    assert cand_by_email is not None
    assert cand_by_email["candidate_id"] == upload_res["candidate_id"]

    cand_by_res_id = mock_mongo_client.get_candidate_by_resume_id(doc_id)
    assert cand_by_res_id is not None
    assert cand_by_res_id["candidate_id"] == upload_res["candidate_id"]


def test_ensure_candidate_indexes(mock_mongo_client):
    """Candidate indexes creation should execute cleanly."""
    mock_mongo_client.ensure_candidate_indexes()
    # Ensure include_candidates=True works on ensure_indexes
    mock_mongo_client.ensure_indexes(include_candidates=True)
