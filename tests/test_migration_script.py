"""
tests/test_migration_script.py
Unit tests verifying the safe migration CLI script (dry-run simulation vs applied migration).
"""

import mongomock
import pytest

from scripts.migrate_v1_to_v2 import run_migration
from src.database import MongoDBClient
from src.schemas import CURRENT_SCHEMA_VERSION


@pytest.fixture
def populated_mock_client():
    """Provides a mongomock client with a mix of legacy unversioned and v2 documents."""
    client = MongoDBClient(uri="mongodb://localhost:27017")
    mock_db = mongomock.MongoClient()["migration_test_db"]
    client._client = mock_db

    # Document 1: Legacy v1 unversioned document
    doc_legacy_1 = {
        "profile": {
            "full_name": "Bob Stone",
            "email": "bob.stone@example.com",
            "phone": "+1-555-1234",
            "location": "Denver, CO",
        },
        "education": [
            {
                "institution": "University of Colorado",
                "degree": "B.S. Information Systems",
                "end_date": "2019",
                "grade_or_gpa": "3.5",
            }
        ],
        "technical_skills": {
            "technologies": ["SQL", "Python", "Tableau"]
        },
        "projects": [],
        "experience": [],
        "certifications": [],
        "achievements": [],
        "metadata": {
            # schema_version is deliberately absent
            "file_name": "bob_v1.pdf",
            "file_hash": "hash_bob_001",
            "file_size_bytes": 1500,
            "created_at": "2025-01-01T00:00:00Z",
            "parsed_at": "2025-01-01T00:00:00Z",
        },
    }

    # Document 2: Another legacy unversioned document for the same candidate (same email, different skills)
    doc_legacy_2 = {
        "profile": {
            "full_name": "Bob Stone",
            "email": "bob.stone@example.com",
            "phone": "+1-555-1234",
            "location": "Denver, CO",
        },
        "education": [],
        "technical_skills": {
            "technologies": ["Python", "Snowflake", "dbt"]
        },
        "projects": [],
        "experience": [],
        "certifications": [],
        "achievements": [],
        "metadata": {
            "schema_version": "1.0",  # Legacy v1
            "file_name": "bob_v2.pdf",
            "file_hash": "hash_bob_002",
            "file_size_bytes": 1800,
            "created_at": "2025-06-01T00:00:00Z",
            "parsed_at": "2025-06-01T00:00:00Z",
        },
    }

    # Document 3: Already Schema 2.0 document for a different candidate
    doc_v2_1 = {
        "profile": {
            "full_name": "Alice Wonderland",
            "email": "alice@wonderland.org",
        },
        "education": [],
        "technical_skills": {
            "technologies": ["Rust", "WebAssembly"]
        },
        "projects": [],
        "experience": [],
        "certifications": [],
        "achievements": [],
        "metadata": {
            "schema_version": CURRENT_SCHEMA_VERSION,
            "file_name": "alice_v2.pdf",
            "file_hash": "hash_alice_001",
            "file_size_bytes": 1200,
            "created_at": "2026-11-28T00:00:00Z",
            "parsed_at": "2026-11-28T00:00:00Z",
        },
    }

    client.collection.insert_one(doc_legacy_1)
    client.collection.insert_one(doc_legacy_2)
    client.collection.insert_one(doc_v2_1)

    return client


def test_migration_dry_run_does_not_mutate_database(populated_mock_client):
    """Dry-run must detect upgrades needed, but write ZERO changes to the database."""
    stats = run_migration(populated_mock_client, dry_run=True)

    # Verification of stats
    assert stats["total_scanned"] == 3
    assert stats["already_v2"] == 1
    assert stats["upgraded_to_v2"] == 2
    assert stats["errors"] == []

    # Database state verification: resumes collection MUST be untouched
    resumes = list(populated_mock_client.collection.find())
    assert len(resumes) == 3

    # Check that legacy doc still has no schema_version or 1.0
    bob_docs = [r for r in resumes if r.get("profile", {}).get("email") == "bob.stone@example.com"]
    assert len(bob_docs) == 2
    bob_versions = {r.get("metadata", {}).get("schema_version") for r in bob_docs}
    assert CURRENT_SCHEMA_VERSION not in bob_versions

    # Candidates collection MUST have 0 documents
    assert populated_mock_client.count_candidates() == 0


def test_migration_applied_upgrades_schema_and_populates_candidates(populated_mock_client):
    """Applied migration updates resumes to schema 2.0 and populates candidates collection."""
    stats = run_migration(populated_mock_client, dry_run=False)

    assert stats["total_scanned"] == 3
    assert stats["upgraded_to_v2"] == 2
    assert stats["errors"] == []

    # All 3 resumes must now have CURRENT_SCHEMA_VERSION ("2.0")
    resumes = list(populated_mock_client.collection.find())
    assert len(resumes) == 3
    for r in resumes:
        assert r["metadata"]["schema_version"] == CURRENT_SCHEMA_VERSION

    # Candidates collection should have exactly 2 candidates (Bob and Alice)
    assert populated_mock_client.count_candidates() == 2

    # Verify Bob's merged candidate record
    bob_cand = populated_mock_client.get_candidate_by_email("bob.stone@example.com")
    assert bob_cand is not None
    assert len(bob_cand["resume_ids"]) == 2
    assert len(bob_cand["file_hashes"]) == 2
    # Skills merged from both resumes
    assert set(bob_cand["aggregated_skills"]).issuperset({"SQL", "Python", "Tableau", "Snowflake", "dbt"})

    # Verify Alice's candidate record
    alice_cand = populated_mock_client.get_candidate_by_email("alice@wonderland.org")
    assert alice_cand is not None
    assert len(alice_cand["resume_ids"]) == 1


def test_migration_idempotent(populated_mock_client):
    """Running migration a second time should perform 0 upgrades and keep candidate state intact."""
    # First run
    run_migration(populated_mock_client, dry_run=False)

    # Second run
    stats_2 = run_migration(populated_mock_client, dry_run=False)
    assert stats_2["total_scanned"] == 3
    assert stats_2["upgraded_to_v2"] == 0
    assert stats_2["already_v2"] == 3
    assert populated_mock_client.count_candidates() == 2
