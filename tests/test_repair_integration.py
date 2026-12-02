"""
tests/test_repair_integration.py
End-to-end integration tests for Phase 4 selective AI repair:
1. Deterministic parse with damaged fields.
2. Selective AI repair with mocked Gemini.
3. Bidirectional Canonical <-> Legacy conversion.
4. Telemetry in metadata.ai_repairs and metadata.ai_used.
5. mongomock database persistence and retrieval.
"""

from unittest.mock import MagicMock
import mongomock
import pytest

from src.ai.openai_repair_client import OpenAIRepairClient
from src.database import MongoDBClient
from src.orchestrator import ProcessingMode, ResumeParserOrchestrator
from src.schemas import CURRENT_SCHEMA_VERSION, ResumeOutput


def test_full_pipeline_round_trip_with_repair_and_mongomock():
    """
    Validates full end-to-end flow:
    - Resume has missing location and missing experience company
    - Local heuristics extract name, email, skills, and experience role
    - AI repair triggers in HYBRID_ACCURATE mode
    - Mocked Gemini returns valid, verified patches for location and company
    - Valid patches are applied and telemetry recorded
    - ResumeOutput is persisted into MongoDB via mongomock and retrieved
    """
    raw_text = """
    Jane Doe
    jane.doe@example.com
    Austin, Texas, United States

    Summary
    Full-stack cloud developer with 4 years of experience.

    Skills
    Python, TypeScript, React, Docker

    Experience
    Senior Backend Engineer
    2021 - 2024
    • Designed distributed ingestion services with Celery and RabbitMQ at CloudScale Inc.
    """

    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = """{
        "repair_id": "integration_repair_001",
        "patches": [
            {
                "entity_type": "profile",
                "entity_index": null,
                "action": "update",
                "fields": [
                    {
                        "field": "location",
                        "value": "Austin, Texas, United States",
                        "confidence": 0.95,
                        "evidence": "Austin, Texas, United States",
                        "reasoning": "Explicit location line in header",
                        "is_supported_by_source": true
                    }
                ]
            },
            {
                "entity_type": "experience",
                "entity_index": 0,
                "action": "update",
                "fields": [
                    {
                        "field": "company",
                        "value": "CloudScale Inc",
                        "confidence": 0.92,
                        "evidence": "CloudScale Inc",
                        "reasoning": "Company named in highlight",
                        "is_supported_by_source": true
                    }
                ]
            }
        ],
        "unresolved": []
    }"""
    mock_msg = MagicMock()
    mock_msg.content = mock_response.text
    mock_choice = MagicMock()
    mock_choice.message = mock_msg
    mock_response.choices = [mock_choice]
    mock_client.chat.completions.create.return_value = mock_response

    repair_client = OpenAIRepairClient(client=mock_client)
    orchestrator = ResumeParserOrchestrator(
        openai_api_key="mock_key",
        default_mode=ProcessingMode.HYBRID_ACCURATE,
        repair_client=repair_client,
    )
    orchestrator.extract_document_data = MagicMock(
        return_value={
            "text": raw_text,
            "file_name": "jane_doe.pdf",
            "file_hash": "jane_hash_12345",
            "file_size": 2048,
            "is_scanned": False,
        }
    )

    result, metrics = orchestrator.parse(
        b"dummy_bytes", "jane_doe.pdf", mode=ProcessingMode.HYBRID_ACCURATE
    )

    # Verify deterministic fields were preserved
    assert result.profile.full_name == "Jane Doe"
    assert result.profile.email == "jane.doe@example.com"
    assert "Python" in result.technical_skills.technologies

    # Verify AI repair filled missing company and protected already-extracted location
    assert result.profile.location == "Austin, Texas, United States"
    assert len(result.experience) >= 1
    assert result.experience[0].company == "CloudScale Inc"

    # Verify telemetry in metadata: company accepted, unrequested location patch safely rejected
    assert result.metadata.schema_version == CURRENT_SCHEMA_VERSION
    assert result.metadata.ai_used is True
    assert len(result.metadata.ai_repairs) == 1
    rep_entry = result.metadata.ai_repairs[0]
    assert rep_entry["repair_id"] is not None and len(rep_entry["repair_id"]) >= 16
    assert len(rep_entry["accepted_fields"]) == 1
    assert rep_entry["accepted_fields"][0]["field"] == "company"
    assert len(rep_entry["rejected_fields"]) == 1
    assert rep_entry["rejected_fields"][0]["field"] == "location"

    # Verify mongomock upload and retrieval round-trip
    db_client = MongoDBClient(uri="mongodb://localhost:27017")
    mock_db = mongomock.MongoClient()["integration_db"]
    db_client._client = mock_db

    upload_info = db_client.upload_resume(result)
    assert upload_info["success"] is True

    doc_id = upload_info["document_id"]
    retrieved = db_client.get_resume(doc_id)
    assert retrieved is not None
    assert retrieved["profile"]["location"] == "Austin, Texas, United States"
    assert retrieved["metadata"]["ai_used"] is True
    assert len(retrieved["metadata"]["ai_repairs"]) == 1

    # Verify canonical retrieval via adapter
    retrieved_can = db_client.get_canonical_resume(doc_id)
    assert retrieved_can is not None
    assert retrieved_can.profile.contact.location == "Austin, Texas, United States"
    assert retrieved_can.experience[0].company == "CloudScale Inc"
