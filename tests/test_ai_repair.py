"""
tests/test_ai_repair.py
Unit tests for Phase 4 selective AI repair engine:
1. RepairPlanner: Target detection, trigger rules, and bounded context.
2. GeminiRepairClient: Structured parsing, retry with backoff, safe failure.
3. RepairValidator: Confidence threshold, evidence overlap, domain/Pydantic validation, placeholder rejection.
4. PatchApplier: Applying accepted fields, preserving local technologies, telemetry recording, and ai_used toggling.
"""

from unittest.mock import MagicMock
import pytest

from src.ai.openai_repair_client import (
    EntityPatch,
    FieldPatch,
    OpenAIRepairClient,
    RepairResponse,
    UnresolvedItem,
)
from src.ai.patch_applier import apply_patches
from src.ai.repair_planner import RepairPlanner, RepairRequest, RepairTarget
from src.ai.repair_validator import RepairValidator
from src.domain_models import CanonicalResume, Contact, Education, Experience, Profile, Project, Skill


@pytest.fixture
def clean_canonical_resume() -> CanonicalResume:
    """A valid, high-confidence resume with zero projects."""
    return CanonicalResume(
        profile=Profile(
            full_name="Samantha Ray",
            contact=Contact(
                email="samantha.ray@example.com",
                phone_raw="+1-555-0144",
                location="San Francisco, CA",
            ),
            summary="Experienced cloud platform engineer specializing in distributed systems and Go microservices.",
        ),
        education=[
            Education(
                institution="UC Berkeley",
                degree="Bachelor of Science in Computer Science",
                start_date="2016",
                end_date="2020",
            )
        ],
        skills=[Skill(canonical_name="Python", confidence=0.9), Skill(canonical_name="Go", confidence=0.95)],
        experience=[
            Experience(
                company="Cloud Corp",
                role="Senior Systems Engineer",
                start_date="2020-08",
                end_date="2023-12",
                description="Engineered low-latency ingestion pipelines using Kafka and Go.",
                technologies=["Go", "Kafka"],
                confidence=0.9,
            )
        ],
        projects=[],  # Zero projects is completely valid
        metadata={},
    )


# =========================================================================
# 1. Repair Planner Tests
# =========================================================================

def test_planner_detects_missing_and_placeholder_targets():
    """
    Planner must detect missing location, summary under 30 chars, missing company/role,
    missing project title, and low-confidence skill candidates.
    """
    damaged_resume = CanonicalResume(
        profile=Profile(
            full_name="Alex Mercer",
            contact=Contact(email="alex@example.com", location=None),
            summary="Brief summary",  # Under 30 chars
        ),
        education=[Education(degree="B.Tech in CSE", institution=None)],  # Degree without institution
        experience=[
            Experience(company=None, role="Software Engineer", description="Built APIs", confidence=0.3)
        ],
        projects=[
            Project(title="Untitled Project", description="Mobile application", confidence=0.2)
        ],
        metadata={},
    )
    raw_text = (
        "Alex Mercer\nalex@example.com | Bangalore, India\n"
        "Brief summary\n"
        "B.Tech in CSE from IIT Madras\n"
        "Worked at Razorpay as Software Engineer\n"
        "E-Commerce App | React Native\n"
    )
    unresolved_blocks = {
        "skills": [{"canonical_name": "Docker", "confidence": 0.25, "evidence": [{"text": "Learning Docker"}]}],
        "experience": [],
        "projects": [],
    }

    req = RepairPlanner.plan_repairs(damaged_resume, raw_text, unresolved_blocks)
    assert req is not None
    assert len(req.targets) >= 5

    entity_types = {t.entity_type for t in req.targets}
    assert "profile" in entity_types
    assert "education" in entity_types
    assert "experience" in entity_types
    assert "project" in entity_types
    assert "skill" in entity_types

    # Context bounded
    assert len(req.source_context) <= 2000
    assert "Bangalore" in req.source_context or "Alex Mercer" in req.source_context


def test_planner_does_not_trigger_for_valid_resume_with_zero_projects(clean_canonical_resume):
    """
    Planner must NOT trigger repairs solely because projects list is empty when resume is valid.
    """
    raw_text = "Samantha Ray\nsamantha.ray@example.com\nUC Berkeley\nCloud Corp"
    req = RepairPlanner.plan_repairs(clean_canonical_resume, raw_text, unresolved_blocks={})
    assert req is None


# =========================================================================
# 2. OpenAI Repair Client Tests
# =========================================================================

def test_openai_client_parses_valid_structured_output():
    """Client parses structured RepairResponse JSON from OpenAI chat completions."""
    mock_openai_client = MagicMock()
    mock_response = MagicMock()
    mock_msg = MagicMock()
    mock_msg.content = """{
        "repair_id": "test_id_123",
        "patches": [
            {
                "entity_type": "profile",
                "entity_index": null,
                "action": "update",
                "fields": [
                    {
                        "field": "location",
                        "value": "Bangalore, India",
                        "confidence": 0.95,
                        "evidence": "Bangalore, India",
                        "reasoning": "Explicit location in header",
                        "is_supported_by_source": true
                    }
                ]
            }
        ],
        "unresolved": []
    }"""
    mock_choice = MagicMock()
    mock_choice.message = mock_msg
    mock_response.choices = [mock_choice]
    mock_openai_client.chat.completions.create.return_value = mock_response

    client = OpenAIRepairClient(client=mock_openai_client)
    req = RepairRequest(
        repair_id="test_id_123",
        targets=[RepairTarget(entity_type="profile", fields=["location"], reason="missing")],
        source_context="Bangalore, India",
    )

    resp = client.repair(req)
    assert resp.repair_id == "test_id_123"
    assert len(resp.patches) == 1
    assert resp.patches[0].fields[0].field == "location"
    assert resp.patches[0].fields[0].value == "Bangalore, India"


def test_openai_client_retries_invalid_json_then_fails_safely():
    """Client retries up to 2 times on malformed JSON and returns empty patches safely."""
    mock_openai_client = MagicMock()
    mock_response = MagicMock()
    mock_msg = MagicMock()
    mock_msg.content = "INVALID_NOT_JSON"
    mock_choice = MagicMock()
    mock_choice.message = mock_msg
    mock_response.choices = [mock_choice]
    mock_openai_client.chat.completions.create.return_value = mock_response

    client = OpenAIRepairClient(client=mock_openai_client)
    req = RepairRequest(
        repair_id="retry_test_456",
        targets=[RepairTarget(entity_type="profile", fields=["location"], reason="missing")],
        source_context="Some context",
    )

    resp = client.repair(req)
    assert resp.repair_id == "retry_test_456"
    assert len(resp.patches) == 0
    assert len(resp.unresolved) >= 1
    assert mock_openai_client.chat.completions.create.call_count == 3  # Initial + 2 retries


# =========================================================================
# 3. Repair Validator Tests
# =========================================================================

def test_validator_rejects_unsupported_evidence_and_low_confidence():
    """Validator must reject is_supported_by_source=False and confidence < 0.70."""
    req = RepairRequest(
        repair_id="val_test_789",
        targets=[
            RepairTarget(entity_type="experience", entity_index=0, fields=["company"], reason="missing", heuristic_confidence=0.3)
        ],
        source_context="Worked at Acme Labs in 2022.",
    )
    resp = RepairResponse(
        repair_id="val_test_789",
        patches=[
            EntityPatch(
                entity_type="experience",
                entity_index=0,
                action="update",
                fields=[
                    FieldPatch(
                        field="company",
                        value="Hallucinated Corp",
                        confidence=0.90,
                        evidence="Hallucinated Corp",
                        is_supported_by_source=False,  # REJECT: Not supported
                    ),
                    FieldPatch(
                        field="role",
                        value="Developer",
                        confidence=0.60,  # REJECT: < 0.70
                        evidence="Acme Labs",
                        is_supported_by_source=True,
                    ),
                ],
            )
        ],
    )

    accepted, errors = RepairValidator.validate(resp, req)
    assert len(accepted) == 0
    assert len(errors) == 2
    assert any("is_supported_by_source=False" in e["reason"] for e in errors)
    assert any("below threshold" in e["reason"] for e in errors)


def test_validator_rejects_placeholders_and_invalid_formats():
    """Validator must reject placeholder strings and invalid emails/phones/dates."""
    req = RepairRequest(
        repair_id="val_test_ph",
        targets=[
            RepairTarget(entity_type="experience", entity_index=0, fields=["company"], reason="missing"),
            RepairTarget(entity_type="profile", fields=["email", "phone"], reason="missing"),
        ],
        source_context="Unknown Company 2022 - 2026",
    )
    resp = RepairResponse(
        repair_id="val_test_ph",
        patches=[
            EntityPatch(
                entity_type="experience",
                entity_index=0,
                fields=[
                    FieldPatch(
                        field="company",
                        value="Unknown Company",  # REJECT: Placeholder
                        confidence=0.90,
                        evidence="Unknown Company",
                        is_supported_by_source=True,
                    )
                ],
            ),
            EntityPatch(
                entity_type="profile",
                fields=[
                    FieldPatch(
                        field="email",
                        value="not_an_email",  # REJECT: Bad email
                        confidence=0.85,
                        evidence="not_an_email",
                        is_supported_by_source=True,
                    ),
                    FieldPatch(
                        field="phone",
                        value="2022 - 2026",  # REJECT: Date matched as phone
                        confidence=0.85,
                        evidence="2022 - 2026",
                        is_supported_by_source=True,
                    ),
                ],
            ),
        ],
    )

    accepted, errors = RepairValidator.validate(resp, req)
    assert len(accepted) == 0
    assert len(errors) == 3


def test_validator_rejects_contradictory_chronology():
    """Validator rejects experience patches where start_date > end_date."""
    req = RepairRequest(
        repair_id="val_chron",
        targets=[RepairTarget(entity_type="experience", entity_index=0, fields=["start_date", "end_date"], reason="contradictory")],
        source_context="Worked from 2024 to 2021",
    )
    resp = RepairResponse(
        repair_id="val_chron",
        patches=[
            EntityPatch(
                entity_type="experience",
                entity_index=0,
                fields=[
                    FieldPatch(field="start_date", value="2024", confidence=0.85, evidence="2024", is_supported_by_source=True),
                    FieldPatch(field="end_date", value="2021", confidence=0.85, evidence="2021", is_supported_by_source=True),
                ],
            )
        ],
    )

    accepted, errors = RepairValidator.validate(resp, req)
    assert len(accepted) == 0
    assert len(errors) == 1
    assert "start_date exceeds end_date" in errors[0]["reason"]


# =========================================================================
# 4. Patch Applier Tests
# =========================================================================

def test_patch_applier_fills_missing_and_replaces_placeholders():
    """Applier updates missing fields, records telemetry, and marks ai_used=True."""
    resume = CanonicalResume(
        profile=Profile(full_name="Alex", contact=Contact(email="alex@example.com", location=None)),
        experience=[Experience(company=None, role="Software Engineer", technologies=["Python"])],
        metadata={},
    )
    req = RepairRequest(
        repair_id="app_123",
        targets=[
            RepairTarget(entity_type="profile", fields=["location"], reason="missing"),
            RepairTarget(entity_type="experience", entity_index=0, fields=["company", "technologies"], reason="missing"),
        ],
        source_context="Alex in Berlin, Germany. Software Engineer at Stripe using Redis.",
    )
    patches = [
        EntityPatch(
            entity_type="profile",
            fields=[
                FieldPatch(field="location", value="Berlin, Germany", confidence=0.92, evidence="Berlin, Germany", is_supported_by_source=True)
            ],
        ),
        EntityPatch(
            entity_type="experience",
            entity_index=0,
            fields=[
                FieldPatch(field="company", value="Stripe", confidence=0.95, evidence="Stripe", is_supported_by_source=True),
                FieldPatch(field="technologies", value="Redis", confidence=0.88, evidence="Redis", is_supported_by_source=True),
            ],
        ),
    ]
    resp = RepairResponse(repair_id="app_123", patches=patches)

    updated = apply_patches(resume, resp, req, accepted_patches=patches, validation_errors=[])

    assert updated.profile.contact.location == "Berlin, Germany"
    assert updated.experience[0].company == "Stripe"
    assert "Redis" in updated.experience[0].technologies
    assert "Python" in updated.experience[0].technologies

    # Experience technologies should NOT leak into global skills
    global_skill_names = [s.canonical_name for s in updated.skills]
    assert "Redis" not in global_skill_names

    # Telemetry
    assert updated.metadata["ai_used"] is True
    assert len(updated.metadata["ai_repairs"]) == 1
    rep_log = updated.metadata["ai_repairs"][0]
    assert rep_log["repair_id"] == "app_123"
    assert len(rep_log["accepted_fields"]) == 3
    assert rep_log["ai_confidence"] > 0.90


def test_patch_applier_ai_used_remains_false_when_no_patch_accepted():
    """If zero patches are accepted, metadata.ai_used must remain False."""
    resume = CanonicalResume(profile=Profile(full_name="Alex", contact=Contact(email="alex@example.com")), metadata={})
    req = RepairRequest(repair_id="app_empty", targets=[], source_context="Some text")
    resp = RepairResponse(repair_id="app_empty", patches=[])

    updated = apply_patches(resume, resp, req, accepted_patches=[], validation_errors=[{"reason": "rejected"}])
    assert updated.metadata["ai_used"] is False
    assert len(updated.metadata["ai_repairs"]) == 1
    assert len(updated.metadata["ai_repairs"][0]["accepted_fields"]) == 0
    assert len(updated.metadata["ai_repairs"][0]["rejected_fields"]) == 1
