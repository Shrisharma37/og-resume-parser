"""
tests/test_ai_safety_hardening.py
Adversarial AI safety tests ensuring Gemini repair NEVER hallucinates,
cannot overwrite verified deterministic fields, rejects unauthorized fields/indexes,
requires exact evidence for critical entities, and fails safely on API/JSON errors.
"""

from unittest.mock import MagicMock

from src.ai.openai_repair_client import (
    EntityPatch,
    FieldPatch,
    OpenAIRepairClient,
    RepairResponse,
)
from src.ai.patch_applier import apply_patches
from src.ai.repair_planner import RepairRequest, RepairTarget
from src.ai.repair_validator import RepairValidator
from src.domain_models import CanonicalResume, Contact, Experience, Profile


def _base_request() -> RepairRequest:
    orig = (
        "Jane Doe\njane.doe@example.com\n"
        "Senior Backend Engineer\n"
        "2021-01 to 2024-03\n"
        "Designed distributed APIs at CloudScale Inc using FastAPI and PostgreSQL.\n"
        "B.Tech at IIT Madras, CGPA 8.7/10."
    )
    return RepairRequest(
        repair_id="safety_req_001",
        targets=[
            RepairTarget(
                entity_type="experience",
                entity_index=0,
                fields=["company"],
                reason="missing",
                current_value={"company": None, "role": "Senior Backend Engineer"},
                heuristic_confidence=0.4,
            ),
            RepairTarget(
                entity_type="profile",
                entity_index=None,
                fields=["location"],
                reason="missing",
                current_value=None,
                heuristic_confidence=0.0,
            ),
            RepairTarget(
                entity_type="experience",
                entity_index=0,
                fields=["role"],
                reason="low_confidence",
                current_value={"company": None, "role": "Senior Backend Engineer"},
                heuristic_confidence=0.90,  # Protected high-confidence Python value
            ),
        ],
        source_context=orig,
        original_text=orig,
    )


def test_valid_evidence_supported_patch_accepted():
    req = _base_request()
    resp = RepairResponse(
        repair_id=req.repair_id,
        patches=[
            EntityPatch(
                entity_type="experience",
                entity_index=0,
                action="update",
                fields=[
                    FieldPatch(
                        field="company",
                        value="CloudScale Inc",
                        confidence=0.94,
                        evidence="Designed distributed APIs at CloudScale Inc using FastAPI",
                        is_supported_by_source=True,
                    )
                ],
            )
        ],
    )
    accepted, errors = RepairValidator.validate(resp, req)
    assert len(errors) == 0
    assert len(accepted) == 1
    assert accepted[0].fields[0].value == "CloudScale Inc"


def test_rejects_unauthorized_fields_and_invalid_indexes():
    req = _base_request()
    resp = RepairResponse(
        repair_id=req.repair_id,
        patches=[
            # 1. Unrequested field on requested entity (start_date)
            EntityPatch(
                entity_type="experience",
                entity_index=0,
                action="update",
                fields=[
                    FieldPatch(
                        field="start_date",
                        value="2021-01",
                        confidence=0.95,
                        evidence="2021-01 to 2024-03",
                        is_supported_by_source=True,
                    )
                ],
            ),
            # 2. Invalid entity index (index 5 not in targets)
            EntityPatch(
                entity_type="experience",
                entity_index=5,
                action="create",
                fields=[
                    FieldPatch(
                        field="company",
                        value="CloudScale Inc",
                        confidence=0.95,
                        evidence="CloudScale Inc",
                        is_supported_by_source=True,
                    )
                ],
            ),
            # 3. Negative entity index
            EntityPatch(
                entity_type="education",
                entity_index=-1,
                action="update",
                fields=[
                    FieldPatch(
                        field="institution",
                        value="IIT Madras",
                        confidence=0.95,
                        evidence="IIT Madras",
                        is_supported_by_source=True,
                    )
                ],
            ),
            # 4. Unrequested skill creation
            EntityPatch(
                entity_type="skill",
                entity_index=None,
                action="create",
                fields=[
                    FieldPatch(
                        field="canonical_name",
                        value="Kubernetes",
                        confidence=0.99,
                        evidence="Kubernetes",
                        is_supported_by_source=True,
                    )
                ],
            ),
        ],
    )

    accepted, errors = RepairValidator.validate(resp, req)
    assert len(accepted) == 0
    assert len(errors) == 4
    assert any("unauthorized patch" in e["reason"] for e in errors)
    assert any("negative entity_index" in e["reason"] for e in errors)


def test_rejects_invented_company_grade_and_fuzzy_overlap_for_critical_fields():
    req = RepairRequest(
        repair_id="strict_ev_001",
        targets=[
            RepairTarget(entity_type="experience", entity_index=0, fields=["company"], reason="missing"),
            RepairTarget(entity_type="education", entity_index=0, fields=["grade"], reason="missing"),
        ],
        source_context="Worked as Senior Engineer at CloudScale building scalable backends.",
        original_text="Worked as Senior Engineer at CloudScale building scalable backends.",
    )
    resp = RepairResponse(
        repair_id=req.repair_id,
        patches=[
            EntityPatch(
                entity_type="experience",
                entity_index=0,
                action="update",
                fields=[
                    # Hallucinated company trying to reuse common surrounding words ("Worked as Senior Engineer")
                    FieldPatch(
                        field="company",
                        value="Google Corp",
                        confidence=0.92,
                        evidence="Worked as Senior Engineer Google Corp",
                        is_supported_by_source=True,
                    )
                ],
            ),
            EntityPatch(
                entity_type="education",
                entity_index=0,
                action="update",
                fields=[
                    FieldPatch(
                        field="grade",
                        value="9.8/10",
                        confidence=0.95,
                        evidence="CGPA 9.8/10",  # Not present anywhere in original text
                        is_supported_by_source=True,
                    )
                ],
            ),
        ],
    )

    accepted, errors = RepairValidator.validate(resp, req)
    assert len(accepted) == 0
    assert len(errors) == 2


def test_protects_verified_deterministic_field_from_overwrite():
    req = _base_request()
    resp = RepairResponse(
        repair_id=req.repair_id,
        patches=[
            EntityPatch(
                entity_type="experience",
                entity_index=0,
                action="update",
                fields=[
                    FieldPatch(
                        field="role",
                        value="Principal Architect",
                        confidence=0.98,  # Even high AI confidence cannot overwrite protected Python role
                        evidence="Senior Backend Engineer",
                        is_supported_by_source=True,
                    )
                ],
            )
        ],
    )
    accepted, errors = RepairValidator.validate(resp, req)
    assert len(accepted) == 0
    assert len(errors) == 1
    assert "protected deterministic field" in errors[0]["reason"]


def test_rejects_invalid_calendar_date_and_contradiction_in_patch():
    req = RepairRequest(
        repair_id="date_sec_001",
        targets=[RepairTarget(entity_type="experience", entity_index=0, fields=["start_date", "end_date"], reason="missing")],
        source_context="Dates: 30/02/2023 - 2024-01",
        original_text="Dates: 30/02/2023 - 2024-01",
    )
    resp = RepairResponse(
        repair_id=req.repair_id,
        patches=[
            EntityPatch(
                entity_type="experience",
                entity_index=0,
                fields=[
                    FieldPatch(
                        field="start_date",
                        value="30/02/2023",
                        confidence=0.95,
                        evidence="30/02/2023",
                        is_supported_by_source=True,
                    )
                ],
            )
        ],
    )
    accepted, errors = RepairValidator.validate(resp, req)
    assert len(accepted) == 0
    assert len(errors) == 1
    assert "invalid calendar date" in errors[0]["reason"]


def test_openai_client_handles_auth_error_empty_response_and_no_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    # 1. No API key configured -> fails gracefully
    no_key_client = OpenAIRepairClient(api_key=None, client=None)
    req = _base_request()
    res_no_key = no_key_client.repair(req)
    assert len(res_no_key.patches) == 0
    assert len(res_no_key.unresolved) == 1
    assert "unavailable" in (res_no_key.unresolved[0].reason or "").lower()

    # 2. Auth error (401/403) -> does not burn retries, fails safely
    mock_auth_fail = MagicMock()
    mock_auth_fail.chat.completions.create.side_effect = RuntimeError("401 Incorrect API key provided")
    client_auth = OpenAIRepairClient(client=mock_auth_fail)
    res_auth = client_auth.repair(req)
    assert len(res_auth.patches) == 0
    assert mock_auth_fail.chat.completions.create.call_count == 1
    assert "401" in (res_auth.unresolved[0].reason or "")

    # 3. Empty response -> fails safely
    mock_empty = MagicMock()
    empty_resp = MagicMock()
    empty_msg = MagicMock()
    empty_msg.content = "   "
    empty_choice = MagicMock()
    empty_choice.message = empty_msg
    empty_resp.choices = [empty_choice]
    mock_empty.chat.completions.create.return_value = empty_resp
    client_empty = OpenAIRepairClient(client=mock_empty)
    res_empty = client_empty.repair(req)
    assert len(res_empty.patches) == 0
    assert len(res_empty.unresolved) >= 1


def test_patch_applier_enforces_authorization_and_preserves_existing():
    resume = CanonicalResume(
        profile=Profile(full_name="Jane Doe", contact=Contact(email="jane@example.com", location=None)),
        experience=[Experience(company=None, role="Senior Backend Engineer", confidence=0.9)],
    )
    req = _base_request()
    # Force-pass an unauthorized patch straight to apply_patches to verify defense-in-depth
    unauthorized_patch = EntityPatch(
        entity_type="profile",
        entity_index=None,
        action="update",
        fields=[
            FieldPatch(
                field="full_name",
                value="Hijacked Name",
                confidence=0.99,
                evidence="Jane Doe",
                is_supported_by_source=True,
            )
        ],
    )
    resp = RepairResponse(repair_id=req.repair_id, patches=[unauthorized_patch])
    updated = apply_patches(resume, resp, req, accepted_patches=[unauthorized_patch], validation_errors=[])
    assert updated.profile.full_name == "Jane Doe"
    assert updated.metadata["ai_used"] is False
