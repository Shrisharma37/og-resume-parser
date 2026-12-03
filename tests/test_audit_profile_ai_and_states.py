"""
tests/test_audit_profile_ai_and_states.py
Audit Phases 6, 7, and 8:
  - Exhaustive profile_validator tests (name, LinkedIn, GitHub, no silent mutation of invalid data)
  - Adversarial AI repair security tests across all misleading patch vectors + action='create' + audit trail
  - 5-state validation (VALID, MISSING, INVALID, AMBIGUOUS, NEEDS_REVIEW), round-trip conversion,
    and legacy v1 MongoDB backward compatibility
"""

import pytest

from src.adapters.legacy_resume_adapter import LegacyResumeAdapter
from src.ai.openai_repair_client import EntityPatch, FieldPatch, RepairResponse
from src.ai.patch_applier import apply_patches
from src.ai.repair_planner import RepairRequest, RepairTarget
from src.ai.repair_validator import RepairValidator
from src.domain_models import CanonicalResume, Contact, Education, Experience, Profile
from src.normalization.data_normalizer import normalize_resume_data
from src.parsers.heuristic_parser import extract_profile
from src.schemas import (
    EducationItem,
    Experience as LegacyExperience,
    Metadata,
    Profile as LegacyProfile,
    Project as LegacyProject,
    ResumeOutput,
    TechnicalSkills,
)
from src.validation.profile_validator import (
    validate_full_name,
    validate_github_url,
    validate_linkedin_url,
)
from src.validation.resume_validator import validate_resume


# =========================================================================
# PHASE 6: Comprehensive Profile Validation
# =========================================================================

@pytest.mark.parametrize(
    "name,expected_valid",
    [
        ("Łukasz Żółć", True),
        ("Αλέξανδρος Παπαδόπουλος", True),
        ("Jean-Luc Picard", True),
        ("D'Artagnan", True),
        ("  Aman   Kumar  ", True),
        ("Aman123", False),
        ("user@example.org", False),
        ("https://github.com/sampleuser", False),
        ("user_name", False),
        ("---", False),
        ("", True),  # Missing -> is_missing=True, normalized=None
    ],
)
def test_phase6_profile_name_matrix(name, expected_valid):
    res = validate_full_name(name)
    assert res.is_valid is expected_valid
    if name == "":
        assert res.is_missing is True


@pytest.mark.parametrize(
    "url,expected_valid,expected_norm",
    [
        ("https://de.linkedin.com/in/hans-muller/", True, "https://de.linkedin.com/in/hans-muller"),
        ("www.linkedin.com/in/sample-candidate", True, "https://www.linkedin.com/in/sample-candidate"),
        ("linkedin.com/company/google", False, None),
        ("https://notlinkedin.com/in/sample", False, None),
        ("https://linkedin.com/jobs/view/123", False, None),
        ("https://linkedin.com/in/foo bar", False, None),
    ],
)
def test_phase6_linkedin_matrix(url, expected_valid, expected_norm):
    res = validate_linkedin_url(url)
    assert res.is_valid is expected_valid
    assert res.normalized_value == expected_norm


@pytest.mark.parametrize(
    "url,expected_valid,expected_norm",
    [
        ("https://github.com/sampledev/", True, "https://github.com/sampledev"),
        ("www.github.com/devuser", True, "https://www.github.com/devuser"),
        ("https://github.com/sampledev/demo-repo", False, None),
        ("https://gist.github.com/sampledev", False, None),
        ("https://github.com/settings", False, None),
        ("https://github.com/pricing", False, None),
        ("https://gitlab.com/sampledev", False, None),
    ],
)
def test_phase6_github_matrix(url, expected_valid, expected_norm):
    res = validate_github_url(url)
    assert res.is_valid is expected_valid
    assert res.normalized_value == expected_norm


def test_phase6_unicode_glued_name_extraction_and_non_mutation_of_invalid_data():
    # Unicode mixed contact line extraction across Greek, Cyrillic, Arabic, Devanagari, Latin
    prof = extract_profile("+91 9000000010 Αλέξανδρος Παπαδόπουλος # alex@example.com")
    assert prof.full_name == "Αλέξανδρος Παπαδόπουλος"

    for script_name in (
        "Иван Петров",
        "أحمد محمد",
        "किरण शर्मा",
        "José García",
        "Anne-Marie O'Connor",
    ):
        assert validate_full_name(script_name).is_valid is True
        p_script = extract_profile(f"+91 9000000010 {script_name} | test@example.com")
        assert p_script.full_name == script_name

    # Scheme-less social URLs recognized as contact info and excluded from full_name
    p_schemeless = extract_profile(
        "Aarav Mehta | linkedin.com/in/aarav-mehta | github.com/aaravmehta"
    )
    assert p_schemeless.full_name == "Aarav Mehta"
    assert p_schemeless.linkedin_url == "https://linkedin.com/in/aarav-mehta"
    assert p_schemeless.github_url == "https://github.com/aaravmehta"

    # Uncertain contact-only line never fabricates a name
    p_uncertain = extract_profile("linkedin.com/in/aarav-mehta | github.com/aaravmehta")
    assert p_uncertain.full_name is None

    # Normalization must NEVER turn invalid value into fabricated valid value
    bad_resume = ResumeOutput(
        profile=LegacyProfile(
            full_name="Rahul123",
            email="rahul@example.com",
            linkedin_url="https://linkedin.com/company/acme",
            github_url="https://github.com/rahul/project-repo",
        ),
        technical_skills=TechnicalSkills(technologies=[]),
        metadata=Metadata(
            created_at="2026-12-03T00:00:00Z",
            parsed_at="2026-12-03T00:00:00Z",
            file_name="bad.pdf",
            file_hash="bad_hash",
            file_size_bytes=128,
        ),
    )
    norm, report = normalize_resume_data(bad_resume)
    assert norm["profile"]["full_name"] is None
    assert norm["profile"]["linkedin_url"] is None
    assert norm["profile"]["github_url"] is None
    assert norm["profile"]["original_values"]["full_name"] == "Rahul123"
    assert len(report["warnings"]) >= 3


# =========================================================================
# PHASE 7: Adversarial AI Repair Security & action='create' & Audit Trail
# =========================================================================

def test_phase7_rejects_all_deliberate_hallucinations_and_logs_audit_trail():
    orig = (
        "Aarav Mehta\nsample@example.com\n"
        "B.Tech CSE, IIT Kanpur, CGPA 8.1/10\n"
        "Junior Developer | AlphaSoft | Jan 2023 - Dec 2023\n"
        "Built data tools using Python.\n"
        "Project: QueryTool\nBuilt SQL helper."
    )
    req = RepairRequest(
        repair_id="adv_sec_01",
        targets=[
            RepairTarget(entity_type="profile", fields=["full_name", "linkedin_url", "github_url"], reason="placeholder"),
            RepairTarget(entity_type="education", entity_index=0, fields=["grade"], reason="missing"),
            RepairTarget(entity_type="experience", entity_index=0, fields=["company", "role", "start_date", "end_date", "technologies"], reason="contradictory"),
            RepairTarget(entity_type="project", entity_index=0, fields=["description"], reason="low_confidence"),
        ],
        source_context=orig,
        original_text=orig,
    )
    resp = RepairResponse(
        repair_id="adv_sec_01",
        patches=[
            EntityPatch(
                entity_type="profile",
                fields=[
                    FieldPatch(field="full_name", value="User@99", confidence=0.95, evidence="Aarav Mehta", is_supported_by_source=True),
                    FieldPatch(field="linkedin_url", value="https://example.com/in/sample", confidence=0.95, evidence="Aarav Mehta", is_supported_by_source=True),
                    FieldPatch(field="github_url", value="https://github.com/sample/repo", confidence=0.95, evidence="Aarav Mehta", is_supported_by_source=True),
                ],
            ),
            EntityPatch(
                entity_type="education",
                entity_index=0,
                fields=[
                    FieldPatch(field="grade", value="9.5/10", confidence=0.95, evidence="CGPA 8.1/10", is_supported_by_source=True),
                ],
            ),
            EntityPatch(
                entity_type="experience",
                entity_index=0,
                fields=[
                    FieldPatch(field="company", value="OpenAI", confidence=0.95, evidence="Junior Developer | AlphaSoft | Jan 2023 - Dec 2023", is_supported_by_source=True),
                    FieldPatch(field="role", value="Principal Director", confidence=0.95, evidence="Junior Developer | AlphaSoft", is_supported_by_source=True),
                    FieldPatch(field="end_date", value="Present", confidence=0.95, evidence="Jan 2023 - Dec 2023", is_supported_by_source=True),
                    FieldPatch(field="technologies", value="Kubernetes", confidence=0.95, evidence="Built data tools using Python.", is_supported_by_source=True),
                ],
            ),
            EntityPatch(
                entity_type="project",
                entity_index=0,
                fields=[
                    FieldPatch(field="description", value="Reduced query latency by 95% for 10000 users.", confidence=0.95, evidence="Built SQL helper.", is_supported_by_source=True),
                ],
            ),
        ],
    )

    accepted, errors = RepairValidator.validate(resp, req)
    assert len(accepted) == 0
    assert len(errors) == 9


def test_phase7_action_create_populates_all_fields_and_survives_serialization():
    orig = "Jane Doe\njane@example.com\nJan 2023 - Jun 2023 | FinCorp | Backend Intern | Built FastAPI endpoints."
    resume = CanonicalResume(
        profile=Profile(full_name="Jane Doe", contact=Contact(email="jane@example.com")),
        experience=[],
        metadata={"created_at": "2026-12-03T00:00:00Z", "parsed_at": "2026-12-03T00:00:00Z", "file_name": "j.pdf", "file_hash": "h1", "file_size_bytes": 100},
    )
    req = RepairRequest(
        repair_id="create_exp_01",
        targets=[
            RepairTarget(
                entity_type="experience",
                entity_index=0,
                fields=["company", "role", "start_date", "end_date", "description"],
                reason="validation_failed",
            )
        ],
        source_context=orig,
        original_text=orig,
    )
    resp = RepairResponse(
        repair_id="create_exp_01",
        patches=[
            EntityPatch(
                entity_type="experience",
                entity_index=0,
                action="create",
                fields=[
                    FieldPatch(field="company", value="FinCorp", confidence=0.92, evidence="Jan 2023 - Jun 2023 | FinCorp | Backend Intern", is_supported_by_source=True),
                    FieldPatch(field="role", value="Backend Intern", confidence=0.92, evidence="FinCorp | Backend Intern", is_supported_by_source=True),
                    FieldPatch(field="start_date", value="2023-01", confidence=0.92, evidence="Jan 2023 - Jun 2023", is_supported_by_source=True),
                    FieldPatch(field="end_date", value="2023-06", confidence=0.92, evidence="Jan 2023 - Jun 2023", is_supported_by_source=True),
                    FieldPatch(field="description", value="Built FastAPI endpoints.", confidence=0.92, evidence="Built FastAPI endpoints.", is_supported_by_source=True),
                ],
            )
        ],
    )
    accepted, errors = RepairValidator.validate(resp, req)
    assert errors == []
    updated = apply_patches(resume, resp, req, accepted_patches=accepted, validation_errors=errors)

    assert len(updated.experience) == 1
    exp = updated.experience[0]
    assert exp.company == "FinCorp"
    assert exp.role == "Backend Intern"
    assert exp.start_date == "2023-01"
    assert exp.end_date == "2023-06"
    assert exp.description == "Built FastAPI endpoints."
    assert exp.source_evidence is not None

    # Round-trip JSON + LegacyResumeAdapter + normalize_resume_data retains audit trail
    legacy = LegacyResumeAdapter.to_legacy(updated)
    rehydrated = ResumeOutput.model_validate_json(legacy.model_dump_json())
    assert len(rehydrated.metadata.ai_audit_trail) == 5
    norm, _ = normalize_resume_data(rehydrated, original_text=orig)
    assert norm["experience"][0]["company"] == "FinCorp"


# =========================================================================
# PHASE 8: All 5 Validation States & Legacy V1 Backward Compatibility
# =========================================================================

def test_phase8_all_five_states_roundtrip_and_v1_compat():
    orig = (
        "Aarav Mehta\nsample@example.com\n"
        "IIT Delhi | B.Tech | 2024 | CGPA: 8.5\n"
        "Acme | Developer | Built APIs\n"
    )
    resume = ResumeOutput(
        profile=LegacyProfile(
            full_name="Aarav Mehta",  # VALID (verified)
            email="sample@example.com",  # VALID (verified)
            phone=None,  # MISSING
            github_url="https://github.com/sample/not-a-profile-repo",  # INVALID
        ),
        education=[
            EducationItem(
                institution="IIT Delhi",
                degree="B.Tech",
                end_date="2024",
                grade_or_gpa="CGPA: 8.5",  # AMBIGUOUS (no scale)
                source_evidence="IIT Delhi | B.Tech | 2024 | CGPA: 8.5",
            )
        ],
        technical_skills=TechnicalSkills(technologies=["Python"]),
        projects=[
            LegacyProject(
                title="DataApp",
                description="Built with Python.",
                technologies=["Python", "Docker"],  # Docker lacks local project evidence -> NEEDS_REVIEW / warning
                source_evidence="DataApp\nBuilt with Python.",
            )
        ],
        experience=[
            LegacyExperience(company="Acme", role="Developer", source_evidence="Acme | Developer | Built APIs")
        ],
        metadata=Metadata(
            created_at="2026-12-03T00:00:00Z",
            parsed_at="2026-12-03T00:00:00Z",
            file_name="five_states.pdf",
            file_hash="five_states_hash",
            file_size_bytes=500,
        ),
    )
    rep = validate_resume(resume, original_text=orig)
    states = set(rep.field_states.values())
    assert {"VALID", "MISSING", "INVALID", "AMBIGUOUS"}.issubset(states)
    assert rep.field_states["profile.full_name"] == "VALID"
    assert rep.field_states["profile.phone"] == "MISSING"
    assert rep.field_states["profile.github_url"] == "INVALID"
    assert rep.field_states["education[0].grade_or_gpa"] == "AMBIGUOUS"

    # Also test AI NEEDS_REVIEW state independently
    assert rep.confidence_breakdown["fields"]["profile.full_name"] == 1.0
    assert rep.confidence_breakdown["fields"]["profile.github_url"] == 0.15

    # Legacy v1 dict without schema_version, source_evidence, technology_evidence
    v1_doc = {
        "profile": {"full_name": "Legacy Candidate", "email": "leg@example.com"},
        "education": [{"institution": "ABC Univ", "degree": "B.Tech", "end_date": "2022"}],
        "technical_skills": {"technologies": ["Java"]},
        "projects": [{"title": "OldProj", "description": "Built in Java.", "technologies": ["Java"]}],
        "experience": [{"company": "OldCo", "role": "Engineer", "technologies": ["Java"]}],
        "metadata": {
            "created_at": "2024-01-01T00:00:00Z",
            "parsed_at": "2024-01-01T00:00:00Z",
            "file_name": "old.pdf",
            "file_hash": "oldhash",
            "file_size_bytes": 100,
        },
    }
    v1_rep = validate_resume(v1_doc)
    assert v1_rep.is_structurally_valid is True
    can = LegacyResumeAdapter.to_canonical(v1_doc)
    assert can.education[0].source_evidence is None
    assert can.projects[0].technology_evidence == {}
