"""
Regression tests for:
1. Issue 1: Preventing project.role over-repair when no role is present and rejecting
   descriptive bullets, technology names, or unsupported project roles.
2. Issue 2: Preserving technical_skills.skill_details across Legacy <-> Canonical
   round-trips and unrelated AI repair patches.
"""

from __future__ import annotations

import pytest

from src.adapters.legacy_resume_adapter import LegacyResumeAdapter
from src.ai.openai_repair_client import EntityPatch, FieldPatch, RepairResponse
from src.ai.patch_applier import apply_patches
from src.ai.repair_planner import RepairPlanner, RepairRequest, RepairTarget
from src.ai.repair_validator import RepairValidator
from src.domain_models import CanonicalResume, Contact, Profile, Project as CanonicalProject
from src.schemas import (
    Metadata,
    Profile as LegacyProfile,
    Project as LegacyProject,
    ResumeOutput,
    TechnicalSkills,
)


# =========================================================================
# ISSUE 1: Project Role Over-Repair Safeguards
# =========================================================================


def test_planner_does_not_request_project_role_for_descriptive_bullet_only():
    """Missing role with only a descriptive bullet must NOT trigger a project.role repair target."""
    resume = CanonicalResume(
        profile=Profile(
            full_name="Rohan Verma",
            contact=Contact(email="rohan.verma@example.com", location="Austin, TX"),
            summary="Backend Engineer focused on distributed APIs and relational storage systems.",
        ),
        projects=[
            CanonicalProject(
                title="LedgerFlow — Transaction Audit Engine",
                role=None,
                description="Built event ingestion pipelines in Go and PostgreSQL.",
                technologies=["Go", "PostgreSQL"],
                confidence=1.0,
                source_evidence=(
                    "LedgerFlow · Transaction Audit Engine\n"
                    "• Built event ingestion pipelines in Go and PostgreSQL."
                ),
            )
        ],
    )
    raw_text = (
        "PROJECTS\n"
        "LedgerFlow · Transaction Audit Engine\n"
        "• Built event ingestion pipelines in Go and PostgreSQL."
    )
    req = RepairPlanner.plan_repairs(resume, raw_text=raw_text, unresolved_blocks={})
    assert req is None


def test_planner_does_not_treat_hyphenated_role_based_as_project_role():
    """Compounds like 'role-based access control' must NOT trigger project.role repair."""
    resume = CanonicalResume(
        profile=Profile(
            full_name="Neha Sharma",
            contact=Contact(email="neha@example.com", location="Pune, India"),
            summary="Backend developer experienced in Django authentication systems.",
        ),
        projects=[
            CanonicalProject(
                title="AccessGate",
                role=None,
                description="Implemented user authentication with login, signup, and role-based access control.",
                technologies=["Authentication"],
                confidence=1.0,
                source_evidence=(
                    "AccessGate\n"
                    "• Implemented user authentication with login, signup, and role-based access control."
                ),
            )
        ],
    )
    req = RepairPlanner.plan_repairs(resume, raw_text=resume.projects[0].source_evidence or "", unresolved_blocks={})
    assert req is None


def test_planner_and_validator_support_explicit_legitimate_project_roles():
    """Explicitly stated roles (Backend Developer, ML Engineer, Project Lead) are planned & accepted."""
    cases = [
        ("LedgerFlow | Role: Backend Developer\n• Built ingestion pipelines.", "Backend Developer", "Role: Backend Developer"),
        ("VisionBot (ML Engineer)\n• Trained object detection models.", "ML Engineer", "VisionBot (ML Engineer)"),
        ("GridMonitor — Project Lead\n• Coordinated 4 engineers.", "Project Lead", "GridMonitor — Project Lead"),
    ]
    for idx, (ev_block, expected_role, evidence_quote) in enumerate(cases):
        resume = CanonicalResume(
            profile=Profile(
                full_name="Jane Doe",
                contact=Contact(email="jane@example.com", location="Austin, TX"),
                summary="Experienced software engineer building production systems and data pipelines.",
            ),
            projects=[
                CanonicalProject(
                    title="Sample Project",
                    role=None,
                    description="Built production services and APIs.",
                    technologies=["Python"],
                    confidence=1.0,
                    source_evidence=ev_block,
                )
            ],
        )
        req = RepairPlanner.plan_repairs(resume, raw_text=ev_block, unresolved_blocks={})
        assert req is not None, f"Case {idx} failed to plan explicit role"
        proj_targets = [t for t in req.targets if t.entity_type == "project"]
        assert len(proj_targets) == 1
        assert "role" in proj_targets[0].fields

        resp = RepairResponse(
            repair_id=req.repair_id,
            patches=[
                EntityPatch(
                    entity_type="project",
                    entity_index=0,
                    action="update",
                    fields=[
                        FieldPatch(
                            field="role",
                            value=expected_role,
                            confidence=0.92,
                            evidence=evidence_quote,
                            is_supported_by_source=True,
                        )
                    ],
                )
            ],
        )
        accepted, errors = RepairValidator.validate(resp, req)
        assert errors == []
        assert len(accepted) == 1
        assert accepted[0].fields[0].value == expected_role


@pytest.mark.parametrize(
    "bad_value,bad_evidence,expected_err_sub",
    [
        (
            "Built event ingestion pipelines in Go and PostgreSQL.",
            "• Built event ingestion pipelines in Go and PostgreSQL.",
            "duplicates project description",
        ),
        (
            "Go",
            "Built event ingestion pipelines in Go and PostgreSQL.",
            "technology name",
        ),
        (
            "Go, PostgreSQL",
            "Languages: Go, PostgreSQL",
            "technology name",
        ),
        (
            "LedgerFlow — Transaction Audit Engine",
            "LedgerFlow — Transaction Audit Engine",
            "duplicates project title",
        ),
        (
            "Backend Developer",
            "Built event ingestion pipelines in Go and PostgreSQL.",
            "not supported by evidence",
        ),
    ],
)
def test_validator_rejects_description_tech_title_or_unsupported_project_role(
    bad_value, bad_evidence, expected_err_sub
):
    """Validator rejects project roles copying description, bullet verbs, tech names, title, or ungrounded roles."""
    corpus = (
        "LedgerFlow — Transaction Audit Engine\n"
        "• Built event ingestion pipelines in Go and PostgreSQL.\n"
        "LedgerFlow · Transaction Audit Engine\n"
        "Languages: Go, PostgreSQL\n"
    )
    req = RepairRequest(
        repair_id="proj_role_guard_01",
        targets=[
            RepairTarget(
                entity_type="project",
                entity_index=0,
                fields=["role"],
                reason="missing",
                current_value={
                    "title": "LedgerFlow — Transaction Audit Engine",
                    "role": None,
                    "existing_description": "Built event ingestion pipelines in Go and PostgreSQL.",
                },
                heuristic_confidence=1.0,
            )
        ],
        source_context=corpus,
        original_text=corpus,
    )
    resp = RepairResponse(
        repair_id=req.repair_id,
        patches=[
            EntityPatch(
                entity_type="project",
                entity_index=0,
                action="update",
                fields=[
                    FieldPatch(
                        field="role",
                        value=bad_value,
                        confidence=0.95,
                        evidence=bad_evidence,
                        is_supported_by_source=True,
                    )
                ],
            )
        ],
    )
    accepted, errors = RepairValidator.validate(resp, req)
    assert accepted == []
    assert len(errors) == 1
    assert expected_err_sub in errors[0]["reason"]


def test_existing_valid_project_role_remains_unchanged():
    """An existing verified project.role must neither be planned for overwrite nor modified."""
    resume = CanonicalResume(
        profile=Profile(
            full_name="Jane Doe",
            contact=Contact(email="jane@example.com", location="Austin, TX"),
            summary="Experienced software engineer focused on distributed systems.",
        ),
        projects=[
            CanonicalProject(
                title="StreamEngine",
                role="Backend Developer",
                description="Built event ingestion pipelines in Go and PostgreSQL.",
                technologies=["Go", "PostgreSQL"],
                confidence=1.0,
                source_evidence="StreamEngine | Role: Backend Developer\n• Built event ingestion pipelines in Go and PostgreSQL.",
            )
        ],
    )
    req = RepairPlanner.plan_repairs(
        resume,
        raw_text="StreamEngine | Role: Backend Developer\n• Built event ingestion pipelines in Go and PostgreSQL.",
        unresolved_blocks={},
    )
    assert req is None

    # Even if an adversarial request targets project.role when already set with high confidence
    forced_req = RepairRequest(
        repair_id="protect_proj_role",
        targets=[
            RepairTarget(
                entity_type="project",
                entity_index=0,
                fields=["role"],
                reason="low_confidence",
                current_value={"title": "StreamEngine", "role": "Backend Developer"},
                heuristic_confidence=0.95,
            )
        ],
        source_context="StreamEngine | Role: Project Lead",
        original_text="StreamEngine | Role: Project Lead",
    )
    resp = RepairResponse(
        repair_id="protect_proj_role",
        patches=[
            EntityPatch(
                entity_type="project",
                entity_index=0,
                action="update",
                fields=[
                    FieldPatch(
                        field="role",
                        value="Project Lead",
                        confidence=0.99,
                        evidence="StreamEngine | Role: Project Lead",
                        is_supported_by_source=True,
                    )
                ],
            )
        ],
    )
    accepted, errors = RepairValidator.validate(resp, forced_req)
    assert accepted == []
    assert len(errors) == 1
    assert "protected deterministic field" in errors[0]["reason"]


# =========================================================================
# ISSUE 2: technical_skills.skill_details Preservation Across Round-Trips
# =========================================================================


def _sample_seven_skill_details():
    skills = [
        ("Docker", "cloud_devops", 0.75, "Frameworks & Infrastructure: FastAPI, Docker, PostgreSQL, Git", 38, 44),
        ("FastAPI", "frameworks_libraries", 0.75, "Frameworks & Infrastructure: FastAPI, Docker, PostgreSQL, Git", 29, 36),
        ("Git", "developer_tools", 0.75, "Frameworks & Infrastructure: FastAPI, Docker, PostgreSQL, Git", 58, 61),
        ("Go", "languages", 0.85, "Languages: Python, Go, SQL", 19, 21),
        ("PostgreSQL", "databases", 0.75, "Frameworks & Infrastructure: FastAPI, Docker, PostgreSQL, Git", 46, 56),
        ("Python", "languages", 0.85, "Languages: Python, Go, SQL", 11, 17),
        ("SQL", "languages", 0.85, "Languages: Python, Go, SQL", 23, 26),
    ]
    return [
        {
            "canonical_name": name,
            "category": cat,
            "confidence": conf,
            "match_type": "explicit",
            "proficiency": "advanced" if name == "Python" else "intermediate",
            "provenance": {"source": "deterministic_skills_parser", "verified": True},
            "evidence": [
                {
                    "text": ev_text,
                    "source_section": "skills",
                    "match_type": "explicit",
                    "page": 1,
                    "start": start,
                    "end": end,
                }
            ],
        }
        for name, cat, conf, ev_text, start, end in skills
    ]


def _make_legacy_resume(skill_details):
    return ResumeOutput(
        profile=LegacyProfile(
            full_name="Rohan Verma",
            email="rohan.verma@example.com",
            location="Austin, TX",
            summary="Backend Engineer focused on distributed APIs and relational storage systems.",
        ),
        education=[],
        technical_skills=TechnicalSkills(
            technologies=["Docker", "FastAPI", "Git", "Go", "PostgreSQL", "Python", "SQL"],
            skill_evidence={
                "Docker": "Frameworks & Infrastructure: FastAPI, Docker, PostgreSQL, Git",
                "FastAPI": "Frameworks & Infrastructure: FastAPI, Docker, PostgreSQL, Git",
                "Git": "Frameworks & Infrastructure: FastAPI, Docker, PostgreSQL, Git",
                "Go": "Languages: Python, Go, SQL",
                "PostgreSQL": "Frameworks & Infrastructure: FastAPI, Docker, PostgreSQL, Git",
                "Python": "Languages: Python, Go, SQL",
                "SQL": "Languages: Python, Go, SQL",
            },
            skill_details=skill_details,
        ),
        projects=[
            LegacyProject(
                title="LedgerFlow",
                name="LedgerFlow",
                role=None,
                description="Built pipelines in Go.",
                technologies=["Go"],
                source_evidence="LedgerFlow | Role: Backend Developer",
            )
        ],
        experience=[],
        certifications=[],
        achievements=[],
        metadata=Metadata(
            created_at="2026-12-03T00:00:00Z",
            parsed_at="2026-12-03T00:00:00Z",
            file_name="syn_01.pdf",
            file_hash="abc123",
            file_size_bytes=1024,
        ),
    )


def test_seven_skill_details_survive_canonical_legacy_round_trip():
    """All 7 skill_details entries and their categories, confidence, proficiency, evidence, and provenance survive round-trip."""
    orig_details = _sample_seven_skill_details()
    legacy_in = _make_legacy_resume(orig_details)

    canonical = LegacyResumeAdapter.to_canonical(legacy_in)
    restored = LegacyResumeAdapter.to_legacy(canonical)

    assert len(restored.technical_skills.skill_details) == 7
    assert restored.technical_skills.technologies == legacy_in.technical_skills.technologies
    assert restored.technical_skills.skill_evidence == legacy_in.technical_skills.skill_evidence

    restored_by_name = {d["canonical_name"]: d for d in restored.technical_skills.skill_details}
    assert len(restored_by_name) == 7  # Zero duplicates

    py = restored_by_name["Python"]
    assert py["category"] == "languages"
    assert py["confidence"] == 0.85
    assert py["match_type"] == "explicit"
    assert py["proficiency"] == "advanced"
    assert py["provenance"] == {"source": "deterministic_skills_parser", "verified": True}
    assert py["evidence"][0]["start"] == 11
    assert py["evidence"][0]["end"] == 17
    assert py["evidence"][0]["page"] == 1


def test_skill_details_survive_unrelated_project_role_patch():
    """Applying an AI patch to project.role preserves all 7 skill_details entries intact."""
    orig_details = _sample_seven_skill_details()
    legacy_in = _make_legacy_resume(orig_details)
    canonical = LegacyResumeAdapter.to_canonical(legacy_in)

    req = RepairRequest(
        repair_id="proj_role_only",
        targets=[
            RepairTarget(
                entity_type="project",
                entity_index=0,
                fields=["role"],
                reason="missing",
                current_value={"title": "LedgerFlow", "role": None, "existing_description": "Built pipelines in Go."},
                heuristic_confidence=1.0,
            )
        ],
        source_context="LedgerFlow | Role: Backend Developer",
        original_text="LedgerFlow | Role: Backend Developer",
    )
    accepted = [
        EntityPatch(
            entity_type="project",
            entity_index=0,
            action="update",
            fields=[
                FieldPatch(
                    field="role",
                    value="Backend Developer",
                    confidence=0.95,
                    evidence="LedgerFlow | Role: Backend Developer",
                    is_supported_by_source=True,
                )
            ],
        )
    ]
    resp = RepairResponse(repair_id="proj_role_only", patches=accepted)
    canonical = apply_patches(canonical, resp, req, accepted_patches=accepted, validation_errors=[])
    repaired_legacy = LegacyResumeAdapter.to_legacy(canonical)

    assert repaired_legacy.projects[0].role == "Backend Developer"
    assert len(repaired_legacy.technical_skills.skill_details) == 7
    assert repaired_legacy.technical_skills.technologies == legacy_in.technical_skills.technologies
    assert repaired_legacy.technical_skills.skill_evidence == legacy_in.technical_skills.skill_evidence


def test_empty_skill_details_remain_empty_after_round_trip():
    """If technical_skills.skill_details was originally empty, round-tripping keeps it empty."""
    legacy_in = _make_legacy_resume(skill_details=[])
    canonical = LegacyResumeAdapter.to_canonical(legacy_in)
    restored = LegacyResumeAdapter.to_legacy(canonical)

    assert restored.technical_skills.skill_details == []
    assert restored.technical_skills.technologies == legacy_in.technical_skills.technologies
    assert restored.technical_skills.skill_evidence == legacy_in.technical_skills.skill_evidence


# =========================================================================
# TASK 1 (Phase 4): False-Positive Location Repair Planning Guard
# =========================================================================


@pytest.mark.parametrize(
    "header_skills",
    [
        "PyTorch, Scikit-Learn",
        "Python, Django, PostgreSQL",
        "Python, Go, SQL\nFrameworks: FastAPI, Docker",
        "Technical Skills\nPandas, NumPy, SQL, OpenCV\nDocker, Git, ChromaDB",
        "Computer Vision, ML\nDeep Learning, DL",
        "Algorithms, Data Structures",
        "login, signup",
    ],
)
def test_planner_rejects_skill_lists_and_isolated_comma_phrases_for_location(header_skills):
    """Skill lists, tech abbreviations, and arbitrary comma phrases must NOT trigger profile.location repair."""
    resume = CanonicalResume(
        profile=Profile(
            full_name="Ananya Nair",
            contact=Contact(email="ananya.nair@example.org", location=None),
            summary="Machine learning engineer experienced in NLP and document retrieval pipelines.",
        ),
    )
    raw_text = f"Ananya Nair | ML & NLP Engineer\nananya.nair@example.org\n{header_skills}\n"
    req = RepairPlanner.plan_repairs(resume, raw_text=raw_text, unresolved_blocks={})
    assert req is None


@pytest.mark.parametrize(
    "valid_location_line",
    [
        "Aarav Sharma\naav@example.com | Bhopal, MP | +91 9000000001",
        "Rohan Verma\nrohan@example.com | Austin, TX",
        "Jane Doe\njane@example.com | London, UK",
        "Location: Bengaluru, India",
        "Kiran Kulkarni\nSeattle, WA",
    ],
)
def test_planner_preserves_valid_explicit_location_signals(valid_location_line):
    """Genuine location signals (Bhopal, MP; Austin, TX; London, UK; etc.) must still trigger missing location repair."""
    resume = CanonicalResume(
        profile=Profile(
            full_name="Candidate Name",
            contact=Contact(email="candidate@example.com", location=None),
            summary="Senior backend engineer with 5 years of production Python systems experience.",
        ),
    )
    req = RepairPlanner.plan_repairs(resume, raw_text=valid_location_line, unresolved_blocks={})
    assert req is not None
    assert any(t.entity_type == "profile" and "location" in t.fields for t in req.targets)
