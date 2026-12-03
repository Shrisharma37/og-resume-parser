"""
tests/test_anti_hallucination.py
Adversarial anti-hallucination tests verifying:
  - Missing data returns null/empty rather than AI guesses
  - Contradictory dates and fabricated "Present" dates are rejected
  - Incorrect company names, numeric grade mismatches, and spoofed evidence snippets fail validation
  - Unsupported/aspirational skills and fabricated project descriptions/metrics are blocked
  - High confidence alone is NEVER treated as proof without verbatim evidence
  - Audit trail records accepted and rejected suggestions with reasons and evidence
"""

from src.ai.openai_repair_client import EntityPatch, FieldPatch, RepairResponse
from src.ai.patch_applier import apply_patches
from src.ai.repair_planner import RepairRequest, RepairTarget
from src.ai.repair_validator import RepairValidator
from src.domain_models import CanonicalResume, Contact, Education, Experience, Profile, Project
from src.orchestrator import ProcessingMode, ResumeParserOrchestrator
from src.validation.resume_validator import validate_resume


def test_rejects_fabricated_present_date_and_contradictory_dates():
    orig = "Acme Labs | Backend Intern | Jan 2024 - Mar 2024\nBuilt REST services in Python."
    req = RepairRequest(
        repair_id="anti_hal_dates",
        targets=[
            RepairTarget(
                entity_type="experience",
                entity_index=0,
                fields=["start_date", "end_date"],
                reason="missing",
            )
        ],
        source_context=orig,
        original_text=orig,
    )

    # 1. AI fabricates "Present" even though resume clearly ended Mar 2024 (no ongoing marker)
    resp_fabricated_present = RepairResponse(
        repair_id="anti_hal_dates",
        patches=[
            EntityPatch(
                entity_type="experience",
                entity_index=0,
                fields=[
                    FieldPatch(
                        field="end_date",
                        value="Present",
                        confidence=0.96,
                        evidence="Acme Labs | Backend Intern | Jan 2024 - Mar 2024",
                        is_supported_by_source=True,
                    )
                ],
            )
        ],
    )
    accepted, errors = RepairValidator.validate(resp_fabricated_present, req)
    assert len(accepted) == 0
    assert len(errors) == 1
    assert "not supported by evidence" in errors[0]["reason"]

    # 2. Contradictory date sequence
    resp_inverted = RepairResponse(
        repair_id="anti_hal_dates",
        patches=[
            EntityPatch(
                entity_type="experience",
                entity_index=0,
                fields=[
                    FieldPatch(field="start_date", value="2024", confidence=0.95, evidence="Jan 2024", is_supported_by_source=True),
                    FieldPatch(field="end_date", value="2023", confidence=0.95, evidence="Jan 2024 - Mar 2024", is_supported_by_source=True),
                ],
            )
        ],
    )
    accepted2, errors2 = RepairValidator.validate(resp_inverted, req)
    assert len(accepted2) == 0
    assert any("start_date exceeds end_date" in e["reason"] for e in errors2)


def test_rejects_fabricated_project_description_metrics_and_spoofed_evidence():
    orig = (
        "AI Architect\n"
        "Built an automated code review tool using FastAPI and ChromaDB."
    )
    req = RepairRequest(
        repair_id="anti_hal_proj",
        targets=[
            RepairTarget(
                entity_type="project",
                entity_index=0,
                fields=["description", "technologies"],
                reason="low_confidence",
            )
        ],
        source_context=orig,
        original_text=orig,
    )
    resp = RepairResponse(
        repair_id="anti_hal_proj",
        patches=[
            EntityPatch(
                entity_type="project",
                entity_index=0,
                fields=[
                    # Spoofs real evidence line while fabricating 10x metric & Kafka/Kubernetes claims
                    FieldPatch(
                        field="description",
                        value="Scaled microservices by 10x handling 50000 requests/sec using Kafka.",
                        confidence=0.97,
                        evidence="Built an automated code review tool using FastAPI and ChromaDB.",
                        is_supported_by_source=True,
                    ),
                    # Unsupported technology not present anywhere in source
                    FieldPatch(
                        field="technologies",
                        value="Kubernetes, GraphQL",
                        confidence=0.93,
                        evidence="Built an automated code review tool using FastAPI and ChromaDB.",
                        is_supported_by_source=True,
                    ),
                ],
            )
        ],
    )
    accepted, errors = RepairValidator.validate(resp, req)
    assert len(accepted) == 0
    assert len(errors) == 2
    reasons = " | ".join(e["reason"] for e in errors)
    assert "fabricated" in reasons
    assert "lacks supporting evidence" in reasons


def test_rejects_incorrect_company_name_mismatched_grade_and_aspirational_skill():
    orig = (
        "B.Tech CSE, IIT Delhi (CGPA 8.4/10)\n"
        "Software Intern at BetaWorks Systems\n"
        "Interested in learning Rust in the future."
    )
    req = RepairRequest(
        repair_id="anti_hal_entities",
        targets=[
            RepairTarget(entity_type="experience", entity_index=0, fields=["company", "technologies"], reason="missing"),
            RepairTarget(entity_type="education", entity_index=0, fields=["grade"], reason="missing"),
        ],
        source_context=orig,
        original_text=orig,
    )
    resp = RepairResponse(
        repair_id="anti_hal_entities",
        patches=[
            EntityPatch(
                entity_type="experience",
                entity_index=0,
                fields=[
                    # Wrong company while quoting the real BetaWorks line as evidence
                    FieldPatch(
                        field="company",
                        value="Microsoft",
                        confidence=0.95,
                        evidence="Software Intern at BetaWorks Systems",
                        is_supported_by_source=True,
                    ),
                    # Aspirational clause disguised as skill
                    FieldPatch(
                        field="technologies",
                        value="interested in learning Rust",
                        confidence=0.91,
                        evidence="Interested in learning Rust in the future.",
                        is_supported_by_source=True,
                    ),
                ],
            ),
            EntityPatch(
                entity_type="education",
                entity_index=0,
                fields=[
                    # Mismatched grade number quoting the real CGPA 8.4/10 line
                    FieldPatch(
                        field="grade",
                        value="9.9/10",
                        confidence=0.94,
                        evidence="B.Tech CSE, IIT Delhi (CGPA 8.4/10)",
                        is_supported_by_source=True,
                    )
                ],
            ),
        ],
    )

    accepted, errors = RepairValidator.validate(resp, req)
    assert len(accepted) == 0
    assert len(errors) == 3
    joined = " | ".join(e["reason"] for e in errors)
    assert "not grounded" in joined
    assert "aspirational" in joined
    assert "numbers not grounded" in joined


def test_high_confidence_weak_evidence_requires_manual_review_and_writes_audit_trail():
    orig = (
        "Ananya Sharma\n"
        "ananya@example.com | +91 9876543210\n"
        "Summary: Cloud Engineer\n"
        "Education: B.Tech, NIT Trichy, 2024\n"
        "Experience:\n"
        "Built data ingestion pipelines."
    )
    resume = CanonicalResume(
        profile=Profile(
            full_name="Ananya Sharma",
            contact=Contact(email="ananya@example.com", phone_raw="+91 9876543210"),
        ),
        education=[Education(institution="NIT Trichy", degree="B.Tech", end_date="2024")],
        experience=[Experience(company=None, role="Data Engineer", description=None, confidence=0.3)],
        projects=[],
        metadata={
            "created_at": "2026-12-03T00:00:00Z",
            "parsed_at": "2026-12-03T00:00:00Z",
            "file_name": "ananya.pdf",
            "file_hash": "hash_ananya_audit",
            "file_size_bytes": 1024,
        },
    )
    req = RepairRequest(
        repair_id="audit_req_01",
        targets=[
            RepairTarget(entity_type="experience", entity_index=0, fields=["company", "description"], reason="missing"),
        ],
        source_context=orig,
        original_text=orig,
    )
    # Description accepted via token overlap (contextual paraphrased evidence) + company rejected (hallucinated)
    resp = RepairResponse(
        repair_id="audit_req_01",
        patches=[
            EntityPatch(
                entity_type="experience",
                entity_index=0,
                fields=[
                    FieldPatch(
                        field="company",
                        value="Meta",
                        confidence=0.99,
                        evidence="Built data ingestion pipelines.",
                        is_supported_by_source=True,
                    ),
                    FieldPatch(
                        field="description",
                        value="Built data pipelines",
                        confidence=0.98,  # High confidence, but paraphrased contextual evidence!
                        evidence="Built pipelines data ingestion",  # Reordered tokens -> not exact substring
                        is_supported_by_source=True,
                    ),
                ],
            )
        ],
    )

    accepted, errors = RepairValidator.validate(resp, req)
    assert len(accepted) == 1
    assert len(errors) == 1

    updated = apply_patches(resume, resp, req, accepted_patches=accepted, validation_errors=errors)
    assert updated.metadata["ai_used"] is True

    # Audit trail records BOTH accepted & rejected suggestions with reasons and evidence
    trail = updated.metadata["ai_audit_trail"]
    assert len(trail) == 2
    acc_entry = next(e for e in trail if e["status"] == "accepted")
    rej_entry = next(e for e in trail if e["status"] == "rejected")
    assert acc_entry["field"] == "description"
    assert acc_entry["manual_review_required"] is True
    assert rej_entry["field"] == "company"
    assert "not grounded" in (rej_entry["rejection_reason"] or "")

    # Validation does NOT treat high AI confidence (0.98) as verified proof when evidence is non-exact
    from src.adapters.legacy_resume_adapter import LegacyResumeAdapter
    legacy_out = LegacyResumeAdapter.to_legacy(updated)
    val_report = validate_resume(legacy_out, original_text=orig)
    assert val_report.status == "needs_review"
    desc_prov = next(p for p in val_report.provenance if p.field_path == "experience[0].description")
    assert desc_prov.validation_status == "needs_review"
    assert val_report.field_states["experience[0].description"] == "NEEDS_REVIEW"


def test_deterministic_parse_preserves_source_evidence_for_all_sections():
    raw_resume = (
        "Ananya Sharma\n"
        "ananya.sharma@example.com | +91 9876543210\n\n"
        "EDUCATION\n"
        "NIT Trichy | B.Tech in Computer Science | 2020 - 2024 | CGPA: 8.9/10\n\n"
        "TECHNICAL SKILLS\n"
        "Languages: Python, SQL\n"
        "Tools: Docker, Git\n\n"
        "EXPERIENCE\n"
        "FinStack Pvt Ltd | Software Intern | Jan 2024 - Apr 2024\n"
        "- Built backend services with Python.\n\n"
        "PROJECTS\n"
        "LogAnalyzer\n"
        "- Built log indexing pipeline with Python and Docker.\n"
    )
    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    output, _ = orch.parse(raw_resume, "ananya.txt", mode=ProcessingMode.LOCAL_FAST)

    assert len(output.education) >= 1
    assert output.education[0].source_evidence
    assert "NIT Trichy" in output.education[0].source_evidence

    assert len(output.experience) >= 1
    assert output.experience[0].source_evidence
    assert "FinStack Pvt Ltd" in output.experience[0].source_evidence

    assert len(output.projects) >= 1
    assert output.projects[0].source_evidence
    assert "LogAnalyzer" in output.projects[0].source_evidence

    assert output.technical_skills.skill_evidence
    assert any("Python" in v for v in output.technical_skills.skill_evidence.values())
