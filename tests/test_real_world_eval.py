"""
tests/test_real_world_eval.py
Evaluator unit tests for Phase 1 benchmark scoring & telemetry:
- Missing fields and missing ground-truth sections never inflate scores
- Zero extracted skills produce precision=None cleanly without misleading 0/1
- ocr_unavailable samples are excluded from Name/Email/Phone extraction accuracy denominators
- Entity-level evidence fails traceability when entity source_evidence & description are missing (no full-resume fallback)
- Evidence traceability and semantic support are evaluated independently across negated/aspirational/hedged/unrelated snippets
- Renamed unsupported_skill_extraction_rate and forbidden_skill_leakage_rate use exact denominators
- Isolated unit test with an injected mock repair client verifies HYBRID_ACCURATE AI telemetry
"""

import json
from pathlib import Path
from unittest.mock import MagicMock

from scripts.run_real_world_eval import (
    aggregate_mode_results,
    evaluate_evidence_grounding,
    evaluate_single_resume,
    render_markdown_report,
    validate_ground_truth_record,
)
from src.ai.openai_repair_client import EntityPatch, FieldPatch, RepairResponse
from src.orchestrator import ProcessingMode, ResumeParserOrchestrator


def _base_success_row(sample_id: str) -> dict:
    return {
        "sample_id": sample_id,
        "file_type": "pdf",
        "layout_type": "single_column",
        "requires_ocr": False,
        "tesseract_available": False,
        "parse_outcome": "success",
        "ocr_status": "not_required",
        "ai_telemetry": {
            "ai_client_available": False,
            "planned_repair_targets": 0,
            "ai_invoked": False,
            "ai_used": False,
            "ai_repairs_accepted": 0,
            "ai_repairs_rejected": 0,
            "ai_error": None,
            "ai_status": "not_applicable_local_fast",
        },
        "field_comparisons": [],
        "entity_metrics": {
            "education": {"tp": 0, "fp": 0, "fn": 0, "gt_count": 0, "ext_count": 0},
            "experience": {"tp": 0, "fp": 0, "fn": 0, "gt_count": 0, "ext_count": 0},
            "projects": {"tp": 0, "fp": 0, "fn": 0, "gt_count": 0, "ext_count": 0},
        },
        "skill_metrics": {"tp": 0, "fp": 0, "fn": 0},
        "unsupported_skill_extraction": {"unsupported_skills": [], "count": 0, "extracted_count": 0, "rate": None},
        "forbidden_skill_leakage": {"leaked": [], "leaked_count": 0, "total_traps": 0, "rate": None},
        "evidence_grounding": {"total_checks": 0, "traceable_count": 0, "semantic_support_count": 0, "grounded_count": 0},
        "missing_abstention": {"correctly_abstained": 0, "false_fabrications": []},
    }


def test_missing_fields_and_zero_extracted_skills_denominators():
    row_empty = _base_success_row("s_empty_gt")
    row_empty["field_comparisons"] = [
        {"sample_id": "s_empty_gt", "field": "profile.full_name", "expected": "Alex Doe", "extracted": "Alex Doe", "status": "correct", "error_category": None, "evidence": "Alex Doe"},
        {"sample_id": "s_empty_gt", "field": "profile.phone", "expected": None, "extracted": None, "status": "absent_correctly_abstained", "error_category": None, "evidence": "(not counted)"},
    ]
    row_empty["missing_abstention"]["correctly_abstained"] = 4

    summary_empty = aggregate_mode_results([row_empty], split="synthetic", mode=ProcessingMode.LOCAL_FAST)
    m_empty = summary_empty["metrics"]
    assert m_empty["name_extraction_accuracy"]["total_expected"] == 1
    assert m_empty["phone_extraction_accuracy"] is None
    assert m_empty["education"]["precision"] is None
    assert m_empty["education"]["recall"] is None
    assert m_empty["skills"]["precision"] is None
    assert m_empty["skills"]["recall"] is None
    assert m_empty["skills"]["f1"] is None
    assert m_empty["unsupported_skill_extraction_rate"]["rate"] is None
    assert m_empty["missing_info_abstention"]["correctly_abstained_absent_units"] == 4

    # Zero extracted skills while 3 GT skills exist -> precision must be None, recall 0.0
    row_zero_ext = _base_success_row("s_zero_ext")
    row_zero_ext["skill_metrics"] = {"tp": 0, "fp": 0, "fn": 3}
    summary_zero = aggregate_mode_results([row_zero_ext], split="synthetic", mode=ProcessingMode.LOCAL_FAST)
    assert summary_zero["metrics"]["skills"]["precision"] is None
    assert summary_zero["metrics"]["skills"]["recall"] == 0.0
    assert summary_zero["metrics"]["skills"]["f1"] is None


def test_ocr_unavailable_excluded_from_scalar_profile_accuracy():
    ok_row = _base_success_row("digital_01")
    ok_row["field_comparisons"] = [
        {"sample_id": "digital_01", "field": "profile.full_name", "expected": "Alex Doe", "extracted": "Alex Doe", "status": "correct", "error_category": None, "evidence": "Alex Doe"},
        {"sample_id": "digital_01", "field": "profile.email", "expected": "alex@example.com", "extracted": "alex@example.com", "status": "correct", "error_category": None, "evidence": "alex@example.com"},
        {"sample_id": "digital_01", "field": "profile.phone", "expected": "+91 9000000001", "extracted": "+91 9000000001", "status": "correct", "error_category": None, "evidence": "+91 9000000001"},
    ]

    ocr_row = _base_success_row("scanned_01")
    ocr_row.update({
        "file_type": "scanned_pdf",
        "layout_type": "scanned_single_page",
        "requires_ocr": True,
        "parse_outcome": "ocr_unavailable",
        "ocr_status": "ocr_unavailable",
        "field_comparisons": [
            {"sample_id": "scanned_01", "field": "profile.full_name", "expected": "Priya Rao", "extracted": None, "status": "incorrect", "error_category": "ocr_unavailable", "evidence": "no OCR"},
            {"sample_id": "scanned_01", "field": "profile.email", "expected": "priya@example.com", "extracted": None, "status": "incorrect", "error_category": "ocr_unavailable", "evidence": "no OCR"},
            {"sample_id": "scanned_01", "field": "profile.phone", "expected": "+91 9000000002", "extracted": None, "status": "incorrect", "error_category": "ocr_unavailable", "evidence": "no OCR"},
        ],
    })

    summary = aggregate_mode_results([ok_row, ocr_row], split="real_anonymized", mode=ProcessingMode.LOCAL_FAST)
    assert summary["counts"]["ocr_unavailable"] == 1
    assert summary["counts"]["genuine_parsing_failures"] == 0
    assert summary["metrics"]["overall_parsing_success_rate"] == 0.5
    # Digital profile accuracy must NOT be dragged down to 50% by unavailable OCR
    assert summary["metrics"]["name_extraction_accuracy"] == {"accuracy": 1.0, "correct": 1, "total_expected": 1}
    assert summary["metrics"]["email_extraction_accuracy"] == {"accuracy": 1.0, "correct": 1, "total_expected": 1}
    assert summary["metrics"]["phone_extraction_accuracy"] == {"accuracy": 1.0, "correct": 1, "total_expected": 1}

    md = render_markdown_report(summary)
    assert "Scanned PDFs — OCR Unavailable | 1" in md


def test_evidence_grounding_entity_isolation_no_full_resume_fallback():
    source_text = (
        "OrderHub\n"
        "Built endpoints in Python without using Redis.\n"
        "Eager to learn Rust and familiar with Docker-related workflows.\n"
        "Project C benchmark with Unrelated Company.\n"
        "AuthGate\n"
        "Built UI with React.\n"
    )
    parsed_dict = {
        "metadata": {"provenance": []},
        "technical_skills": {
            "technologies": ["Python", "Redis", "Rust", "Docker", "C"],
            "skill_details": [
                {"canonical_name": "Python", "evidence": [{"text": "Built endpoints in Python without using Redis.", "match_type": "explicit"}]},
                {"canonical_name": "Redis", "evidence": [{"text": "Built endpoints in Python without using Redis.", "match_type": "explicit"}]},
                {"canonical_name": "Rust", "evidence": [{"text": "Eager to learn Rust and familiar with Docker-related workflows.", "match_type": "explicit"}]},
                {"canonical_name": "Docker", "evidence": [{"text": "Eager to learn Rust and familiar with Docker-related workflows.", "match_type": "explicit"}]},
                {"canonical_name": "C", "evidence": [{"text": "Project C benchmark with Unrelated Company.", "match_type": "explicit"}]},
            ],
        },
        "projects": [
            {
                "title": "AuthGate",
                "description": "Built UI with React.",
                "source_evidence": "AuthGate\nBuilt UI with React.",
                "technologies": ["Python"],  # Mentioned elsewhere in resume, NOT in AuthGate
                "technology_evidence": {
                    "Python": [{"text": "Built endpoints in Python without using Redis.", "match_type": "explicit"}]
                },
            },
            {
                "title": "GhostProject",
                "description": None,
                "source_evidence": None,  # Both entity fields missing -> must NOT fall back to full resume
                "technologies": ["React"],
                "technology_evidence": {
                    "React": [{"text": "Built UI with React.", "match_type": "explicit"}]
                },
            },
        ],
        "experience": [],
    }
    res = evaluate_evidence_grounding(parsed_dict, source_text)
    by_target = {c["target"]: c for c in res["checks"]}

    # Clause-scoped negation permits Python before "without using Redis", rejects Redis
    assert by_target["skills.Python"]["traceable"] is True
    assert by_target["skills.Python"]["semantically_supports"] is True
    assert by_target["skills.Redis"]["traceable"] is True
    assert by_target["skills.Redis"]["semantically_supports"] is False

    # Traceable but semantically unsupported mentions
    assert by_target["skills.Rust"]["traceable"] is True
    assert by_target["skills.Rust"]["semantically_supports"] is False
    assert by_target["skills.Docker"]["traceable"] is True
    assert by_target["skills.Docker"]["semantically_supports"] is False
    assert by_target["skills.C"]["traceable"] is True
    assert by_target["skills.C"]["semantically_supports"] is False

    # Cross-entity claim fails traceability
    assert by_target["projects[0].Python"]["traceable"] is False
    assert by_target["projects[0].Python"]["semantically_supports"] is True
    assert by_target["projects[0].Python"]["grounded"] is False

    # Missing both source_evidence and description must fail traceability (no norm_source fallback)
    assert by_target["projects[1].React"]["traceable"] is False
    assert by_target["projects[1].React"]["grounded"] is False


def test_forbidden_skill_leakage_and_unsupported_extraction_denominators():
    row = _base_success_row("s_skills")
    row["skill_metrics"] = {"tp": 8, "fp": 3, "fn": 0}
    row["unsupported_skill_extraction"] = {
        "unsupported_skills": [
            {"skill": "REST API", "reason": "ungrounded_or_unexpected_skill", "mention_text": ""},
            {"skill": "Redis", "reason": "forbidden_negated", "mention_text": "without Redis"},
        ],
        "count": 2,
        "extracted_count": 10,
        "rate": 0.2,
    }
    row["forbidden_skill_leakage"] = {
        "leaked": [{"skill": "Redis", "reason": "forbidden_negated", "mention_text": "without Redis"}],
        "leaked_count": 1,
        "total_traps": 4,
        "rate": 0.25,
    }
    summary = aggregate_mode_results([row], split="synthetic", mode=ProcessingMode.LOCAL_FAST)
    m = summary["metrics"]
    assert m["unsupported_skill_extraction_rate"]["rate"] == 0.2
    assert m["unsupported_skill_extraction_rate"]["unsupported_extracted_skills"] == 2
    assert m["unsupported_skill_extraction_rate"]["total_extracted_skills"] == 10
    assert m["forbidden_skill_leakage_rate"]["rate"] == 0.25
    assert m["forbidden_skill_leakage_rate"]["leaked_count"] == 1
    assert m["forbidden_skill_leakage_rate"]["total_forbidden_traps"] == 4
    assert m["forbidden_skill_leakage_rate"]["total_dataset_traps"] == 4
    assert m["forbidden_skill_leakage_rate"]["excluded_ocr_unavailable_traps"] == 0


def test_unit_mocked_hybrid_accurate_ai_telemetry_and_repair_accounting():
    """
    Isolated UNIT TEST using an injected mock repair client on synthetic syn_02
    (where profile.summary is omitted in local extraction) strictly to verify evaluator AI telemetry.
    Never written into live benchmark reports.
    """
    gt_path = Path("benchmark/ground_truth/synthetic/syn_02_two_column_ml.json")
    gt = json.loads(gt_path.read_text(encoding="utf-8"))

    mock_client = MagicMock()
    mock_client.is_available.return_value = True
    mock_client.repair.return_value = RepairResponse(
        repair_id="unit-mock-repair-01",
        patches=[
            EntityPatch(
                entity_type="profile",
                action="update",
                fields=[
                    FieldPatch(
                        field="summary",
                        value="ML & NLP Engineer",
                        confidence=0.95,
                        evidence="Ananya Nair | ML & NLP Engineer",
                        is_supported_by_source=True,
                    )
                ],
            )
        ],
    )
    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.HYBRID_ACCURATE, repair_client=mock_client)

    row = evaluate_single_resume(gt, mode=ProcessingMode.HYBRID_ACCURATE, orchestrator=orch)
    assert row["parse_outcome"] == "success"
    assert row["ai_telemetry"]["ai_client_available"] is True
    assert row["ai_telemetry"]["ai_invoked"] is True
    assert row["ai_telemetry"]["ai_used"] is True
    assert row["ai_telemetry"]["planned_repair_targets"] >= 1
    assert row["ai_telemetry"]["ai_repairs_accepted"] >= 1
    assert row["ai_telemetry"]["ai_status"] == "ai_invoked"

    name_comp = next(c for c in row["field_comparisons"] if c["field"] == "profile.full_name")
    assert name_comp["status"] == "correct"

    summary = aggregate_mode_results([row], split="synthetic", mode=ProcessingMode.HYBRID_ACCURATE)
    assert summary["ai_telemetry_summary"]["ai_client_available"] is True
    assert summary["ai_telemetry_summary"]["execution_status"] == "ai_invoked"
    assert summary["ai_telemetry_summary"]["ai_invoked_resumes"] == 1
    assert summary["ai_telemetry_summary"]["ai_repairs_accepted"] >= 1


def test_validate_ground_truth_record_flags_missing_keys(tmp_path: Path):
    errs = validate_ground_truth_record({"sample_id": "bad"}, tmp_path / "bad.json")
    assert len(errs) >= 5


def test_evidence_grounding_handles_schemeless_urls_and_rejects_mismatched_urls():
    source_text = (
        "Ananya Nair\n"
        "linkedin.com/in/ananya-nair-ml | github.com/ananyanairml\n"
        "PROJECTS\n"
        "PulseBoard\n"
        "Built live alerting views in Next.js backed by Express.js APIs.\n"
        "API Notes\n"
        "Reviewed API documentation and external pricing links.\n"
    )
    parsed_dict = {
        "metadata": {
            "provenance": [
                {
                    "field_path": "profile.linkedin_url",
                    "value": "https://linkedin.com/in/ananya-nair-ml",
                    "evidence_snippet": "linkedin.com/in/ananya-nair-ml | github.com/ananyanairml",
                },
                {
                    "field_path": "profile.github_url",
                    "value": "https://github.com/wronguser",
                    "evidence_snippet": "linkedin.com/in/ananya-nair-ml | github.com/ananyanairml",
                },
            ]
        },
        "technical_skills": {"technologies": [], "skill_details": []},
        "projects": [
            {
                "title": "PulseBoard",
                "description": "Built live alerting views in Next.js backed by Express.js APIs.",
                "source_evidence": "PulseBoard\nBuilt live alerting views in Next.js backed by Express.js APIs.",
                "technologies": ["API Development"],
                "technology_evidence": {
                    "API Development": [
                        {"text": "Built live alerting views in Next.js backed by Express.js APIs.", "match_type": "semantic"}
                    ]
                },
            },
            {
                "title": "API Notes",
                "description": "Reviewed API documentation and external pricing links.",
                "source_evidence": "API Notes\nReviewed API documentation and external pricing links.",
                "technologies": ["API Development"],
                "technology_evidence": {
                    "API Development": [
                        {"text": "Reviewed API documentation and external pricing links.", "match_type": "semantic"}
                    ]
                },
            },
        ],
        "experience": [],
    }
    res = evaluate_evidence_grounding(parsed_dict, source_text)
    by_target = {c["target"]: c for c in res["checks"]}
    assert by_target["profile.linkedin_url"]["grounded"] is True
    assert by_target["profile.github_url"]["semantically_supports"] is False
    assert by_target["projects[0].API Development"]["grounded"] is True
    assert by_target["projects[1].API Development"]["semantically_supports"] is False
