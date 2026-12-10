"""
Unit tests for accuracy_evaluator metrics and schema compliance checking.
"""

from __future__ import annotations

from src.evaluation.accuracy_evaluator import (
    check_schema_compliance,
    evaluate_against_ground_truth,
)
from src.schemas import (
    AchievementDetail,
    CertificationTargetItem,
    ContactDetailsSchema,
    DegreeSchema,
    EducationEntrySchema,
    EducationTargetSchema,
    ExperienceTargetItem,
    LinksSchema,
    ProfileTargetSchema,
    ProjectTargetItem,
    ResumeJSONSchema,
    TechnicalSkillsTargetSchema,
)


def test_accuracy_evaluator_perfect_match_and_schema_compliance():
    gt = ResumeJSONSchema(
        profile=ProfileTargetSchema(
            full_name="Jane Doe",
            contact=ContactDetailsSchema(email="jane@example.com"),
            links=LinksSchema(github="https://github.com/janedoe"),
        ),
        education=EducationTargetSchema(
            degree=DegreeSchema(institution="MIT", Course="B.Tech", end_year=2024),
            entries=[EducationEntrySchema(institution="MIT", degree="B.Tech", end_year=2024)],
        ),
        technical_skills=TechnicalSkillsTargetSchema(
            skills=["Python", "Docker"],
            categories={"Languages": ["Python"], "DevOps": ["Docker"]},
        ),
        projects=[ProjectTargetItem(name="Resume Parser", technologies=["Python"])],
        experience=[ExperienceTargetItem(company="Acme", role="Intern")],
        achievements=[AchievementDetail(title="Hackathon Winner")],
        certifications=[CertificationTargetItem(name="AWS Cloud Practitioner")],
    ).model_dump()

    original_text = (
        "Jane Doe jane@example.com https://github.com/janedoe "
        "MIT B.Tech 2024 Python Docker Resume Parser Acme Intern "
        "Hackathon Winner AWS Cloud Practitioner"
    )

    metrics = evaluate_against_ground_truth(gt, gt, original_text=original_text)
    assert metrics.schema_compliance is True
    assert metrics.field_level_accuracy == 1.0
    assert metrics.record_level_precision == 1.0
    assert metrics.record_level_recall == 1.0
    assert metrics.f1_score == 1.0
    assert metrics.unsupported_extraction_rate == 0.0


def test_schema_compliance_rejects_extra_top_level_key():
    bad = ResumeJSONSchema().model_dump()
    bad["internal_evidence"] = []
    ok, errs = check_schema_compliance(bad)
    assert ok is False
    assert any("Unexpected top-level keys" in e for e in errs)
