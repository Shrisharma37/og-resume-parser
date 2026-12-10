"""
Unit tests for ResumeReconciler: comparison, evidence verification,
fixing merged projects, missing responsibilities, summary-in-achievements,
truncated organization names, unsupported skills, and strict schema compliance.
"""

from __future__ import annotations

from src.ai.openai_extractor import (
    ExtractedEvidence,
    IndependentAchievement,
    IndependentCertification,
    IndependentEducationEntry,
    IndependentExperience,
    IndependentExtractionPayload,
    IndependentProfile,
    IndependentProject,
    IndependentSkillCategory,
    IndependentTechnicalSkills,
)
from src.ai.reconciler import ResumeReconciler
from src.evaluation.accuracy_evaluator import check_schema_compliance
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


def test_reconciler_fixes_merged_projects_truncated_edu_summary_ach_and_unsupported_skills():
    original_text = (
        "Jane Doe\n"
        "jane@example.com\n"
        "SUMMARY\n"
        "Experienced backend and machine learning engineer building scalable systems.\n"
        "EDUCATION\n"
        "Maulana Azad National Institute of Technology, Bhopal\n"
        "B.Tech in Computer Science, 2020 - 2024, CGPA 8.9\n"
        "SKILLS\n"
        "Python, FastAPI, Docker\n"
        "EXPERIENCE\n"
        "Adobe Systems | Software Engineer Intern | May 2023 - Jul 2023\n"
        "- Built document indexing microservices in Python.\n"
        "PROJECTS\n"
        "Project One\n"
        "- Built API gateway using FastAPI. https://github.com/jane/one\n"
        "Project Two\n"
        "- Built container runner using Docker. https://github.com/jane/two\n"
        "ACHIEVEMENTS\n"
        "- Finalist at National Hackathon 2023\n"
        "CERTIFICATIONS\n"
        "- AWS Certified Cloud Practitioner\n"
        "- Docker Certified Associate\n"
    )

    deterministic = ResumeJSONSchema(
        profile=ProfileTargetSchema(
            full_name="Jane Doe",
            summary="Experienced backend and machine learning engineer building scalable systems.",
            contact=ContactDetailsSchema(email="jane@example.com"),
            links=LinksSchema(),
        ),
        education=EducationTargetSchema(
            degree=DegreeSchema(institution="Maulana Azad National", Course="B.Tech"),
            entries=[EducationEntrySchema(institution="Maulana Azad National", degree="B.Tech")],
        ),
        technical_skills=TechnicalSkillsTargetSchema(
            skills=["Python", "FastAPI", "Docker", "Kubernetes"],  # Kubernetes is unsupported!
            categories={"Languages": ["Python"], "DevOps": ["Docker", "Kubernetes"]},
        ),
        projects=[
            ProjectTargetItem(name="Project One & Project Two", technologies=["FastAPI"])
        ],
        experience=[
            ExperienceTargetItem(company="Adobe Systems", role="Software Engineer Intern", responsibilities=[])
        ],
        achievements=[
            AchievementDetail(
                title="Experienced backend and machine learning engineer building scalable systems."
            )
        ],
        certifications=[
            CertificationTargetItem(name="AWS Certified Cloud Practitioner Docker Certified Associate")
        ],
    )

    openai_payload = IndependentExtractionPayload(
        profile=IndependentProfile(
            full_name="Jane Doe",
            summary="Experienced backend and machine learning engineer building scalable systems.",
            email="jane@example.com",
            evidence=ExtractedEvidence(source_text="Jane Doe", page_number=1, confidence=0.99),
        ),
        education=[
            IndependentEducationEntry(
                institution="Maulana Azad National Institute of Technology, Bhopal",
                degree="B.Tech",
                course="B.Tech",
                specialization="Computer Science",
                start_year=2020,
                end_year=2024,
                cgpa=8.9,
                evidence=ExtractedEvidence(
                    source_text="Maulana Azad National Institute of Technology, Bhopal",
                    page_number=1,
                    confidence=0.98,
                ),
            )
        ],
        technical_skills=IndependentTechnicalSkills(
            skills=["Python", "FastAPI", "Docker"],
            categories=[
                IndependentSkillCategory(category="Languages", skills=["Python"]),
                IndependentSkillCategory(category="DevOps", skills=["Docker"]),
            ],
        ),
        projects=[
            IndependentProject(
                name="Project One",
                technologies=["FastAPI"],
                url="https://github.com/jane/one",
                evidence=ExtractedEvidence(source_text="Project One", page_number=1, confidence=0.95),
            ),
            IndependentProject(
                name="Project Two",
                technologies=["Docker"],
                url="https://github.com/jane/two",
                evidence=ExtractedEvidence(source_text="Project Two", page_number=1, confidence=0.95),
            ),
        ],
        experience=[
            IndependentExperience(
                company="Adobe Systems",
                organization="Adobe Systems",
                role="Software Engineer Intern",
                start_date="May 2023",
                end_date="Jul 2023",
                responsibilities=["Built document indexing microservices in Python."],
                technologies=["Python"],
                evidence=ExtractedEvidence(source_text="Adobe Systems", page_number=1, confidence=0.96),
            )
        ],
        achievements=[
            IndependentAchievement(
                title="Finalist at National Hackathon 2023",
                year=2023,
                evidence=ExtractedEvidence(source_text="Finalist at National Hackathon 2023", page_number=1, confidence=0.95),
            )
        ],
        certifications=[
            IndependentCertification(name="AWS Certified Cloud Practitioner"),
            IndependentCertification(name="Docker Certified Associate"),
        ],
    )

    reconciler = ResumeReconciler()
    res = reconciler.reconcile(
        deterministic=deterministic,
        openai_payload=openai_payload,
        original_text=original_text,
        page_texts=[original_text],
    )

    out_dict = res.reconciled_json.model_dump()
    schema_ok, errs = check_schema_compliance(out_dict)
    assert schema_ok, f"Schema errors: {errs}"

    # Verify fixes
    assert res.reconciled_json.education.degree.institution == "Maulana Azad National Institute of Technology, Bhopal"
    assert "Kubernetes" not in res.reconciled_json.technical_skills.skills
    assert len(res.reconciled_json.projects) == 2
    assert res.reconciled_json.projects[0].url == "https://github.com/jane/one"
    assert res.reconciled_json.experience[0].responsibilities == [
        "Built document indexing microservices in Python."
    ]
    assert [a.title for a in res.reconciled_json.achievements] == [
        "Finalist at National Hackathon 2023"
    ]
    assert len(res.reconciled_json.certifications) == 2

    # Discrepancy report captured issues
    cats = {d.category for d in res.report.discrepancies}
    assert "merged_projects" in cats
    assert "truncated_organization_names" in cats
    assert "unsupported_skills" in cats
    assert "incorrect_section_assignments" in cats
    assert "incorrect_certification_grouping" in cats

    # Internal evidence is populated in report, NOT in exported JSON
    assert len(res.report.evidence_records) > 0
    assert "evidence_records" not in out_dict
