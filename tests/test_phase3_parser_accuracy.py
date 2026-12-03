"""
tests/test_phase3_parser_accuracy.py
Regression & negative tests for Phase 3 Parser Accuracy Improvements:
  1. International & US 7/8-digit phone extraction + false-positive rejection
  2. Name | Role Title header parsing + role/company/institution rejection
  3. Contextual API Development & Unit Testing extraction + unrelated/negative guards
  4. Excel / Microsoft Excel normalization + English verb & spreadsheet rejection
  5. KEY INITIATIVES section mapping -> projects + community initiatives isolation
  6. Evidence provenance with em-dash/middot equivalence & scheme-less URLs + no full-resume fallback
"""

import pytest

from src.normalization.data_normalizer import normalize_resume_data
from src.orchestrator import ProcessingMode, ResumeParserOrchestrator
from src.parsers.heuristic_parser import extract_profile
from src.parsers.projects_parser import parse_projects
from src.parsers.section_mapper import segment_resume_sections
from src.parsers.skills_parser import extract_skills, extract_skills_with_evidence
from src.schemas import Metadata, Profile, Project, ResumeOutput, TechnicalSkills
from src.validation.resume_validator import validate_resume


# =========================================================================
# 1. Phone Number Extraction
# =========================================================================

@pytest.mark.parametrize(
    "header_line,expected_phone",
    [
        ("Rohan Verma\nrohan@example.com | +1-555-0141 | Austin, TX", "+1-555-0141"),
        ("Jose Garcia\njose@example.org | +34 612345678", "+34 612345678"),
        ("Emma Brown\nemma@example.co.uk | +44 20 7946 0958", "+44 20 7946 0958"),
        ("Noah Lee\nnoah@example.au | +61 4 1234 5678", "+61 4 1234 5678"),
        ("Kenji Sato\nkenji@example.jp | +81 3-1234-5678", "+81 3-1234-5678"),
        ("Ananya Nair\nananya@example.org | +91 9000000021", "+91 9000000021"),
        ("Kiran Kulkarni\nkiran@example.edu • (555) 018-2233", "(555) 018-2233"),
    ],
)
def test_phase3_phone_international_positive(header_line, expected_phone):
    prof = extract_profile(header_line)
    assert prof.phone == expected_phone

    # Normalization preserves international country code cleanly
    resume = ResumeOutput(
        profile=Profile(full_name="Test User", email="t@example.com", phone=prof.phone),
        technical_skills=TechnicalSkills(),
        metadata=Metadata(
            created_at="2026-12-03T00:00:00Z",
            parsed_at="2026-12-03T00:00:00Z",
            file_name="p.pdf",
            file_hash="ph",
            file_size_bytes=100,
        ),
    )
    norm, _ = normalize_resume_data(resume)
    assert norm["profile"]["phone"] is not None


@pytest.mark.parametrize(
    "noisy_line",
    [
        "B.Tech 2019 - 2023 | CGPA 8.5/10",
        "Batch +2019-2023 | Release v1.2.3.4",
        "Server 192.168.100.12 | Date 2024-05-12",
        "Score 95.4% | Code 123456",
        "Skills: C++20 2020-2024 | Ref +2022-2026 | Salary +100000-200000",
    ],
)
def test_phase3_phone_rejects_arbitrary_numeric_sequences(noisy_line):
    prof = extract_profile(noisy_line)
    assert prof.phone is None


# =========================================================================
# 2. Name and Role Header Extraction
# =========================================================================

@pytest.mark.parametrize(
    "header,expected_name",
    [
        ("Ananya Nair | ML & NLP Engineer\nananya@example.org", "Ananya Nair"),
        ("Rohan Verma — Senior Backend Developer\nrohan@example.com", "Rohan Verma"),
        ("Alex Mercer • Cloud Architect\nalex@example.com", "Alex Mercer"),
    ],
)
def test_phase3_name_with_role_delimiter_positive(header, expected_name):
    prof = extract_profile(header)
    assert prof.full_name == expected_name


@pytest.mark.parametrize(
    "non_name_header",
    [
        "Senior Software Engineer | Python | FastAPI",
        "Backend Developer - CloudScale Labs",
        "Acme Solutions | ML Engineer",
        "Lakshmi Narain College of Technology | B.Tech CSE",
        "Python, Go, Docker | AWS",
    ],
)
def test_phase3_name_with_role_delimiter_negative(non_name_header):
    prof = extract_profile(non_name_header)
    assert prof.full_name is None


# =========================================================================
# 3. Contextual Skill Extraction
# =========================================================================

def test_phase3_contextual_api_and_unit_testing_positive():
    proj_acc, _ = extract_skills_with_evidence(
        "• Built live alerting views in Next.js backed by Express.js APIs.",
        source_section="projects",
        enable_semantic=True,
    )
    assert {"Next.js", "Express.js", "API Development"}.issubset({s.canonical_name for s in proj_acc})

    exp_acc, _ = extract_skills_with_evidence(
        "• Added database migrations in PostgreSQL and unit tests with Jest.",
        source_section="experience",
        enable_semantic=True,
    )
    assert {"PostgreSQL", "Jest", "Unit Testing"}.issubset({s.canonical_name for s in exp_acc})


@pytest.mark.parametrize(
    "negative_or_unrelated",
    [
        "• Reviewed API-related requirements with stakeholders.",
        "• Delivered release without unit tests.",
        "• Familiar with unit testing concepts.",
        "• Analyzed unit economics and quarterly revenue targets.",
        "• Planning to learn REST API development.",
    ],
)
def test_phase3_contextual_skills_negative(negative_or_unrelated):
    acc, _ = extract_skills_with_evidence(
        negative_or_unrelated,
        source_section="projects",
        enable_semantic=True,
    )
    names = {s.canonical_name for s in acc}
    assert "API Development" not in names
    assert "Unit Testing" not in names


# =========================================================================
# 4. Excel Skill Taxonomy
# =========================================================================

def test_phase3_excel_taxonomy_positive_and_dedup():
    sk_map = extract_skills("Technical: Python, SQL, Tableau, Microsoft Excel, MS Excel, Excel")
    all_skills = [s for bucket in sk_map.values() for s in bucket]
    assert "Excel" in all_skills
    assert all_skills.count("Excel") == 1


@pytest.mark.parametrize(
    "unrelated_phrase",
    [
        "Teams that excel in cross-functional communication and delivery.",
        "Strive to excel at analytical problem solving.",
        "Managed spreadsheet formatting and CSV exports.",
    ],
)
def test_phase3_excel_rejects_english_verbs_and_generic_spreadsheets(unrelated_phrase):
    acc, _ = extract_skills_with_evidence(
        unrelated_phrase,
        source_section="experience",
        enable_semantic=True,
    )
    assert "Excel" not in {s.canonical_name for s in acc}


# =========================================================================
# 5. KEY INITIATIVES Section Mapping
# =========================================================================

def test_phase3_key_initiatives_mapped_to_projects():
    text = (
        "Meera Deshpande\nmeera@example.com\n\n"
        "EXPERIENCE\n"
        "Swift Corp | Software Engineer | Jul 2022 - Present\n"
        "• Built billing APIs in Java.\n\n"
        "KEY INITIATIVES\n"
        "Invoice Reconciliation Tool\n"
        "• Designed REST endpoints in Java for automated ledger verification.\n"
    )
    sections = segment_resume_sections(text)
    assert "projects" in sections
    assert "Invoice Reconciliation Tool" in sections["projects"]
    assert "Invoice Reconciliation Tool" not in sections["experience"]

    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    out, _ = orch.parse(text, "initiatives.txt", mode=ProcessingMode.LOCAL_FAST)
    assert len(out.projects) == 1
    assert out.projects[0].title == "Invoice Reconciliation Tool"


def test_phase3_community_initiatives_not_mapped_to_projects():
    text = (
        "Alex Mercer\nalex@example.com\n\n"
        "COMMUNITY INITIATIVES\n"
        "• Organized neighborhood tutoring programs.\n"
    )
    sections = segment_resume_sections(text)
    assert "projects" not in sections
    assert "volunteering" in sections


# =========================================================================
# 6. Evidence Provenance (Em-Dashes, Scheme-less URLs, No Full-Resume Fallback)
# =========================================================================

def test_phase3_evidence_provenance_dashes_schemeless_urls_and_no_fallback():
    original_text = (
        "Ananya Nair | ML & NLP Engineer\n"
        "ananya@example.org | linkedin.com/in/ananya-nair-ml | github.com/ananyanairml\n\n"
        "PROJECTS\n"
        "LedgerFlow · Transaction Audit Engine\n"
        "• Built event ingestion pipelines in Go and PostgreSQL.\n"
    )
    resume = ResumeOutput(
        profile=Profile(
            full_name="Ananya Nair",
            email="ananya@example.org",
            linkedin_url="https://linkedin.com/in/ananya-nair-ml",
            github_url="https://github.com/ananyanairml",
        ),
        technical_skills=TechnicalSkills(technologies=["Go", "PostgreSQL"]),
        projects=[
            Project(
                title="LedgerFlow — Transaction Audit Engine",
                description="Built event ingestion pipelines in Go and PostgreSQL.",
                technologies=["Go", "PostgreSQL"],
                source_evidence="LedgerFlow · Transaction Audit Engine\n• Built event ingestion pipelines in Go and PostgreSQL.",
            ),
            Project(
                title="Fabricated Cloud Simulator",
                description="Invented description not in document.",
                technologies=[],
                source_evidence=None,
            ),
        ],
        metadata=Metadata(
            created_at="2026-12-03T00:00:00Z",
            parsed_at="2026-12-03T00:00:00Z",
            file_name="prov.pdf",
            file_hash="provhash",
            file_size_bytes=200,
        ),
    )

    rep = validate_resume(resume, original_text=original_text)
    prov_map = {p.field_path: p for p in rep.provenance}

    # Scheme-less URLs resolve to original text cleanly without fabricating https prefix in snippet
    li = prov_map["profile.linkedin_url"]
    gh = prov_map["profile.github_url"]
    assert li.evidence_snippet is not None and "linkedin.com/in/ananya-nair-ml" in li.evidence_snippet
    assert li.evidence_strength == "normalized"
    assert li.validation_status == "verified"
    assert gh.evidence_snippet is not None and "github.com/ananyanairml" in gh.evidence_snippet
    assert gh.validation_status == "verified"

    # Em-dash project title traces back to raw middot '·' preserving original text
    p0 = prov_map["projects[0].title"]
    assert p0.evidence_snippet is not None
    assert "LedgerFlow · Transaction Audit Engine" in p0.evidence_snippet
    assert p0.evidence_strength == "normalized"
    assert p0.validation_status == "verified"

    # Missing/ungrounded entity must NOT fall back to full resume
    p1 = prov_map["projects[1].title"]
    assert p1.evidence_snippet is None
    assert p1.evidence_strength == "none"
    assert p1.validation_status == "needs_review"


def test_phase3_soft_skills_prefix_excluded_from_technical_skills_while_keeping_methodology_lines():
    # Leadership & Soft Skills line must not pollute TechnicalSkills with Agile/Scrum
    text = (
        "Technical: Python, SQL, Pandas, Tableau, Excel\n"
        "Leadership & Soft Skills: Stakeholder Management, Team Leadership, Agile Scrum, Public Speaking\n"
    )
    acc, _ = extract_skills_with_evidence(text, source_section="skills", enable_semantic=False)
    names = {s.canonical_name for s in acc}
    assert {"Python", "SQL", "Pandas", "Tableau", "Excel"}.issubset(names)
    assert "Agile" not in names
    assert "Scrum" not in names

    # Explicit technical/methodology lines must still preserve Agile and Scrum
    tech_acc, _ = extract_skills_with_evidence(
        "Methodologies: Agile, Scrum, Git",
        source_section="skills",
        enable_semantic=False,
    )
    assert {"Agile", "Scrum", "Git"}.issubset({s.canonical_name for s in tech_acc})
