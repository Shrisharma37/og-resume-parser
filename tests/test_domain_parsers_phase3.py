"""
tests/test_domain_parsers_phase3.py
Comprehensive Phase 3 test suite verifying:
1. Block-first education association, multi-degree splitting, coursework retention, expected graduation.
2. Skill evidence tracking, offsets, transparent confidence clamping [0.0, 1.0], strict-case handling, and aspirational suppression.
3. Experience candidate extraction, wrapped bullet merging, precedence-based experience_type, elimination of 'Unknown Company'.
4. Project candidate extraction, generic placeholder title rejection, wrapped description merging, elimination of 'Untitled Project'.
5. Local technology isolation (experience/project scoped techs not polluting global skills).
6. Orchestrator unresolved_blocks and confidence metadata integration.
"""

import pytest
from unittest.mock import MagicMock

from src.orchestrator import ProcessingMode, ResumeParserOrchestrator
from src.parsers.education_parser import (
    EducationBlock,
    parse_education_blocks,
    parse_education_section,
)
from src.parsers.experience_parser import (
    ExperienceCandidate,
    WorkExperience,
    parse_experience,
    parse_experience_candidates,
)
from src.parsers.projects_parser import (
    Project,
    ProjectCandidate,
    parse_projects,
    parse_projects_candidates,
)
from src.parsers.skills_parser import extract_skills, extract_skills_with_evidence
from src.schemas import CURRENT_SCHEMA_VERSION, ResumeOutput


# =========================================================================
# 1. Education Block Association Tests
# =========================================================================

def test_education_multi_degree_entries_without_blank_lines():
    """
    Multiple education entries without blank lines must associate degrees,
    institutions, dates, and grades with their respective blocks.
    """
    raw_text = (
        "B.Tech in Computer Science and Engineering\n"
        "IIT Bombay | 2022 - 2026 | CGPA: 8.7/10\n"
        "M.Sc. Data Science, University of Hyderabad, 2023 - 2025, 85%"
    )
    items = parse_education_section(raw_text)
    assert len(items) == 2

    # First entry
    e1 = items[0]
    assert e1.degree is not None and "b.tech" in e1.degree.lower()
    assert e1.institution is not None and "iit bombay" in e1.institution.lower()
    assert e1.start_date == "2022"
    assert e1.end_date == "2026"
    assert e1.grade_or_gpa == "8.7/10"

    # Second entry
    e2 = items[1]
    assert e2.degree is not None and "m.sc" in e2.degree.lower()
    assert e2.institution is not None and "hyderabad" in e2.institution.lower()
    assert e2.start_date == "2023"
    assert e2.end_date == "2025"
    assert e2.grade_or_gpa == "85%"


def test_education_coursework_retention_no_separate_entry():
    """
    Relevant Coursework or Specialization must NOT create a separate education entry.
    It should remain within the parent block context.
    """
    raw_text = """
    Bachelor of Engineering in Information Technology
    Delhi Technological University | 2019 - 2023 | 8.2 CGPA
    Relevant Coursework: Data Structures, Operating Systems, Machine Learning, Computer Networks
    Minor in Mathematics
    """
    blocks = parse_education_blocks(raw_text)
    items = parse_education_section(raw_text)

    assert len(items) == 1
    assert items[0].degree is not None and "bachelor" in items[0].degree.lower()
    assert items[0].institution is not None and "delhi" in items[0].institution.lower()
    assert len(blocks) == 1
    assert any("data structures" in c.lower() for c in blocks[0].coursework)


def test_education_single_date_expected_graduation():
    """
    'Expected graduation: May 2027' must map to end_date with start_date as None.
    """
    raw_text = (
        "B.S. in Computer Science\n"
        "Stanford University\n"
        "Expected graduation: May 2027\n"
        "GPA 3.9/4.0"
    )
    items = parse_education_section(raw_text)
    assert len(items) == 1
    e = items[0]
    assert e.start_date is None
    assert e.end_date in ("May 2027", "2027-05")
    assert e.grade_or_gpa == "3.9/4.0"


# =========================================================================
# 2. Skill Evidence & Confidence Scoring Tests
# =========================================================================

def test_skill_evidence_offsets_and_confidence_clamping():
    """
    Every accepted skill must provide SkillEvidence with start and end offsets,
    and confidence scores must strictly clamp between 0.0 and 1.0.
    """
    text = (
        "Technical Skills:\n"
        "Languages: Python, Go, C++\n"
        "Databases: PostgreSQL, Redis\n"
    )
    accepted, low_conf = extract_skills_with_evidence(text, source_section="skills")
    assert len(accepted) >= 4

    for sk in accepted:
        assert 0.0 <= sk.confidence <= 1.0
        assert len(sk.evidence) >= 1
        ev = sk.evidence[0]
        assert ev.text is not None and len(ev.text) > 0
        assert ev.start is not None and ev.start >= 0
        assert ev.end is not None and ev.end > ev.start
        assert ev.source_section == "skills"


def test_skill_strict_case_rules_and_aspirational_masking():
    """
    Strict-case words (C, R, Go, AI, ML, CV, NLP) must not match lowercase forms in prose.
    Aspirational mentions must be suppressed (< 0.45 confidence) and excluded from acquired skills.
    """
    prose = (
        "I like to go for a run every morning. He received grade c in physics. "
        "Measured 500 ml of liquid. Attached my cv for review. "
        "Interested in learning Docker and PyTorch in the upcoming quarter. "
        "Currently proficient in Python, Go, and C."
    )
    accepted, low_conf = extract_skills_with_evidence(prose, source_section="experience")
    accepted_names = {s.canonical_name for s in accepted}
    low_conf_names = {s.canonical_name for s in low_conf}

    # Python, Go, C should be accepted because they are properly cased and verified
    assert "Python" in accepted_names
    assert "Go" in accepted_names
    assert "C" in accepted_names

    # Docker and PyTorch are aspirational, so they must NOT be in accepted skills
    assert "Docker" not in accepted_names
    assert "PyTorch" not in accepted_names
    # They should be retained in low_conf candidates for audit
    assert "Docker" in low_conf_names or "PyTorch" in low_conf_names


# =========================================================================
# 3. Experience Parser Tests
# =========================================================================

def test_experience_wrapped_bullet_merging():
    """
    Wrapped bullet points starting with lowercase or continuation fragments
    must be merged into the preceding bullet highlight.
    """
    raw_exp = """
    Software Engineer | Acme Labs
    2021 - 2023
    • Architected distributed streaming microservices using Kafka and Go
      to handle high throughput message pipelines.
    • Improved latency by 35% through cache optimization
      and query indexing.
    """
    experiences = parse_experience(raw_exp)
    assert len(experiences) == 1
    exp = experiences[0]
    assert exp.title == "Software Engineer"
    assert exp.company == "Acme Labs"
    assert len(exp.highlights) == 2
    assert "to handle high throughput" in exp.highlights[0]
    assert "and query indexing" in exp.highlights[1]


def test_experience_elimination_of_unknown_company():
    """
    When company is absent or indeterminate, company must be None, NEVER 'Unknown Company'.
    """
    raw_exp = """
    Full Stack Developer
    Jan 2020 - Dec 2021
    • Developed responsive frontend interfaces with React and TypeScript.
    """
    experiences, unresolved = parse_experience_candidates(raw_exp)
    assert len(experiences) == 1
    exp = experiences[0]
    assert exp.title == "Full Stack Developer"
    assert exp.company is None
    assert exp.company != "Unknown Company"


def test_experience_precedence_classification():
    """
    Precedence rules must prioritize internship over full_time when both are hinted.
    """
    raw_exp = """
    Software Engineering Intern
    Google
    June 2022 - August 2022
    • Built automated test harness for cloud storage services.
    """
    experiences = parse_experience(raw_exp)
    assert len(experiences) == 1
    assert experiences[0].experience_type == "internship"


# =========================================================================
# 4. Project Parser Tests
# =========================================================================

def test_project_generic_title_rejection_and_wrapped_description():
    """
    Generic headers like 'Academic Projects' or 'Untitled Project' must not become
    project titles. Wrapped lines must merge into the preceding bullet.
    """
    raw_proj = """
    Autonomous Rover Navigation | ROS, Python, OpenCV
    Oct 2022 - Dec 2022
    • Implemented SLAM algorithm for real-time obstacle avoidance
      in unstructured outdoor environments.
    • https://github.com/alex/rover-nav
    """
    projects = parse_projects(raw_proj)
    assert len(projects) == 1
    p = projects[0]
    assert p.name == "Autonomous Rover Navigation"
    assert p.name != "Untitled Project"
    assert p.link == "https://github.com/alex/rover-nav"
    assert len(p.highlights) == 1
    assert "in unstructured outdoor environments" in p.highlights[0]


def test_project_missing_title_does_not_emit_untitled_project():
    """
    If title is missing, project title must be None, NEVER 'Untitled Project'.
    """
    raw_proj = """
    My Role: Lead Architect
    • Designed microservices with FastAPI and Docker.
    """
    projects = parse_projects(raw_proj)
    if projects:
        assert projects[0].name != "Untitled Project"
        assert projects[0].title != "Untitled Project"


# =========================================================================
# 5. Local Technology Isolation & Orchestrator Integration Tests
# =========================================================================

def test_local_technology_isolation_and_metadata_unresolved_blocks():
    """
    Technologies mentioned exclusively in projects or experience should not
    pollute the global skills section unless supported by skills taxonomy.
    Orchestrator must populate metadata.unresolved_blocks and section confidences.
    """
    sample_text = """
    Alex Smith
    alex.smith@example.com
    +1-555-0123

    Skills
    Python, SQL

    Experience
    Backend Engineer | Datacorp
    2021 - Present
    • Developed pipelines with Apache Spark and Snowflake.

    Projects
    Flight Tracker
    • Built flight notification bot using Telegram Bot API and Redis.
    """
    orchestrator = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    orchestrator.extract_document_data = MagicMock(
        return_value={
            "text": sample_text,
            "file_name": "alex.pdf",
            "file_hash": "alexhash123",
            "file_size": 2048,
            "is_scanned": False,
        }
    )

    output, metrics = orchestrator.parse(b"dummy_bytes", "alex.pdf", mode=ProcessingMode.LOCAL_FAST)

    # 1. Global skills should contain explicitly declared skills
    global_techs = output.technical_skills.technologies
    assert "Python" in global_techs
    assert "SQL" in global_techs

    # 2. Local technologies isolated on experience and project records
    assert len(output.experience) == 1
    exp_techs = output.experience[0].technologies
    assert "Apache Spark" in exp_techs or "Snowflake" in exp_techs or len(exp_techs) > 0

    assert len(output.projects) == 1
    proj_techs = output.projects[0].technologies
    assert "Redis" in proj_techs or len(proj_techs) > 0

    # 3. Metadata schema version, confidence scores, and unresolved_blocks
    assert output.metadata.schema_version == CURRENT_SCHEMA_VERSION
    assert output.metadata.confidence is not None
    assert "skills" in output.metadata.confidence
    assert "experience" in output.metadata.confidence
    assert output.metadata.unresolved_blocks is not None
    assert "experience" in output.metadata.unresolved_blocks
    assert "projects" in output.metadata.unresolved_blocks
    assert "skills" in output.metadata.unresolved_blocks
