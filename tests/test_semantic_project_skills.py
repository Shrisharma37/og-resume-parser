"""
tests/test_semantic_project_skills.py
Tests for evidence-grounded semantic skill extraction across Projects, Work Experience,
and Skills sections without hallucinated technologies:
  - Explicit, alias, semantic, and unsupported evidence classification
  - Negative / exclusion and aspirational statement rejection
  - Title-only technology guard and ambiguity routing to low-confidence review
  - Per-project isolation and global vs project skill separation
  - Full ResumeOutput + MongoDB validation compatibility
"""

import mongomock
from unittest.mock import MagicMock

from src.database import MongoDBClient
from src.orchestrator import ProcessingMode, ResumeParserOrchestrator
from src.parsers.experience_parser import parse_experience
from src.parsers.projects_parser import parse_projects
from src.parsers.skills_parser import extract_skills_with_evidence


def test_1_explicit_and_alias_stack_from_project_description():
    raw = (
        "Campus Portal\n"
        "• Built a web application using React.js, Spring Boot and PostgreSQL."
    )
    projects = parse_projects(raw)
    assert len(projects) == 1
    p = projects[0]
    # React.js canonicalizes via existing KB alias -> React; Spring Boot & PostgreSQL are explicit
    assert "React" in p.technologies
    assert "Spring Boot" in p.technologies
    assert "PostgreSQL" in p.technologies
    assert p.technology_evidence["React"][0]["match_type"] == "alias"
    assert p.technology_evidence["Spring Boot"][0]["match_type"] == "explicit"
    assert p.technology_evidence["PostgreSQL"][0]["match_type"] == "explicit"
    assert p.technology_evidence["React"][0]["source_section"] == "projects"


def test_2_semantic_api_development_with_fastapi_and_authentication():
    raw = (
        "Auth Service\n"
        "• Created REST API endpoints using FastAPI.\n"
        "• Developed backend services using FastAPI and created endpoints for user authentication and integrated PostgreSQL for persistent data storage."
    )
    projects = parse_projects(raw)
    assert len(projects) == 1
    p = projects[0]
    assert "FastAPI" in p.technologies
    assert "API Development" in p.technologies
    assert "Authentication" in p.technologies
    assert "PostgreSQL" in p.technologies

    assert p.technology_evidence["FastAPI"][0]["match_type"] == "explicit"
    assert p.technology_evidence["API Development"][0]["match_type"] == "semantic"
    assert any(
        ev["match_type"] in ("explicit", "semantic")
        for ev in p.technology_evidence["Authentication"]
    )
    assert "endpoints" in p.technology_evidence["API Development"][0]["text"].lower()
    assert "authentication" in p.technology_evidence["Authentication"][0]["text"].lower()

    for unmentioned in ("Docker", "Kubernetes", "AWS", "Redis"):
        assert unmentioned not in p.technologies


def test_3_scalable_cloud_prose_never_invents_vendor_tools():
    raw = (
        "Cloud Platform\n"
        "• Developed a scalable cloud application."
    )
    projects = parse_projects(raw)
    assert len(projects) == 1
    p = projects[0]
    for invented in ("AWS", "Azure", "GCP", "Docker", "Kubernetes", "Redis"):
        assert invented not in p.technologies


def test_4_aspirational_skills_sent_to_low_confidence_not_accepted():
    raw = (
        "Infra Prototype\n"
        "• Built local prototype scripts in Python. Planning to learn Docker and Kubernetes."
    )
    projects = parse_projects(raw)
    assert len(projects) == 1
    p = projects[0]
    assert "Python" in p.technologies
    assert "Docker" not in p.technologies
    assert "Kubernetes" not in p.technologies

    low_names = {item["canonical_name"] for item in p.low_confidence_technologies}
    assert "Docker" in low_names
    assert "Kubernetes" in low_names
    for item in p.low_confidence_technologies:
        if item["canonical_name"] in ("Docker", "Kubernetes"):
            assert item["match_type"] == "unsupported"


def test_5_negative_statement_rejects_redis():
    raw = (
        "Cache-Free Service\n"
        "• Developed an application using Python without using Redis.\n"
        "• No experience with AWS in this deployment."
    )
    projects = parse_projects(raw)
    assert len(projects) == 1
    p = projects[0]
    assert "Python" in p.technologies
    assert "Redis" not in p.technologies
    assert "AWS" not in p.technologies

    low_names = {item["canonical_name"] for item in p.low_confidence_technologies}
    assert "Redis" in low_names
    assert "AWS" in low_names


def test_6_generic_ml_concepts_never_invent_frameworks():
    raw = (
        "ML Study\n"
        "• Worked on a project involving machine learning concepts."
    )
    projects = parse_projects(raw)
    assert len(projects) == 1
    p = projects[0]
    for fw in ("TensorFlow", "PyTorch", "Scikit-Learn", "Keras"):
        assert fw not in p.technologies


def test_7_rest_api_python_separate_evidence_and_spans():
    raw = (
        "Service API\n"
        "• Built a REST API using Python."
    )
    projects = parse_projects(raw)
    assert len(projects) == 1
    p = projects[0]
    assert "Python" in p.technologies
    assert "API Development" in p.technologies

    py_ev = p.technology_evidence["Python"][0]
    api_ev = p.technology_evidence["API Development"][0]
    assert py_ev["match_type"] == "explicit"
    assert api_ev["match_type"] == "semantic"
    assert py_ev["start"] != api_ev["start"]
    assert py_ev["source_section"] == "projects"
    assert api_ev["source_section"] == "projects"


def test_8_repeated_technology_in_same_project_deduplicated_with_multiple_evidence():
    raw = (
        "Data Engine\n"
        "• Built ingestion service with Python and FastAPI.\n"
        "• Wrote automated data validation scripts in Python."
    )
    projects = parse_projects(raw)
    assert len(projects) == 1
    p = projects[0]
    assert p.technologies.count("Python") == 1
    assert len(p.technology_evidence["Python"]) == 2


def test_9_separate_projects_keep_technologies_and_evidence_isolated():
    raw = (
        "Frontend Dashboard | Role: UI Developer\n"
        "• Built analytics views with React and TypeScript.\n\n"
        "Streaming Worker | Role: Backend Developer\n"
        "• Implemented event consumer using Go and PostgreSQL."
    )
    projects = parse_projects(raw)
    assert len(projects) == 2

    p1, p2 = projects[0], projects[1]
    assert "React" in p1.technologies and "TypeScript" in p1.technologies
    assert "Go" not in p1.technologies and "PostgreSQL" not in p1.technologies

    assert "Go" in p2.technologies and "PostgreSQL" in p2.technologies
    assert "React" not in p2.technologies and "TypeScript" not in p2.technologies


def test_title_only_technology_sent_to_review_not_accepted():
    raw = (
        "Kubernetes Cost Estimator\n"
        "• Built a CLI calculator in Python that reads billing CSV files."
    )
    projects = parse_projects(raw)
    assert len(projects) == 1
    p = projects[0]
    assert "Python" in p.technologies
    assert "Kubernetes" not in p.technologies
    title_low = next((i for i in p.low_confidence_technologies if i["canonical_name"] == "Kubernetes"), None)
    assert title_low is not None
    assert title_low["reason"] == "title_only_without_body_evidence"
    assert title_low["match_type"] == "unsupported"


def test_experience_semantic_skill_extraction_and_validation_and_mongodb_storage():
    raw_resume = (
        "Riya Verma\n"
        "riya.verma@example.com | +91 9876543210\n\n"
        "SKILLS\n"
        "Python, SQL\n\n"
        "EXPERIENCE\n"
        "FinCore Systems | Backend Intern | Jan 2024 - Jun 2024\n"
        "• Developed backend services using FastAPI and created endpoints for user authentication.\n"
        "• Wrote unit tests and integrated PostgreSQL without using Redis.\n\n"
        "PROJECTS\n"
        "OrderHub\n"
        "• Built REST API endpoints in Django for order tracking.\n"
    )
    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    output, _ = orch.parse(raw_resume, "riya_verma.txt", mode=ProcessingMode.LOCAL_FAST)

    # Global skills stay isolated to SKILLS section
    assert set(output.technical_skills.technologies) == {"Python", "SQL"}

    # Experience captures explicit + semantic skills with section='experience', rejects Redis
    assert len(output.experience) == 1
    exp = output.experience[0]
    assert "FastAPI" in exp.technologies
    assert "API Development" in exp.technologies
    assert "Authentication" in exp.technologies
    assert "Unit Testing" in exp.technologies
    assert "PostgreSQL" in exp.technologies
    assert "Redis" not in exp.technologies
    assert exp.technology_evidence["API Development"][0]["source_section"] == "experience"
    assert exp.technology_evidence["API Development"][0]["match_type"] == "semantic"

    # Project captures Django + API Development cleanly without mixing into global skills or AWS/Docker
    assert len(output.projects) == 1
    proj = output.projects[0]
    assert "Django" in proj.technologies
    assert "API Development" in proj.technologies
    assert "FastAPI" not in proj.technologies
    assert "Docker" not in proj.technologies

    # MongoDB storage succeeds cleanly as a validated evidence-backed resume
    client = MongoDBClient(uri="mongodb://localhost:27017")
    client._client = mongomock.MongoClient()["test_sem_skills_db"]
    res = client.upload_resume(output, sync_candidate=True)
    assert res["success"] is True
    assert res["validation_status"] == "validated"
    saved = client.get_resume(res["document_id"])
    assert "API Development" in saved["projects"][0]["technologies"]
    assert saved["projects"][0]["technology_evidence"]["API Development"][0]["match_type"] == "semantic"


def test_experience_parser_direct_evidence_grounding():
    exps = parse_experience(
        "Backend Developer | ScaleLabs\n"
        "Feb 2023 - Aug 2023\n"
        "• Created REST endpoints with FastAPI and added user authentication.\n"
    )
    assert len(exps) == 1
    assert "FastAPI" in exps[0].technologies
    assert "API Development" in exps[0].technologies
    assert "Authentication" in exps[0].technologies
    assert exps[0].technology_evidence["API Development"][0]["match_type"] == "semantic"
    assert exps[0].technology_evidence["FastAPI"][0]["match_type"] == "explicit"
    assert any(
        ev["match_type"] in ("explicit", "semantic")
        for ev in exps[0].technology_evidence["Authentication"]
    )


def test_non_verbatim_semantic_authentication_from_login_and_rbac():
    projects = parse_projects(
        "Identity Gateway\n"
        "• Implemented user login and signup workflows with role-based access control.\n"
    )
    assert len(projects) == 1
    p = projects[0]
    assert "Authentication" in p.technologies
    assert p.technology_evidence["Authentication"][0]["match_type"] == "semantic"


def test_unheaded_project_description_sentences_extract_body_skills_without_title_misclassification():
    p1 = parse_projects("Built a web application using React.js, Spring Boot and PostgreSQL.")
    assert len(p1) == 1
    assert {"React", "Spring Boot", "PostgreSQL"}.issubset(set(p1[0].technologies))

    p2 = parse_projects("Created REST API endpoints using FastAPI.")
    assert len(p2) == 1
    assert "FastAPI" in p2[0].technologies
    assert "API Development" in p2[0].technologies


def test_corpus_grounding_rejects_ungrounded_semantic_matches():
    accepted, low_conf = extract_skills_with_evidence(
        "Created REST API endpoints using FastAPI.",
        source_section="projects",
        raw_full_text="Built static HTML brochure pages only.",
        enable_semantic=True,
    )
    assert accepted == []
    low_names = {s.canonical_name for s in low_conf}
    assert "FastAPI" in low_names
    assert "API Development" in low_names
