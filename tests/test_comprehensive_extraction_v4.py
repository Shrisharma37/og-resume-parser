"""
Comprehensive verification suite (v4) for lossless extraction, strict hallucination
prevention, edge cases, AI fallback resilience, Pydantic schema contracts,
MongoDB upload workflow, and full placement layout validation.
"""

from __future__ import annotations

import io
import textwrap
from unittest.mock import MagicMock

import fitz
import pytest

from src.database import MongoDBClient
from src.orchestrator import ProcessingMode, ResumeParserOrchestrator
from src.schemas import (
    EducationItem,
    Metadata,
    Profile,
    ResumeJSONSchema,
    ResumeOutput,
    TechnicalSkills,
    to_target_resume_json,
)


def _text_to_pdf_bytes(text: str) -> bytes:
    """Renders text lines cleanly into an in-memory multi-line PDF with line wrapping so text is never clipped."""
    doc = fitz.open()
    page = doc.new_page()
    y = 45
    for raw_line in text.splitlines():
        wrapped_lines = textwrap.wrap(raw_line, width=82) if raw_line.strip() else [""]
        for line in wrapped_lines:
            if y > 760:
                page = doc.new_page()
                y = 45
            if line:
                page.insert_text((45, y), line, fontsize=10)
            y += 14
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def test_missing_candidate_name_does_not_hallucinate_heading_or_institution():
    resume_txt = """RESUME
Lakshmi Narain College of Technology, Bhopal
Email: candidate@example.com
Phone: +91-9876543210

SUMMARY
Backend Engineer experienced in FastAPI and PostgreSQL.

EDUCATION
B.Tech in Computer Science, Lakshmi Narain College of Technology (2023 - 2027) | CGPA: 8.5/10
"""
    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    output, _ = orch.parse(resume_txt.encode("utf-8"), "no_name.txt")
    # Must NOT pick RESUME, institution name, or role as candidate name
    assert output.profile.full_name is None or (
        "college" not in output.profile.full_name.lower()
        and "resume" not in output.profile.full_name.lower()
        and "engineer" not in output.profile.full_name.lower()
    )
    assert output.profile.email == "candidate@example.com"


def test_multiple_education_entries_and_schooling_separated_cleanly():
    resume_txt = """Aarav Sharma
aarav@example.com | +91-9898989898

EDUCATION
B.Tech in Computer Science & Engineering, Lakshmi Narain College of Technology, Bhopal
2023 - 2027 | CGPA: 8.68/10 | No backlogs
Class XII (CBSE) — St. Paul Senior Secondary School
2023 | 95.4%
Class X (CBSE) — St. Paul Senior Secondary School
2021 | 96.2%
"""
    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    output, _ = orch.parse(resume_txt.encode("utf-8"), "edu_test.txt")
    target = to_target_resume_json(output)

    assert len(target["education"]["entries"]) >= 3
    deg = target["education"]["degree"]
    assert deg["institution"] is not None
    assert "8.68" not in deg["institution"]
    assert deg["cgpa"] == pytest.approx(8.68, abs=0.01)
    assert deg["backlogs"] == 0
    assert target["education"]["schooling"]["class_12_percentage"] == pytest.approx(95.4, abs=0.1)
    assert target["education"]["schooling"]["class_10_percentage"] == pytest.approx(96.2, abs=0.1)


def test_multiple_projects_long_bullets_and_tech_isolation():
    resume_txt = """Riya Verma
riya@example.com

TECHNICAL SKILLS
Languages: Python, TypeScript

PROJECTS
AI Architect — Multi-Agent Code Review Platform
Built an AI-powered code review platform for automated repository analysis implementing Hybrid RAG with Tree-sitter, ChromaDB, and BM25, plus security, performance, and maintainability analysis.
Technologies: LangGraph, FastAPI, Next.js, Tree-sitter, ChromaDB, BM25
GitHub: https://github.com/riya/ai-architect

AppletHive — Real-Time Collaborative Developer Workspace
Developed a real-time room collaboration platform with live coding and voice rooms.
Technologies: Next.js, Node.js, PostgreSQL, Socket.IO, LiveKit
"""
    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    output, _ = orch.parse(resume_txt.encode("utf-8"), "projects_test.txt")
    target = to_target_resume_json(output)

    assert len(target["projects"]) == 2
    p0, p1 = target["projects"][0], target["projects"][1]
    assert p0["name"] == "AI Architect"
    assert p0["subtitle"] == "Multi-Agent Code Review Platform"
    assert "AI-powered code review platform" in (p0["description"] or "")
    assert any("Security analysis" in f for f in p0["features"])
    assert any("Performance analysis" in f for f in p0["features"])
    assert any("Maintainability analysis" in f for f in p0["features"])
    assert p0["url"] == "https://github.com/riya/ai-architect"

    # Strict technology isolation between projects
    assert "LangGraph" in p0["technologies"]
    assert "LangGraph" not in p1["technologies"]
    assert "LiveKit" in p1["technologies"]
    assert "LiveKit" not in p0["technologies"]

    # Do not invent project tech into global technical_skills
    assert "LangGraph" not in target["technical_skills"]["skills"]


def test_embedded_achievements_certifications_missing_dates_and_missing_company():
    resume_txt = """Neha Patel
neha@example.com

SUMMARY
AI engineering undergraduate. Qualified GATE DA 2025 and solved 300+ DSA problems across LeetCode.

EXPERIENCE
Freelance Backend Developer
May 2024 - Aug 2024
Designed REST APIs with FastAPI and Docker.

CERTIFICATIONS
Nasscom FutureSkills Prime - Digital 101 (Gold Category, 96%)
Cisco CCNA Enterprise Networking

ACHIEVEMENTS
Runner-Up at National AI Innovation Hackathon (2025)
"""
    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    output, _ = orch.parse(resume_txt.encode("utf-8"), "embedded_test.txt")
    target = to_target_resume_json(output)

    ach_titles = " | ".join(a["title"] for a in target["achievements"]).lower()
    assert "gate da 2025" in ach_titles
    assert "300+ dsa problems" in ach_titles
    assert "runner-up" in ach_titles
    assert "gold category" in ach_titles or "96%" in ach_titles

    # Certifications missing dates -> year=None, name & issuer intact
    ccna = next(c for c in target["certifications"] if "CCNA" in c["name"])
    assert ccna["year"] is None
    assert ccna["issuing_organization"] is not None

    # Experience without company must remain None (no placeholder or invented company)
    assert len(target["experience"]) == 1
    assert target["experience"][0]["company"] is None
    assert target["experience"][0]["role"] == "Freelance Backend Developer"


def test_scanned_pdf_or_missing_ocr_does_not_fabricate_content(monkeypatch):
    import src.extractors.pdf_extractor as pdf_ext
    doc = fitz.open()
    doc.new_page()
    empty_pdf = doc.tobytes()
    doc.close()

    monkeypatch.setattr(pdf_ext, "_OCR_AVAILABLE", False, raising=False)
    extracted = pdf_ext.extract_pdf_data(empty_pdf, "scanned.pdf")
    assert extracted["is_scanned"] is True
    assert not extracted["text"].strip()

    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    # Fail cleanly on unreadable blank scan instead of fabricating candidate info
    with pytest.raises(ValueError, match="no readable text"):
        orch.parse(empty_pdf, "scanned.pdf")


def test_duplicate_skills_and_empty_fields_contracts():
    resume_txt = """Karan Singh
karan@example.com

TECHNICAL SKILLS
Languages: Python, python, TypeScript, Go, python
"""
    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    output, _ = orch.parse(resume_txt.encode("utf-8"), "dup_skills.txt")
    target = to_target_resume_json(output)

    skills_lower = [s.lower() for s in target["technical_skills"]["skills"]]
    assert len(skills_lower) == len(set(skills_lower))
    assert target["profile"]["contact"]["location"] is None
    assert target["experience"] == []
    assert target["projects"] == []


def test_ai_failure_fallback_preserves_deterministic_extraction():
    resume_txt = """Moksh Gupta
mokshgupta188@gmail.com | +91-9713163751

SUMMARY
AI-focused engineer.

PROJECTS
AI Architect — Multi-Agent Code Review Platform
Built an AI-powered code review platform using FastAPI and LangGraph.
"""
    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.HYBRID_ACCURATE)
    orch.llm_parser = MagicMock()
    orch.llm_parser.parse_targeted_sections.side_effect = RuntimeError("OpenAI timeout")

    output, metrics = orch.parse(resume_txt.encode("utf-8"), "ai_fail.txt", mode=ProcessingMode.HYBRID_ACCURATE)
    assert output.profile.full_name == "Moksh Gupta"
    assert len(output.projects) == 1
    assert "AI Architect" in (output.projects[0].name or "")


def test_pydantic_validation_error_and_mongodb_upload_workflow():
    with pytest.raises(Exception):
        ResumeOutput.model_validate({"profile": {"email": 12345}, "education": "invalid"})

    # Valid ResumeOutput upload through MongoDBClient (mocked PyMongo collection)
    client = MongoDBClient(uri="mongodb://localhost:27017")
    mock_col = MagicMock()
    mock_col.update_one.return_value = MagicMock(upserted_id="507f1f77bcf86cd799439011")
    client._client = MagicMock()
    client._client.__getitem__.return_value.__getitem__.return_value = mock_col

    sample = ResumeOutput(
        profile=Profile(
            full_name="Moksh Gupta",
            email="mokshgupta188@gmail.com",
            phone="+91-9713163751",
            summary="AI engineering student.",
        ),
        education=[
            EducationItem(
                institution="Lakshmi Narain College of Technology, Bhopal",
                degree="B.Tech",
                course="B.Tech",
                field_of_study="CSE",
                specialization="CSE",
                start_date="2023",
                end_date="2027",
                start_year=2023,
                end_year=2027,
                grade_or_gpa="8.68/10",
                cgpa=8.68,
            )
        ],
        technical_skills=TechnicalSkills(technologies=["Python", "FastAPI"]),
        metadata=Metadata(
            created_at="2026-12-08T00:00:00Z",
            parsed_at="2026-12-08T00:00:00Z",
            file_name="moksh.pdf",
            file_hash="abc123",
            file_size_bytes=1024,
        ),
    )

    upload_res = client.upload_resume(sample, reject_invalid=False)
    assert upload_res["document_id"] == "507f1f77bcf86cd799439011"
    mock_col.update_one.assert_called_once()


def test_full_moksh_placement_layout_pdf_extraction():
    moksh_text = """Moksh Gupta
Bhopal, MP | +91-9713163751 | mokshgupta188@gmail.com
https://github.com/moksh555 | https://www.linkedin.com/in/moksh-gupta/

SUMMARY
AI and full-stack software engineering undergraduate building agentic workflows, hybrid RAG code analysis tools, and scalable backend services. Qualified GATE DA 2025 with 300+ DSA problems solved.

TECHNICAL SKILLS
Programming Languages: Python, TypeScript, JavaScript, SQL, C++
AI/ML: LangGraph, LangChain, CrewAI, ChromaDB, BM25, RAG
Backend: FastAPI, Node.js, Express
Frontend: Next.js, React, Tailwind CSS
Databases: PostgreSQL, MongoDB, Redis
Cloud & DevOps: AWS, Docker, GitHub Actions
Frameworks & Libraries: Tree-sitter, Socket.IO, LiveKit
Tools: Git, GitHub, Postman

PROJECTS
AI Architect — Multi-Agent Code Review Platform
Built an AI-powered code review platform for automated repository analysis featuring Hybrid RAG, AST-based Tree-sitter code indexing, and multi-agent security, performance, and maintainability analysis.
Technologies: LangGraph, FastAPI, Next.js, Tree-sitter, ChromaDB, BM25

AppletHive — Real-Time Collaborative Developer Workspace
Developed a real-time multi-room collaborative workspace supporting live shared code editing and low-latency voice communication.
Technologies: Next.js, Node.js, PostgreSQL, Socket.IO, LiveKit

EXPERIENCE
Software Engineering Intern | Acmegrade × Mood Indigo, IIT Bombay
Jun 2024 - Aug 2024
Built full-stack web features and collaborated across agile product sprints.

System Administrator Virtual Intern | ServiceNow
May 2024 - Jul 2024
Configured workflows, ITSM modules, and automated service catalog items.

EDUCATION
B.Tech in Computer Science & Engineering, Lakshmi Narain College of Technology, Bhopal
2023 - 2027 | CGPA: 8.68/10
Class XII — Senior Secondary School
2023 | 95.4%
Class X — High School
2021 | 96.2%

ACHIEVEMENTS
Qualified GATE DA 2025
Runner-Up at IIT Innovation Hackathon 2025
Solved 300+ DSA problems across coding platforms

CERTIFICATIONS
Nasscom FutureSkills Prime — Digital 101 (Gold Category, 100%, 2025)
Nasscom FutureSkills Prime — Data Science Essentials (96%, 2025)
Cisco — CCNA Introduction to Networks (2024)
Cisco — Cybersecurity Essentials (2024)
ServiceNow — Certified System Administrator Track (2024)
NPTEL — Programming in Python (2024)
AWS — Cloud Foundations (2024)
MongoDB — Python Developer Path (2025)
Postman — API Fundamentals Student Expert (2025)
"""
    pdf_bytes = _text_to_pdf_bytes(moksh_text)
    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    output, _ = orch.parse(pdf_bytes, "Moksh_Gupta_Resume.pdf")
    target = to_target_resume_json(output)

    # Validate strict Pydantic schema round-trip
    ResumeJSONSchema.model_validate(target)

    # Profile
    assert target["profile"]["full_name"] == "Moksh Gupta"
    assert target["profile"]["contact"]["email"] == "mokshgupta188@gmail.com"
    assert target["profile"]["contact"]["phone"] == "+91-9713163751"
    assert "moksh555" in (target["profile"]["links"]["github"] or "")
    assert "moksh-gupta" in (target["profile"]["links"]["linkedin"] or "")
    assert "GATE DA 2025" in (target["profile"]["summary"] or "")

    # Education
    assert target["education"]["degree"]["cgpa"] == pytest.approx(8.68, abs=0.01)
    assert target["education"]["degree"]["end_year"] == 2027
    assert target["education"]["schooling"]["class_12_percentage"] == pytest.approx(95.4, abs=0.1)
    assert target["education"]["schooling"]["class_10_percentage"] == pytest.approx(96.2, abs=0.1)

    # Projects
    proj_by_name = {p["name"]: p for p in target["projects"]}
    assert "AI Architect" in proj_by_name
    assert "AppletHive" in proj_by_name
    ai_arch = proj_by_name["AI Architect"]
    assert ai_arch["subtitle"] == "Multi-Agent Code Review Platform"
    for tech in ("LangGraph", "FastAPI", "Next.js", "Tree-sitter", "ChromaDB", "BM25"):
        assert tech in ai_arch["technologies"]
    assert len(ai_arch["features"]) >= 3

    # Experience
    assert len(target["experience"]) == 2
    assert any("Acmegrade" in (e["company"] or "") for e in target["experience"])
    assert any(e["employment_type"] == "virtual_internship" for e in target["experience"])

    # Achievements & Certifications
    assert len(target["achievements"]) >= 3
    assert len(target["certifications"]) == 9
    assert all(c["name"] for c in target["certifications"])


def test_diverse_certification_formats_and_multiline_wrapped_pdfs():
    resume_txt = """Ananya Verma
ananya@example.com | +91-9811111111

CERTIFICATIONS & COURSES
• Java and Spring Boot Certification - Udemy (2025)
• AWS Certified Solutions Architect | Amazon Web Services | Mar 2025
• Machine Learning Specialization
  Coursera (2024)
  Credential ID: ML-99210
  https://coursera.org/verify/ML99210
• Python for Everybody - 2024
• Cisco CCNAv7: Introduction to Networks (Cisco, 2024)
"""
    pdf_bytes = _text_to_pdf_bytes(resume_txt)
    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    output, _ = orch.parse(pdf_bytes, "certs_test.pdf")
    target = to_target_resume_json(output)

    certs = target["certifications"]
    assert len(certs) == 5, f"Expected 5 merged certs, got: {certs}"

    udemy = next(c for c in certs if "Spring Boot" in c["name"])
    assert udemy["issuing_organization"] == "Udemy"
    assert udemy["year"] == 2025
    assert set(udemy["skills"]) >= {"Java", "Spring Boot"}

    aws = next(c for c in certs if "Solutions Architect" in c["name"])
    assert aws["issuing_organization"] == "Amazon Web Services"
    assert aws["issue_date"] == "Mar 2025"
    assert aws["year"] == 2025

    ml = next(c for c in certs if "Machine Learning" in c["name"])
    assert ml["issuing_organization"] == "Coursera"
    assert ml["year"] == 2024
    assert ml["credential_id"] == "ML-99210"
    assert ml["credential_url"] == "https://coursera.org/verify/ML99210"

    py = next(c for c in certs if "Python for Everybody" in c["name"])
    assert py["name"] == "Python for Everybody"
    assert py["year"] == 2024

    cisco = next(c for c in certs if "CCNAv7" in c["name"])
    assert cisco["issuing_organization"] == "Cisco"
    assert cisco["year"] == 2024
    assert "CCNAv7: Introduction to Networks" in cisco["name"]
