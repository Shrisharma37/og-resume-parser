"""
tests/test_placement_layout_regression.py
Comprehensive regression suite modeled on a multi-section placement resume PDF,
verifying Profile/Phone/Email artifact cleanup, Education standardization & numeric CGPA/%,
8-category Skills normalization, Project tech extraction (LangGraph, Tree-sitter, BM25),
Virtual Internship separation, 9 clean Certifications without embedded links,
5-state semantic validation, explainable confidence, and API response contracts.
"""

import fitz
import pytest

from src.orchestrator import ProcessingMode, ResumeParserOrchestrator
from src.schemas import EducationItem, Experience, Metadata, Profile, Project, ResumeOutput, TechnicalSkills
from src.validation.resume_validator import validate_resume


def _build_sample_placement_pdf_bytes() -> bytes:
    """Constructs a synthetic multi-section digital PDF reproducing glued-header placement layout and edge cases."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=1100)
    lines = [
        "Lakshmi Narain College of Technology",
        "+91 9000000001DEVANSH RAO # candidate.sample@example.com",
        "",
        "SUMMARY",
        "CSE (AI & ML) student with strong foundations in machine learning, computer vision, cloud computing, and full-stack development.",
        "",
        "EDUCATION",
        "Year      Degree                                    Institute                               Score",
        "2027      B.Tech CSE (AI & ML)                      Lakshmi Narain College of Technology      8.68/10",
        "2023      Class XII  Mathematics & Computer Science Delhi Public School                     95.4%",
        "2021      Class X                                   Kendriya Vidyalaya                      96.2%",
        "",
        "TECHNICAL SKILLS",
        "Languages & Frameworks: Python, Java, C++, JavaScript, SQL, FastAPI, Next.js, React, Express.js, Node.js, Spring Boot",
        "AI/ML & Data: LangGraph, TensorFlow, PyTorch, Scikit-Learn, NumPy, Pandas, OpenCV, ChromaDB, BM25",
        "Databases, Cloud & Tools: PostgreSQL, MongoDB, MySQL, AWS, Azure, GCP, Docker, Git, Postman, Google Colab, Tree-sitter",
        "",
        "PROJECTS",
        "AppletHive — Decentralized Web3 Applet Marketplace",
        "• Developed a decentralized marketplace for discovering and executing blockchain-based applets.",
        "• Built a responsive React-based interface for seamless Web3 user experience.",
        "AI Architect — Multi-Agent Code Review Platform",
        "• Built an AI-powered code review platform using LangGraph, FastAPI, and Next.js for automated repository analysis.",
        "• Implemented hybrid RAG with Tree-sitter, ChromaDB, and BM25 for context-aware code retrieval.",
        "• Developed AI agents for security, performance, and maintainability analysis, generating structured review reports.",
        "",
        "EXPERIENCE",
        "Acmegrade × Mood Indigo, IIT Bombay",
        "AI Intern | Feb 2024 - Apr 2024",
        "• Worked on real-world datasets to develop and evaluate machine learning models.",
        "ServiceNow System Administrator Virtual Intern",
        "Apr 2026",
        "• Completed hands-on training in ServiceNow Administration, Workflow Automation, Reporting, and Agentic AI concepts.",
        "",
        "ACHIEVEMENTS",
        "• Qualified GATE 2026 (Data Science & AI)",
        "• Runner-Up — East India Blockchain Summit (IIT Kharagpur)",
        "• Solved 500+ DSA problems across coding platforms.",
        "",
        "CERTIFICATIONS",
        "• NVIDIA — Introduction to Transformer-Based Natural Language Processing (2025)",
        "• FutureSkills Prime (NASSCOM) — Certificate Program in Artificial Intelligence & Machine Learning (Gold Category, 2026)",
        "• FutureSkills Prime (NASSCOM) — Certificate Program in Cloud Computing Engineering (Azure / AWS) (Gold Category, 2026)",
        "• DeepLearning.AI — Natural Language Processing in TensorFlow (2025)",
        "• Google Cloud — Introduction to Large Language Models (2025)",
        "• ServiceNow University — System Administration Virtual Internship Program (2026)",
        "• Cisco — CCNA: Introduction to Networks (2026)",
        "• Cisco — CCNA: Switching, Routing & Wireless Essentials (2026)",
        "• Cisco — CCNA: Enterprise Networking, Security & Automation (2026)",
    ]

    y = 40
    for ln in lines:
        if ln:
            page.insert_text(fitz.Point(40, y), ln, fontsize=9)
        y += 18

    # Embedded PDF link annotations matching multi-link header layout
    page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(40, 20, 200, 35), "uri": "http://www.linkedin.com/in/candidate-sample-0001"})
    page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(210, 20, 350, 35), "uri": "https://github.com/CANDIDATESAMPLE01"})
    page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(360, 20, 500, 35), "uri": "mailto:candidate.sample@example.com"})

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_placement_layout_full_regression():
    pdf_bytes = _build_sample_placement_pdf_bytes()
    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)

    output, metrics = orch.parse(pdf_bytes, "sample_placement_resume.pdf", mode=ProcessingMode.LOCAL_FAST)
    structured = orch.parse_normalized(pdf_bytes, "sample_placement_resume.pdf", mode=ProcessingMode.LOCAL_FAST)

    # 1. API Response Contract check
    assert "normalized_resume" in structured
    assert "normalization_report" in structured
    assert "semantic_validation_report" in structured
    assert "confidence" in structured
    assert "ai_repairs" in structured

    norm = structured["normalized_resume"]
    sem = structured["semantic_validation_report"]

    # 2. Profile assertions
    assert output.profile.full_name == "Devansh Rao"
    assert output.profile.phone == "+91 9000000001"
    assert output.profile.email == "candidate.sample@example.com"
    assert "linkedin.com/in/candidate-sample-0001" in (output.profile.linkedin_url or "")
    assert "github.com/candidatesample01" in (output.profile.github_url or "").lower()
    assert norm["profile"]["full_name"] == "Devansh Rao"
    assert norm["profile"]["phone"] == "+91 9000000001"
    assert norm["profile"]["email"] == "candidate.sample@example.com"
    assert sem["field_states"].get("profile.location") == "MISSING"

    # 3. Education assertions
    assert len(norm["education"]) == 3
    btech = norm["education"][0]
    assert btech["degree"] == "Bachelor of Technology"
    assert btech["original_degree"] == "B.Tech"
    assert "Computer Science and Engineering" in (btech["specialization"] or "")
    assert "LNCT" in (btech["institution"] or "") or "Lakshmi Narain" in (btech["institution"] or "")
    assert btech["end_date"] == "2027"
    assert btech["grade"]["value"] == 8.68
    assert btech["grade"]["scale"] == 10.0

    cls12 = norm["education"][1]
    assert cls12["degree"] == "Higher Secondary (Class XII)"
    assert "Mathematics" in (cls12["specialization"] or "")
    assert cls12["grade"]["value"] == 95.4
    assert cls12["end_date"] == "2023"

    cls10 = norm["education"][2]
    assert cls10["degree"] == "Secondary Education (Class X)"
    assert cls10["grade"]["value"] == 96.2
    assert cls10["end_date"] == "2021"

    # 4. Skills assertions (8 categories + no generic User Experience in technologies)
    cats = norm["skills"]["categories"]
    for req_cat in (
        "Programming Languages",
        "AI/ML",
        "Backend",
        "Frontend",
        "Cloud & DevOps",
        "Databases",
        "Frameworks & Libraries",
        "Tools",
    ):
        assert req_cat in cats
    assert "User Experience" not in norm["skills"]["technologies"]
    assert "Python" in cats["Programming Languages"]
    assert "FastAPI" in cats["Backend"]
    assert "React" in cats["Frontend"]
    assert "AWS" in cats["Cloud & DevOps"]
    assert "PostgreSQL" in cats["Databases"]
    assert "Git" in cats["Tools"]

    # 5. Projects assertions
    proj_map = {p["title"]: p for p in norm["projects"]}
    assert any("AppletHive" in k for k in proj_map)
    ai_arch = next(v for k, v in proj_map.items() if "AI Architect" in k)
    for expected_tech in ("LangGraph", "FastAPI", "Next.js", "Tree-sitter", "ChromaDB", "BM25"):
        assert expected_tech in ai_arch["technologies"], f"Missing {expected_tech} in {ai_arch['technologies']}"
    assert "Artificial Intelligence" not in ai_arch["technologies"]
    assert "User Experience" not in ai_arch["technologies"]
    assert ai_arch["role"] is None
    assert sem["field_states"].get("projects[1].role") == "MISSING"

    # 6. Experience assertions (Virtual Internship separated from Full-time & Internship)
    assert len(norm["experience"]) == 2
    assert norm["experience"][0]["experience_type_label"] == "Internship"
    assert norm["experience"][0]["company"] == "Acmegrade × Mood Indigo, IIT Bombay"
    assert norm["experience"][1]["experience_type"] == "virtual_internship"
    assert norm["experience"][1]["experience_type_label"] == "Virtual Internship"
    assert norm["experience"][1]["company"] != "ACHIEVEMENTS"

    # 7. Certifications (exactly 9 clean items, zero Embedded Links / mailto / GitHub / LinkedIn)
    assert len(output.certifications) == 9
    assert len(norm["certifications"]) == 9
    for c in norm["certifications"]:
        low_raw = c["raw"].lower()
        assert "linkedin.com" not in low_raw
        assert "github.com" not in low_raw
        assert "mailto:" not in low_raw
        assert "embedded links" not in low_raw
        assert c["name"] and c["issuer"] and c["year"]

    # 8. Achievements preserved separately
    assert len(norm["achievements"]) >= 3


def test_5_state_validation_and_explainable_confidence_edge_cases():
    resume = ResumeOutput(
        profile=Profile(
            full_name="Lakshmi Narain College of Technology",  # Suspicious institution name
            email="invalid_email_address",  # INVALID
            phone="123",  # INVALID
            location=None,  # MISSING (not an error)
        ),
        education=[
            EducationItem(
                institution="LNCT Bhopal",
                degree="B.Tech",
                end_date="2027",
                grade_or_gpa="CGPA: 8.6",  # Missing explicit scale -> AMBIGUOUS
            )
        ],
        technical_skills=TechnicalSkills(technologies=["Python", "Python"]),  # Duplicate
        projects=[
            Project(
                title="AI App",
                description="Built with FastAPI.",
                technologies=["FastAPI", "Kubernetes"],  # Kubernetes unsupported in description
                role=None,  # MISSING (not an error)
            )
        ],
        experience=[
            Experience(
                company="Tech Corp",
                role="Intern",
                start_date="2025-06",
                end_date="2024-01",  # Contradictory dates -> INVALID
            )
        ],
        metadata=Metadata(
            created_at="2026-12-01T00:00:00Z",
            parsed_at="2026-12-01T00:00:00Z",
            file_name="edge.pdf",
            file_hash="edgehash",
            file_size_bytes=512,
        ),
    )

    rep = validate_resume(resume, original_text="LNCT Bhopal B.Tech CGPA: 8.6 FastAPI")
    sem = rep.semantic_validation_report
    conf = rep.confidence_breakdown

    assert sem["status"] == "failed"
    assert sem["field_states"]["profile.email"] == "INVALID"
    assert sem["field_states"]["profile.phone"] == "INVALID"
    assert sem["field_states"]["profile.location"] == "MISSING"
    assert sem["field_states"]["education[0].grade_or_gpa"] == "AMBIGUOUS"
    assert sem["field_states"]["projects[0].role"] == "MISSING"
    assert sem["field_states"]["experience[0].start_date"] == "INVALID"

    # Invalid fields never receive 1.0 confidence; sections with defects never get 1.0
    assert conf["fields"]["profile.email"] <= 0.25
    assert conf["sections"]["profile"] < 1.0
    assert conf["sections"]["education"] < 1.0
    assert conf["sections"]["experience"] < 1.0
