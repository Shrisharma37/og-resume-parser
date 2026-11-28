"""
tests/test_knowledge_base_accuracy.py
Comprehensive tests for the knowledge-base-driven accuracy upgrades across
PDF layout, section mapping, skills, dates, profile, education, experience,
projects, and orchestrator quality-based AI merge.
"""

from unittest.mock import MagicMock
import fitz

from src.extractors.pdf_extractor import extract_pdf_data
from src.orchestrator import ProcessingMode, ResumeParserOrchestrator
from src.parsers.date_parser import normalize_iso_date, parse_date_details, parse_date_range
from src.parsers.education_parser import parse_education_section
from src.parsers.experience_parser import parse_experience
from src.parsers.heuristic_parser import extract_profile
from src.parsers.projects_parser import parse_projects
from src.parsers.section_mapper import _match_section_header, split_into_sections
from src.parsers.skills_parser import extract_skills


def test_two_column_pdf_reconstruction():
    """Two-column PDF text should be extracted column-by-column rather than interleaved."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)

    # Full-width top banner
    page.insert_text(fitz.Point(72, 50), "Aarav Sharma - Software Engineer", fontsize=14)

    # Left column (x ~ 50..240)
    left_lines = [
        "SKILLS",
        "Python, FastAPI, Docker",
        "PostgreSQL, Redis",
        "EDUCATION",
        "B.Tech in Computer Science",
        "NIT Bhopal (2020 - 2024)",
        "CGPA: 8.9 / 10",
    ]
    for idx, line in enumerate(left_lines):
        page.insert_text(fitz.Point(50, 120 + idx * 20), line, fontsize=10)

    # Right column (x ~ 330..560)
    right_lines = [
        "EXPERIENCE",
        "Backend Engineer | CloudScale Labs",
        "Jan 2024 - Present",
        "- Built distributed microservices",
        "- Reduced API latency by 40 percent",
        "PROJECTS",
        "AI Resume Parser | Python, LangChain",
        "- Automated structured extraction",
    ]
    for idx, line in enumerate(right_lines):
        page.insert_text(fitz.Point(330, 120 + idx * 20), line, fontsize=10)

    pdf_bytes = doc.tobytes()
    doc.close()

    extracted = extract_pdf_data(pdf_bytes, "two_col.pdf")
    text = extracted["text"]

    # Left column sections should appear together before right column EXPERIENCE
    assert text.find("Aarav Sharma") < text.find("SKILLS")
    assert text.find("NIT Bhopal") < text.find("EXPERIENCE")
    assert text.find("Backend Engineer") < text.find("PROJECTS")


def test_section_mapper_subheaders_do_not_break_parent():
    """Sub-headers like 'Tech Stack:' or 'Languages:' inside parent sections must stay inside parent."""
    resume = (
        "Summary\n"
        "Backend engineer focused on distributed systems and AI pipelines.\n\n"
        "Technical Stack\n"
        "Languages\n"
        "Python, TypeScript, Go\n"
        "Frameworks\n"
        "FastAPI, Next.js\n\n"
        "Projects\n"
        "RAG Search Assistant\n"
        "Tech Stack:\n"
        "Python, LangChain, ChromaDB\n"
        "Key Features\n"
        "- Sub-second vector search\n\n"
        "Positions of Responsibility\n"
        "Tech Club Lead | LNCT ACM Chapter\n"
        "2023 - 2024\n"
        "- Mentored 40 students in open source.\n"
    )
    sections = split_into_sections(resume)

    assert "summary" in sections
    assert "distributed systems" in sections["summary"]

    assert "skills" in sections
    assert "FastAPI" in sections["skills"]
    assert "Next.js" in sections["skills"]

    assert "projects" in sections
    assert "ChromaDB" in sections["projects"]
    assert "Sub-second vector search" in sections["projects"]

    assert "experience" in sections
    assert "LNCT ACM Chapter" in sections["experience"]


def test_expanded_skills_and_strict_case_precision():
    """Expanded KB skills normalize cleanly while prose/company false positives stay masked."""
    text = (
        "Skills: PyTorch, Hugging Face, LangChain, Tailwind CSS, Shadcn UI, "
        "Power BI, FastAPI, RAG, LLM, K8s, GitHub Actions, ChromaDB.\n"
        "Ready to go live at GoDaddy and Docker Inc. "
        "Looking for 50 ml solutions and ai research."
    )
    result = extract_skills(text)
    all_skills = {s for bucket in result.values() for s in bucket}

    assert "PyTorch" in all_skills
    assert "Hugging Face" in all_skills
    assert "LangChain" in all_skills
    assert "Tailwind CSS" in all_skills
    assert "Shadcn UI" in all_skills
    assert "Power BI" in all_skills
    assert "FastAPI" in all_skills
    assert "Retrieval-Augmented Generation" in all_skills
    assert "Large Language Models" in all_skills
    assert "Kubernetes" in all_skills
    assert "GitHub Actions" in all_skills
    assert "ChromaDB" in all_skills

    # Negative context / strict case rejections
    assert "Go" not in all_skills
    assert "Docker" not in all_skills
    assert "Machine Learning" not in all_skills
    assert "Artificial Intelligence" not in all_skills


def test_profile_name_location_and_url_filtering():
    """Name skips headlines, location ignores colleges/companies, and asset URLs are filtered."""
    raw = (
        "CURRICULUM VITAE\n"
        "Software Engineer | Open to Work\n"
        "Priya Verma\n"
        "Location: Bengaluru, Karnataka, India\n"
        "Email: priya.verma@example.com | Phone: +91 98765 43210\n"
        "LinkedIn: priya-verma-dev\n"
        "GitHub: priyaverma99\n"
        "Portfolio: https://priyaverma.dev\n"
        "https://fonts.googleapis.com/css2?family=Inter\n"
        "https://cdn.example.com/avatar.png\n"
    )
    p = extract_profile(raw, raw)

    assert p.full_name == "Priya Verma"
    assert p.location == "Bengaluru, Karnataka, India"
    assert p.phone == "+91 98765 43210"
    assert p.linkedin_url == "https://linkedin.com/in/priya-verma-dev"
    assert p.github_url == "https://github.com/priyaverma99"
    assert p.portfolio_url == "https://priyaverma.dev"


def test_expanded_date_formats():
    """Supports MM/YYYY, YYYY-MM, dotted months, seasons, abbreviated years, and Pursuing."""
    assert parse_date_range("10/2021 - 03/2024") == ("Oct 2021", "Mar 2024")
    assert parse_date_range("Sept. 2023 - Present") == ("Sep 2023", "Present")
    assert parse_date_range("'21 - '24") == ("2021", "2024")
    assert parse_date_range("Summer 2024") == (None, "Jun 2024")
    assert normalize_iso_date("10/2021") == "2021-10"
    assert normalize_iso_date("2024-07") == "2024-07"

    details = parse_date_details("2023 - Currently Pursuing")
    assert details["start_date"] == "2023"
    assert details["end_date"] == "Present"
    assert details["is_expected"] is True


def test_education_tight_blocks_and_sgpa():
    """Tightly packed education entries without blank lines split properly."""
    edu_text = (
        "M.Tech in Artificial Intelligence and Machine Learning\n"
        "IIT Hyderabad\n"
        "2022 - 2024\n"
        "SGPA: 9.1 / 10\n"
        "B.E. in Electronics and Communication Engineering\n"
        "RGPV Bhopal\n"
        "2018 - 2022\n"
        "Percentage: 84.5%"
    )
    items = parse_education_section(edu_text)
    assert len(items) == 2
    assert items[0].institution == "IIT Hyderabad"
    assert "Artificial Intelligence" in (items[0].field_of_study or "")
    assert items[0].grade_or_gpa == "9.1 / 10"

    assert items[1].institution == "RGPV Bhopal"
    assert "84.5" in (items[1].grade_or_gpa or "")


def test_experience_classification_wrapping_and_technologies():
    """Experience detects internship/volunteer types, merges wrapped bullets, and extracts tech."""
    exp_text = (
        "SDE Intern | FinTech Innovations Pvt Ltd\n"
        "05/2024 - 08/2024\n"
        "• Built high-throughput REST APIs using FastAPI and\n"
        "PostgreSQL for real-time payment reconciliation.\n"
        "Tech Stack: Python, FastAPI, Docker\n"
    )
    records = parse_experience(exp_text)
    assert len(records) == 1
    rec = records[0]
    assert rec.experience_type == "internship"
    assert rec.start_date == "2024-05"
    assert rec.end_date == "2024-08"
    assert len(rec.highlights) == 1
    assert "reconciliation" in rec.highlights[0]
    assert "FastAPI" in rec.technologies
    assert "PostgreSQL" in rec.technologies
    assert "Docker" in rec.technologies


def test_projects_role_link_and_scoped_technologies():
    """Projects capture role, repo/demo link, and technologies without leaking into global skills."""
    proj_text = (
        "DocuMind RAG Assistant | Lead Developer\n"
        "Role: Backend Engineer\n"
        "https://github.com/alex/documind\n"
        "• Built a retrieval pipeline with LangChain and FAISS for PDFs.\n"
    )
    projects = parse_projects(proj_text)
    assert len(projects) == 1
    p = projects[0]
    assert p.name == "DocuMind RAG Assistant"
    assert p.role == "Backend Engineer"
    assert p.link == "https://github.com/alex/documind"
    assert "LangChain" in p.technologies
    assert "FAISS" in p.technologies


def test_orchestrator_summary_and_quality_ai_trigger():
    """Orchestrator wires summary locally and triggers AI when heuristics yield placeholder company."""
    raw_resume = (
        "Rohan Mehta\n"
        "rohan@example.com | Pune, Maharashtra, India\n\n"
        "Summary\n"
        "Full stack engineer with 3 years of experience building cloud platforms.\n\n"
        "Skills\n"
        "Python, React\n\n"
        "Experience\n"
        "Worked on internal microservices and payment gateways from 2022 to 2024.\n"
    )

    orchestrator = ResumeParserOrchestrator(
        gemini_api_key="mock_key", default_mode=ProcessingMode.HYBRID_ACCURATE
    )
    mock_llm = MagicMock()
    mock_llm.is_available.return_value = True
    mock_llm.parse_targeted_sections.return_value = {
        "summary": None,
        "location": None,
        "experience": [
            {
                "company": "PayFlow Systems",
                "role": "Backend Engineer",
                "experience_type": "full_time",
                "start_date": "2022",
                "end_date": "2024",
                "description": "Worked on internal microservices and payment gateways.",
                "technologies": ["Python"],
            }
        ],
        "projects": [],
    }
    orchestrator.llm_parser = mock_llm
    orchestrator.extract_document_data = MagicMock(
        return_value={
            "text": raw_resume,
            "file_name": "rohan.pdf",
            "file_hash": "hash123",
            "file_size": 2048,
            "is_scanned": False,
        }
    )

    result, metrics = orchestrator.parse(b"dummy", "rohan.pdf", mode=ProcessingMode.HYBRID_ACCURATE)

    # Summary populated locally without needing AI overwrite
    assert result.profile.summary == "Full stack engineer with 3 years of experience building cloud platforms."
    assert result.profile.location == "Pune, Maharashtra, India"
    # Project tech never polluted technical_skills
    assert result.technical_skills.technologies == ["Python", "React"]
    # AI triggered due to missing/placeholder company in narrative experience
    assert metrics["ai_invoked"] is True
    assert result.experience[0].company == "PayFlow Systems"
    assert result.experience[0].role == "Backend Engineer"
    assert "quality" in metrics
