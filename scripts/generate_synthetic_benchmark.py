"""
scripts/generate_synthetic_benchmark.py
Reproducibly generates 10 synthetic benchmark resumes (.pdf, .docx, scanned image .pdf)
and their manually verified ground-truth JSON specifications under benchmark/.

IMPORTANT:
- Uses 100% synthetic candidate names, @example.com/@example.org emails, and dummy sequential phones.
- Ground-truth JSONs are authored directly from the document specification, NEVER from parser or LLM output.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import docx
import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_RESUMES_DIR = REPO_ROOT / "benchmark" / "resumes" / "synthetic"
SYNTHETIC_GT_DIR = REPO_ROOT / "benchmark" / "ground_truth" / "synthetic"


def _ensure_dirs() -> None:
    for sub in ("pdf", "docx", "scanned_pdf"):
        (SYNTHETIC_RESUMES_DIR / sub).mkdir(parents=True, exist_ok=True)
    SYNTHETIC_GT_DIR.mkdir(parents=True, exist_ok=True)


def _write_digital_pdf(
    path: Path,
    pages_lines: List[List[str]],
    links: Optional[List[Tuple[int, fitz.Rect, str]]] = None,
) -> None:
    doc = fitz.open()
    for page_lines in pages_lines:
        page = doc.new_page(width=612, height=842)
        y = 48
        for ln in page_lines:
            if ln:
                page.insert_text(fitz.Point(44, y), ln, fontsize=9.5)
            y += 16
    if links:
        for page_idx, rect, uri in links:
            doc[page_idx].insert_link({"kind": fitz.LINK_URI, "from": rect, "uri": uri})
    doc.save(str(path))
    doc.close()


def _write_two_column_pdf(
    path: Path,
    banner: List[str],
    left_lines: List[str],
    right_lines: List[str],
) -> None:
    doc = fitz.open()
    page = doc.new_page(width=612, height=842)
    y_top = 44
    for ln in banner:
        page.insert_text(fitz.Point(44, y_top), ln, fontsize=10)
        y_top += 18

    y_left = 104
    for ln in left_lines:
        if ln:
            page.insert_text(fitz.Point(44, y_left), ln, fontsize=9)
        y_left += 16

    y_right = 104
    for ln in right_lines:
        if ln:
            page.insert_text(fitz.Point(320, y_right), ln, fontsize=9)
        y_right += 16

    doc.save(str(path))
    doc.close()


def _load_pil_font(size: int = 20) -> Any:
    candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _write_scanned_pdf(path: Path, pages_lines: List[List[str]]) -> None:
    """Renders text onto clean PNGs and embeds them as full-page images (zero text layer)."""
    font = _load_pil_font(size=20)
    doc = fitz.open()
    for page_lines in pages_lines:
        img = Image.new("RGB", (1240, 1754), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        y = 70
        for ln in page_lines:
            if ln:
                draw.text((70, y), ln, fill=(15, 15, 15), font=font)
            y += 38
        page = doc.new_page(width=595, height=842)
        import io
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        page.insert_image(fitz.Rect(0, 0, 595, 842), stream=buf.getvalue())
    doc.save(str(path))
    doc.close()


def _write_docx_file(
    path: Path,
    paragraphs: List[Tuple[str, bool]],
    education_table: Optional[List[List[str]]] = None,
    insert_table_after_heading: Optional[str] = None,
) -> None:
    doc = docx.Document()
    for text, is_heading in paragraphs:
        if is_heading:
            doc.add_heading(text, level=2)
        else:
            doc.add_paragraph(text)
        if education_table and insert_table_after_heading and text.strip().upper() == insert_table_after_heading.upper():
            table = doc.add_table(rows=len(education_table), cols=len(education_table[0]))
            for r_idx, row in enumerate(education_table):
                for c_idx, cell in enumerate(row):
                    table.rows[r_idx].cells[c_idx].text = cell
    if education_table and not insert_table_after_heading:
        table = doc.add_table(rows=len(education_table), cols=len(education_table[0]))
        for r_idx, row in enumerate(education_table):
            for c_idx, cell in enumerate(row):
                table.rows[r_idx].cells[c_idx].text = cell
    doc.save(str(path))


def _save_gt(sample_id: str, payload: Dict[str, Any]) -> None:
    out_path = SYNTHETIC_GT_DIR / f"{sample_id}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def generate_all() -> List[str]:
    _ensure_dirs()
    generated_ids: List[str] = []

    # 1. Single-column PDF: Backend engineer with negated & aspirational traps
    s1_id = "syn_01_single_col_backend"
    s1_rel = "benchmark/resumes/synthetic/pdf/syn_01_single_col_backend.pdf"
    _write_digital_pdf(
        REPO_ROOT / s1_rel,
        [[
            "Rohan Verma",
            "rohan.verma@example.com | +1-555-0141 | Austin, TX",
            "https://linkedin.com/in/rohan-verma-dev | https://github.com/rohanvermadev",
            "",
            "SUMMARY",
            "Backend Engineer focused on distributed APIs and relational storage systems.",
            "",
            "EDUCATION",
            "University of Texas at Austin",
            "B.S. in Computer Science | 2019 - 2023 | GPA: 3.82/4.0",
            "",
            "TECHNICAL SKILLS",
            "Languages: Python, Go, SQL",
            "Frameworks & Infrastructure: FastAPI, Docker, PostgreSQL, Git",
            "",
            "EXPERIENCE",
            "CloudScale Labs | Backend Engineer | Jul 2023 - Present",
            "• Designed REST API endpoints in FastAPI for customer billing without using Redis.",
            "• Implemented user authentication and role-based access control backed by PostgreSQL.",
            "• Eager to learn Rust for low-latency gateway components.",
            "",
            "Nimbus Systems | Software Engineering Intern | May 2022 - Aug 2022",
            "• Built automated deployment scripts in Python and wrote unit tests with pytest.",
            "",
            "PROJECTS",
            "LedgerFlow — Transaction Audit Engine",
            "• Built event ingestion pipelines in Go and PostgreSQL.",
        ]],
    )
    _save_gt(s1_id, {
        "sample_id": s1_id,
        "resume_path": s1_rel,
        "file_type": "pdf",
        "layout_type": "single_column",
        "is_synthetic": True,
        "verified_by": "benchmark_author",
        "verified_at": "2026-12-03",
        "expected_ocr": {"requires_ocr": False, "expected_page_count": 1},
        "profile": {
            "full_name": "Rohan Verma",
            "email": "rohan.verma@example.com",
            "phone": "+1-555-0141",
            "location": "Austin, TX",
            "linkedin_url": "https://linkedin.com/in/rohan-verma-dev",
            "github_url": "https://github.com/rohanvermadev",
        },
        "education": [
            {
                "institution": "University of Texas at Austin",
                "degree": "B.S.",
                "field_of_study": "Computer Science",
                "start_date": "2019",
                "end_date": "2023",
                "grade_or_gpa": "3.82/4.0",
            }
        ],
        "experience": [
            {
                "company": "CloudScale Labs",
                "role": "Backend Engineer",
                "experience_type": "full_time",
                "start_date": "2023-07",
                "end_date": "Present",
                "expected_technologies": ["FastAPI", "PostgreSQL", "API Development", "Authentication"],
            },
            {
                "company": "Nimbus Systems",
                "role": "Software Engineering Intern",
                "experience_type": "internship",
                "start_date": "2022-05",
                "end_date": "2022-08",
                "expected_technologies": ["Python", "pytest", "Unit Testing"],
            },
        ],
        "projects": [
            {
                "title": "LedgerFlow — Transaction Audit Engine",
                "role": None,
                "expected_technologies": ["Go", "PostgreSQL"],
            }
        ],
        "skills": {
            "technical_skills": [
                "Python", "Go", "SQL", "FastAPI", "Docker", "PostgreSQL", "Git",
                "pytest", "API Development", "Authentication", "Unit Testing",
            ],
            "non_technical_skills": [],
            "contextual_skills": [
                {
                    "skill": "API Development",
                    "expected_source_section": "experience",
                    "expected_evidence_substrings": ["REST API endpoints"],
                },
                {
                    "skill": "Authentication",
                    "expected_source_section": "experience",
                    "expected_evidence_substrings": ["user authentication", "role-based access control"],
                },
                {
                    "skill": "Unit Testing",
                    "expected_source_section": "experience",
                    "expected_evidence_substrings": ["unit tests"],
                },
            ],
            "forbidden_skills": [
                {"skill": "Redis", "reason": "negated", "mention_text": "without using Redis"},
                {"skill": "Rust", "reason": "aspirational", "mention_text": "Eager to learn Rust"},
                {"skill": "Kubernetes", "reason": "absent", "mention_text": None},
            ],
        },
        "expected_absent_fields": [],
        "notes": "Tests standard single-column backend PDF with negated Redis and aspirational Rust.",
    })
    generated_ids.append(s1_id)

    # 2. Two-column PDF: ML engineer with banner + multiple degrees
    s2_id = "syn_02_two_column_ml"
    s2_rel = "benchmark/resumes/synthetic/pdf/syn_02_two_column_ml.pdf"
    _write_two_column_pdf(
        REPO_ROOT / s2_rel,
        banner=[
            "Ananya Nair | ML & NLP Engineer",
            "ananya.nair@example.org | +91 9000000021 | linkedin.com/in/ananya-nair-ml | github.com/ananyanairml",
        ],
        left_lines=[
            "EDUCATION",
            "IIT Madras",
            "M.Tech in Data Science",
            "2022 - 2024 | CGPA: 9.2/10",
            "NIT Calicut",
            "B.Tech in Computer Science",
            "2018 - 2022 | CGPA: 8.75/10",
            "",
            "SKILLS",
            "Python, PyTorch, Scikit-Learn",
            "Pandas, NumPy, SQL, OpenCV",
            "Docker, Git, ChromaDB",
        ],
        right_lines=[
            "EXPERIENCE",
            "VectorMind Research | ML Engineer | Jul 2024 - Present",
            "• Trained document embedding pipelines in Python and PyTorch.",
            "• Deployed inference containers with Docker and SQL telemetry.",
            "",
            "PROJECTS",
            "DocSearch — Hybrid Retrieval Assistant",
            "• Built vector and lexical search using ChromaDB and Python.",
            "• Evaluated retrieval ranking accuracy across 5k passages.",
            "VisionLane — Real-Time Road Segmentation",
            "• Implemented frame processing with OpenCV and NumPy.",
        ],
    )
    _save_gt(s2_id, {
        "sample_id": s2_id,
        "resume_path": s2_rel,
        "file_type": "pdf",
        "layout_type": "two_column",
        "is_synthetic": True,
        "verified_by": "benchmark_author",
        "verified_at": "2026-12-03",
        "expected_ocr": {"requires_ocr": False, "expected_page_count": 1},
        "profile": {
            "full_name": "Ananya Nair",
            "email": "ananya.nair@example.org",
            "phone": "+91 9000000021",
            "location": None,
            "linkedin_url": "https://linkedin.com/in/ananya-nair-ml",
            "github_url": "https://github.com/ananyanairml",
        },
        "education": [
            {
                "institution": "IIT Madras",
                "degree": "M.Tech",
                "field_of_study": "Data Science",
                "start_date": "2022",
                "end_date": "2024",
                "grade_or_gpa": "9.2/10",
            },
            {
                "institution": "NIT Calicut",
                "degree": "B.Tech",
                "field_of_study": "Computer Science",
                "start_date": "2018",
                "end_date": "2022",
                "grade_or_gpa": "8.75/10",
            },
        ],
        "experience": [
            {
                "company": "VectorMind Research",
                "role": "ML Engineer",
                "experience_type": "full_time",
                "start_date": "2024-07",
                "end_date": "Present",
                "expected_technologies": ["Python", "PyTorch", "Docker", "SQL"],
            }
        ],
        "projects": [
            {
                "title": "DocSearch — Hybrid Retrieval Assistant",
                "role": None,
                "expected_technologies": ["ChromaDB", "Python"],
            },
            {
                "title": "VisionLane — Real-Time Road Segmentation",
                "role": None,
                "expected_technologies": ["OpenCV", "NumPy"],
            },
        ],
        "skills": {
            "technical_skills": [
                "Python", "PyTorch", "Scikit-Learn", "Pandas", "NumPy",
                "SQL", "OpenCV", "Docker", "Git", "ChromaDB",
            ],
            "non_technical_skills": [],
            "contextual_skills": [],
            "forbidden_skills": [
                {"skill": "TensorFlow", "reason": "absent", "mention_text": None},
                {"skill": "AWS", "reason": "absent", "mention_text": None},
            ],
        },
        "expected_absent_fields": ["profile.location"],
        "notes": "Two-column layout with full-width header banner and schemeless social URLs.",
    })
    generated_ids.append(s2_id)

    # 3. DOCX with education table, parenthesized phone, aspirational Go
    s3_id = "syn_03_docx_tables_fullstack"
    s3_rel = "benchmark/resumes/synthetic/docx/syn_03_docx_tables_fullstack.docx"
    _write_docx_file(
        REPO_ROOT / s3_rel,
        paragraphs=[
            ("Kiran Kulkarni", False),
            ("kiran.kulkarni@example.edu • (555) 018-2233 • Seattle, WA", False),
            ("linkedin.com/in/kirankulkarni | github.com/kirankulkarni", False),
            ("EDUCATION", True),
            ("TECHNICAL SKILLS", True),
            ("Frontend: React, TypeScript, Next.js, Tailwind CSS", False),
            ("Backend & Data: Node.js, Express.js, PostgreSQL, Docker", False),
            ("EXPERIENCE", True),
            ("BrightCart Commerce | Full-Stack Developer | Jan 2023 - Aug 2025", False),
            ("• Developed checkout workflows in React, TypeScript, and Node.js.", False),
            ("• Added database migrations in PostgreSQL and unit tests with Jest.", False),
            ("• Planning to learn Go for microservice rewriting.", False),
            ("PROJECTS", True),
            ("PulseBoard — Incident Status Dashboard", False),
            ("• Built live alerting views in Next.js backed by Express.js APIs.", False),
        ],
        education_table=[
            ["Institution", "Degree", "Duration", "Score"],
            ["University of Washington", "B.S. in Informatics", "2019 - 2023", "3.9/4.0"],
            ["Lincoln High School", "High School Diploma", "2019", "94%"],
        ],
        insert_table_after_heading="EDUCATION",
    )
    _save_gt(s3_id, {
        "sample_id": s3_id,
        "resume_path": s3_rel,
        "file_type": "docx",
        "layout_type": "table_heavy",
        "is_synthetic": True,
        "verified_by": "benchmark_author",
        "verified_at": "2026-12-03",
        "expected_ocr": {"requires_ocr": False, "expected_page_count": 1},
        "profile": {
            "full_name": "Kiran Kulkarni",
            "email": "kiran.kulkarni@example.edu",
            "phone": "(555) 018-2233",
            "location": "Seattle, WA",
            "linkedin_url": "https://linkedin.com/in/kirankulkarni",
            "github_url": "https://github.com/kirankulkarni",
        },
        "education": [
            {
                "institution": "University of Washington",
                "degree": "B.S.",
                "field_of_study": "Informatics",
                "start_date": "2019",
                "end_date": "2023",
                "grade_or_gpa": "3.9/4.0",
            },
            {
                "institution": "Lincoln High School",
                "degree": "High School Diploma",
                "field_of_study": None,
                "start_date": None,
                "end_date": "2019",
                "grade_or_gpa": "94%",
            },
        ],
        "experience": [
            {
                "company": "BrightCart Commerce",
                "role": "Full-Stack Developer",
                "experience_type": "full_time",
                "start_date": "2023-01",
                "end_date": "2025-08",
                "expected_technologies": ["React", "TypeScript", "Node.js", "PostgreSQL", "Jest", "Unit Testing"],
            }
        ],
        "projects": [
            {
                "title": "PulseBoard — Incident Status Dashboard",
                "role": None,
                "expected_technologies": ["Next.js", "Express.js", "API Development"],
            }
        ],
        "skills": {
            "technical_skills": [
                "React", "TypeScript", "Next.js", "Tailwind CSS", "Node.js",
                "Express.js", "PostgreSQL", "Docker", "Jest", "Unit Testing", "API Development",
            ],
            "non_technical_skills": [],
            "contextual_skills": [
                {
                    "skill": "Unit Testing",
                    "expected_source_section": "experience",
                    "expected_evidence_substrings": ["unit tests"],
                }
            ],
            "forbidden_skills": [
                {"skill": "Go", "reason": "aspirational", "mention_text": "Planning to learn Go"},
                {"skill": "MongoDB", "reason": "absent", "mention_text": None},
            ],
        },
        "expected_absent_fields": [],
        "notes": "DOCX with Word table education, bullet-separated header, and aspirational Go.",
    })
    generated_ids.append(s3_id)

    # 4. Glued header PDF + Unicode + annotations + Class X/XII/BTech + Virtual Internship + title-only trap
    s4_id = "syn_04_glued_header_unicode"
    s4_rel = "benchmark/resumes/synthetic/pdf/syn_04_glued_header_unicode.pdf"
    _write_digital_pdf(
        REPO_ROOT / s4_rel,
        [[
            "+91 9000000041JOSÉ GARCÍA # jose.garcia@example.org",
            "",
            "EDUCATION",
            "2027      B.Tech CSE                  National Institute of Technology    8.64/10",
            "2023      Class XII                   Central Academy                     93.8%",
            "2021      Class X                     Central Academy                     95.0%",
            "",
            "TECHNICAL SKILLS",
            "Python, Java, FastAPI, React, Docker, Git, Bash",
            "",
            "EXPERIENCE",
            "FinBridge Labs | Backend Intern | Feb 2025 - Apr 2025",
            "• Implemented transaction webhooks in FastAPI and Python.",
            "CloudOps Virtual Intern",
            "Jan 2026",
            "• Completed hands-on workflow automation labs using Docker.",
            "",
            "PROJECTS",
            "Python Utility — Log Rotation Runner",
            "• Automated daily server log compression and cleanup via Bash and cron.",
            "FleetView",
            "• Built a React dashboard showing container health metrics.",
        ]],
        links=[
            (0, fitz.Rect(44, 24, 210, 42), "https://www.linkedin.com/in/jose-garcia-dev"),
            (0, fitz.Rect(220, 24, 380, 42), "https://github.com/josegarciadev"),
        ],
    )
    _save_gt(s4_id, {
        "sample_id": s4_id,
        "resume_path": s4_rel,
        "file_type": "pdf",
        "layout_type": "glued_header",
        "is_synthetic": True,
        "verified_by": "benchmark_author",
        "verified_at": "2026-12-03",
        "expected_ocr": {"requires_ocr": False, "expected_page_count": 1},
        "profile": {
            "full_name": "José García",
            "email": "jose.garcia@example.org",
            "phone": "+91 9000000041",
            "location": None,
            "linkedin_url": "https://www.linkedin.com/in/jose-garcia-dev",
            "github_url": "https://github.com/josegarciadev",
        },
        "education": [
            {
                "institution": "National Institute of Technology",
                "degree": "B.Tech",
                "field_of_study": "CSE",
                "start_date": None,
                "end_date": "2027",
                "grade_or_gpa": "8.64/10",
            },
            {
                "institution": "Central Academy",
                "degree": "Class XII",
                "field_of_study": None,
                "start_date": None,
                "end_date": "2023",
                "grade_or_gpa": "93.8%",
            },
            {
                "institution": "Central Academy",
                "degree": "Class X",
                "field_of_study": None,
                "start_date": None,
                "end_date": "2021",
                "grade_or_gpa": "95.0%",
            },
        ],
        "experience": [
            {
                "company": "FinBridge Labs",
                "role": "Backend Intern",
                "experience_type": "internship",
                "start_date": "2025-02",
                "end_date": "2025-04",
                "expected_technologies": ["FastAPI", "Python"],
            },
            {
                "company": None,
                "role": "CloudOps Virtual Intern",
                "experience_type": "virtual_internship",
                "start_date": "2026-01",
                "end_date": None,
                "expected_technologies": ["Docker"],
            },
        ],
        "projects": [
            {
                "title": "Python Utility — Log Rotation Runner",
                "role": None,
                "expected_technologies": ["Bash"],
            },
            {
                "title": "FleetView",
                "role": None,
                "expected_technologies": ["React"],
            },
        ],
        "skills": {
            "technical_skills": ["Python", "Java", "FastAPI", "React", "Docker", "Git", "Bash"],
            "non_technical_skills": [],
            "contextual_skills": [],
            "forbidden_skills": [
                {
                    "skill": "Kubernetes",
                    "reason": "absent",
                    "mention_text": None,
                }
            ],
        },
        "expected_absent_fields": ["profile.location"],
        "notes": "Glued Unicode header, embedded PDF links, 3 education rows, virtual internship, title-only Python in project 1.",
    })
    generated_ids.append(s4_id)

    # 5. Minimal sparse PDF: tests that missing fields/sections are NOT counted as extraction success
    s5_id = "syn_05_minimal_missing_fields"
    s5_rel = "benchmark/resumes/synthetic/pdf/syn_05_minimal_missing_fields.pdf"
    _write_digital_pdf(
        REPO_ROOT / s5_rel,
        [[
            "Deepak Joshi",
            "deepak.joshi@example.com",
            "Bengaluru, India",
            "",
            "EDUCATION",
            "B.E. in Information Science | 2021 - 2025 | Visvesvaraya Technological University | CGPA: 8.1/10",
            "",
            "SKILLS",
            "Java, SQL, Git",
        ]],
    )
    _save_gt(s5_id, {
        "sample_id": s5_id,
        "resume_path": s5_rel,
        "file_type": "pdf",
        "layout_type": "minimal_sparse",
        "is_synthetic": True,
        "verified_by": "benchmark_author",
        "verified_at": "2026-12-03",
        "expected_ocr": {"requires_ocr": False, "expected_page_count": 1},
        "profile": {
            "full_name": "Deepak Joshi",
            "email": "deepak.joshi@example.com",
            "phone": None,
            "location": "Bengaluru, India",
            "linkedin_url": None,
            "github_url": None,
        },
        "education": [
            {
                "institution": "Visvesvaraya Technological University",
                "degree": "B.E.",
                "field_of_study": "Information Science",
                "start_date": "2021",
                "end_date": "2025",
                "grade_or_gpa": "8.1/10",
            }
        ],
        "experience": [],
        "projects": [],
        "skills": {
            "technical_skills": ["Java", "SQL", "Git"],
            "non_technical_skills": [],
            "contextual_skills": [],
            "forbidden_skills": [
                {"skill": "Spring Boot", "reason": "absent", "mention_text": None},
                {"skill": "Python", "reason": "absent", "mention_text": None},
            ],
        },
        "expected_absent_fields": [
            "profile.phone",
            "profile.linkedin_url",
            "profile.github_url",
            "experience",
            "projects",
        ],
        "notes": "Intentionally omits phone, social URLs, experience, and projects; validates missing-info abstention.",
    })
    generated_ids.append(s5_id)

    # 6. Multi-project DOCX: semantic skills, negated Kubernetes, Project C / Grade C label traps
    s6_id = "syn_06_docx_semantic_multi_project"
    s6_rel = "benchmark/resumes/synthetic/docx/syn_06_docx_semantic_multi_project.docx"
    _write_docx_file(
        REPO_ROOT / s6_rel,
        paragraphs=[
            ("Neha Sharma", False),
            ("neha.sharma@example.com | +91 9000000061", False),
            ("SKILLS", True),
            ("Python, Django, PostgreSQL", False),
            ("PROJECTS", True),
            ("OrderHub — Order Management Service", False),
            ("• Created REST API endpoints in Django and integrated PostgreSQL for persistence.", False),
            ("• Never used Kubernetes in production.", False),
            ("AccessGate", False),
            ("• Implemented user authentication with login, signup, and role-based access control.", False),
            ("• Project C benchmark note: achieved Grade C latency improvement on authentication-related tests.", False),
        ],
    )
    _save_gt(s6_id, {
        "sample_id": s6_id,
        "resume_path": s6_rel,
        "file_type": "docx",
        "layout_type": "single_column",
        "is_synthetic": True,
        "verified_by": "benchmark_author",
        "verified_at": "2026-12-03",
        "expected_ocr": {"requires_ocr": False, "expected_page_count": 1},
        "profile": {
            "full_name": "Neha Sharma",
            "email": "neha.sharma@example.com",
            "phone": "+91 9000000061",
            "location": None,
            "linkedin_url": None,
            "github_url": None,
        },
        "education": [],
        "experience": [],
        "projects": [
            {
                "title": "OrderHub — Order Management Service",
                "role": None,
                "expected_technologies": ["Django", "PostgreSQL", "API Development"],
            },
            {
                "title": "AccessGate",
                "role": None,
                "expected_technologies": ["Authentication"],
            },
        ],
        "skills": {
            "technical_skills": ["Python", "Django", "PostgreSQL", "API Development", "Authentication"],
            "non_technical_skills": [],
            "contextual_skills": [
                {
                    "skill": "API Development",
                    "expected_source_section": "projects",
                    "expected_evidence_substrings": ["REST API endpoints"],
                },
                {
                    "skill": "Authentication",
                    "expected_source_section": "projects",
                    "expected_evidence_substrings": ["user authentication", "role-based access control"],
                },
            ],
            "forbidden_skills": [
                {"skill": "Kubernetes", "reason": "negated", "mention_text": "Never used Kubernetes"},
                {"skill": "C", "reason": "unrelated_context", "mention_text": "Project C / Grade C"},
                {"skill": "JWT", "reason": "absent", "mention_text": None},
            ],
        },
        "expected_absent_fields": ["profile.location", "education", "experience"],
        "notes": "Validates standalone multi-project boundaries, semantic skills, negated Kubernetes, and Project C / Grade C traps.",
    })
    generated_ids.append(s6_id)

    # 7. Technical + Non-technical skills separation PDF (analytics & leadership)
    s7_id = "syn_07_non_technical_leadership"
    s7_rel = "benchmark/resumes/synthetic/pdf/syn_07_non_technical_leadership.pdf"
    _write_digital_pdf(
        REPO_ROOT / s7_rel,
        [[
            "Siddharth Menon",
            "siddharth.menon@example.org | +91 9000000071 | Pune, India",
            "",
            "EDUCATION",
            "Symbiosis Institute of Technology | B.Tech in Computer Science | 2020 - 2024 | CGPA: 8.4/10",
            "",
            "SKILLS",
            "Technical: Python, SQL, Pandas, Tableau, Excel",
            "Leadership & Soft Skills: Stakeholder Management, Team Leadership, Agile Scrum, Public Speaking",
            "",
            "EXPERIENCE",
            "InsightGrid Analytics | Business Data Analyst | Jun 2024 - Present",
            "• Automated weekly KPI dashboards using SQL, Pandas, and Tableau.",
            "• Facilitated cross-functional stakeholder reviews with product and operations leads.",
            "",
            "PROJECTS",
            "Customer Churn Cohort Study",
            "• Built cohort retention tables in SQL and Python for subscription analytics.",
        ]],
    )
    _save_gt(s7_id, {
        "sample_id": s7_id,
        "resume_path": s7_rel,
        "file_type": "pdf",
        "layout_type": "single_column",
        "is_synthetic": True,
        "verified_by": "benchmark_author",
        "verified_at": "2026-12-03",
        "expected_ocr": {"requires_ocr": False, "expected_page_count": 1},
        "profile": {
            "full_name": "Siddharth Menon",
            "email": "siddharth.menon@example.org",
            "phone": "+91 9000000071",
            "location": "Pune, India",
            "linkedin_url": None,
            "github_url": None,
        },
        "education": [
            {
                "institution": "Symbiosis Institute of Technology",
                "degree": "B.Tech",
                "field_of_study": "Computer Science",
                "start_date": "2020",
                "end_date": "2024",
                "grade_or_gpa": "8.4/10",
            }
        ],
        "experience": [
            {
                "company": "InsightGrid Analytics",
                "role": "Business Data Analyst",
                "experience_type": "full_time",
                "start_date": "2024-06",
                "end_date": "Present",
                "expected_technologies": ["SQL", "Pandas", "Tableau"],
            }
        ],
        "projects": [
            {
                "title": "Customer Churn Cohort Study",
                "role": None,
                "expected_technologies": ["SQL", "Python"],
            }
        ],
        "skills": {
            "technical_skills": ["Python", "SQL", "Pandas", "Tableau", "Excel"],
            "non_technical_skills": [
                "Stakeholder Management",
                "Team Leadership",
                "Agile Scrum",
                "Public Speaking",
            ],
            "contextual_skills": [],
            "forbidden_skills": [
                {"skill": "Power BI", "reason": "absent", "mention_text": None},
                {"skill": "Spark", "reason": "absent", "mention_text": None},
            ],
        },
        "expected_absent_fields": ["profile.linkedin_url", "profile.github_url"],
        "notes": "Verifies separation of technical tools vs non-technical leadership/communication skills.",
    })
    generated_ids.append(s7_id)

    # 8. DOCX with non-standard headers, Swift Corp disambiguation, and Docker-related hedge
    s8_id = "syn_08_docx_nonstandard_headers"
    s8_rel = "benchmark/resumes/synthetic/docx/syn_08_docx_nonstandard_headers.docx"
    _write_docx_file(
        REPO_ROOT / s8_rel,
        paragraphs=[
            ("Meera Deshpande", False),
            ("meera.deshpande@example.com | +91 9000000081 | Hyderabad, India", False),
            ("CORE COMPETENCIES", True),
            ("Java, Spring Boot, MySQL, Git, REST API", False),
            ("ACADEMIC BACKGROUND", True),
            ("Jawaharlal Nehru Technological University — B.Tech ECE (2018 - 2022) | 82%", False),
            ("CAREER HISTORY", True),
            ("Swift Corp | Software Engineer | Jul 2022 - Present", False),
            ("• Built backend billing services in Java and Spring Boot backed by MySQL.", False),
            ("• Familiar with Docker-related deployment discussions.", False),
            ("KEY INITIATIVES", True),
            ("Invoice Reconciliation Tool", False),
            ("• Designed REST endpoints in Java for automated ledger verification.", False),
        ],
    )
    _save_gt(s8_id, {
        "sample_id": s8_id,
        "resume_path": s8_rel,
        "file_type": "docx",
        "layout_type": "nonstandard_headers",
        "is_synthetic": True,
        "verified_by": "benchmark_author",
        "verified_at": "2026-12-03",
        "expected_ocr": {"requires_ocr": False, "expected_page_count": 1},
        "profile": {
            "full_name": "Meera Deshpande",
            "email": "meera.deshpande@example.com",
            "phone": "+91 9000000081",
            "location": "Hyderabad, India",
            "linkedin_url": None,
            "github_url": None,
        },
        "education": [
            {
                "institution": "Jawaharlal Nehru Technological University",
                "degree": "B.Tech",
                "field_of_study": "ECE",
                "start_date": "2018",
                "end_date": "2022",
                "grade_or_gpa": "82%",
            }
        ],
        "experience": [
            {
                "company": "Swift Corp",
                "role": "Software Engineer",
                "experience_type": "full_time",
                "start_date": "2022-07",
                "end_date": "Present",
                "expected_technologies": ["Java", "Spring Boot", "MySQL"],
            }
        ],
        "projects": [
            {
                "title": "Invoice Reconciliation Tool",
                "role": None,
                "expected_technologies": ["Java", "API Development"],
            }
        ],
        "skills": {
            "technical_skills": ["Java", "Spring Boot", "MySQL", "Git", "REST API", "API Development"],
            "non_technical_skills": [],
            "contextual_skills": [
                {
                    "skill": "API Development",
                    "expected_source_section": "projects",
                    "expected_evidence_substrings": ["REST endpoints"],
                }
            ],
            "forbidden_skills": [
                {"skill": "Swift", "reason": "unrelated_context", "mention_text": "Swift Corp"},
                {"skill": "Docker", "reason": "ambiguous_hedge", "mention_text": "Familiar with Docker-related"},
            ],
        },
        "expected_absent_fields": ["profile.linkedin_url", "profile.github_url"],
        "notes": "Tests non-standard section headers, company name 'Swift Corp' vs Swift language, and '-related' hedge.",
    })
    generated_ids.append(s8_id)

    # 9. Scanned single-page PDF (image-only, zero text layer)
    s9_id = "syn_09_scanned_clean_pdf"
    s9_rel = "benchmark/resumes/synthetic/scanned_pdf/syn_09_scanned_clean_pdf.pdf"
    _write_scanned_pdf(
        REPO_ROOT / s9_rel,
        [[
            "Arjun Malhotra",
            "arjun.malhotra@example.com | +91 9000000091 | Noida, India",
            "",
            "EDUCATION",
            "Delhi Technological University",
            "B.Tech in Software Engineering | 2020 - 2024 | CGPA: 8.7/10",
            "",
            "SKILLS",
            "Python, FastAPI, PostgreSQL, Docker, Git",
            "",
            "EXPERIENCE",
            "CoreStack Systems | Backend Developer | Jun 2024 - Present",
            "Built REST API services using FastAPI and PostgreSQL.",
            "",
            "PROJECTS",
            "TelemetryIngest",
            "Created batch log ingestion scripts in Python and Docker.",
        ]],
    )
    _save_gt(s9_id, {
        "sample_id": s9_id,
        "resume_path": s9_rel,
        "file_type": "scanned_pdf",
        "layout_type": "scanned_single_page",
        "is_synthetic": True,
        "verified_by": "benchmark_author",
        "verified_at": "2026-12-03",
        "expected_ocr": {"requires_ocr": True, "expected_page_count": 1},
        "profile": {
            "full_name": "Arjun Malhotra",
            "email": "arjun.malhotra@example.com",
            "phone": "+91 9000000091",
            "location": "Noida, India",
            "linkedin_url": None,
            "github_url": None,
        },
        "education": [
            {
                "institution": "Delhi Technological University",
                "degree": "B.Tech",
                "field_of_study": "Software Engineering",
                "start_date": "2020",
                "end_date": "2024",
                "grade_or_gpa": "8.7/10",
            }
        ],
        "experience": [
            {
                "company": "CoreStack Systems",
                "role": "Backend Developer",
                "experience_type": "full_time",
                "start_date": "2024-06",
                "end_date": "Present",
                "expected_technologies": ["FastAPI", "PostgreSQL", "API Development"],
            }
        ],
        "projects": [
            {
                "title": "TelemetryIngest",
                "role": None,
                "expected_technologies": ["Python", "Docker"],
            }
        ],
        "skills": {
            "technical_skills": ["Python", "FastAPI", "PostgreSQL", "Docker", "Git", "API Development"],
            "non_technical_skills": [],
            "contextual_skills": [],
            "forbidden_skills": [
                {"skill": "Kubernetes", "reason": "absent", "mention_text": None},
            ],
        },
        "expected_absent_fields": ["profile.linkedin_url", "profile.github_url"],
        "notes": "Pure raster image PDF with zero embedded text layer; exercises live OCR availability and scanned-PDF reporting.",
    })
    generated_ids.append(s9_id)

    # 10. Scanned multi-page PDF (2 raster pages, zero text layer)
    s10_id = "syn_10_scanned_multi_page"
    s10_rel = "benchmark/resumes/synthetic/scanned_pdf/syn_10_scanned_multi_page.pdf"
    _write_scanned_pdf(
        REPO_ROOT / s10_rel,
        [
            [
                "Priya Deshmukh",
                "priya.deshmukh@example.org | +1-555-0192 | Boston, MA",
                "",
                "SUMMARY",
                "DevOps and Cloud Engineer focused on CI/CD automation and Infrastructure as Code.",
                "",
                "EDUCATION",
                "Northeastern University",
                "M.S. in Information Systems | 2021 - 2023 | GPA: 3.75/4.0",
                "",
                "TECHNICAL SKILLS",
                "Terraform, Docker, AWS, Linux, Python, Git",
            ],
            [
                "EXPERIENCE",
                "HarborCloud Inc. | DevOps Engineer | Aug 2023 - Present",
                "Automated AWS infrastructure provisioning using Terraform and Python.",
                "Maintained Linux container runners using Docker.",
                "",
                "PROJECTS",
                "InfraDrift Checker",
                "Built configuration drift alerts in Python and Terraform.",
            ],
        ],
    )
    _save_gt(s10_id, {
        "sample_id": s10_id,
        "resume_path": s10_rel,
        "file_type": "scanned_pdf",
        "layout_type": "scanned_multi_page",
        "is_synthetic": True,
        "verified_by": "benchmark_author",
        "verified_at": "2026-12-03",
        "expected_ocr": {"requires_ocr": True, "expected_page_count": 2},
        "profile": {
            "full_name": "Priya Deshmukh",
            "email": "priya.deshmukh@example.org",
            "phone": "+1-555-0192",
            "location": "Boston, MA",
            "linkedin_url": None,
            "github_url": None,
        },
        "education": [
            {
                "institution": "Northeastern University",
                "degree": "M.S.",
                "field_of_study": "Information Systems",
                "start_date": "2021",
                "end_date": "2023",
                "grade_or_gpa": "3.75/4.0",
            }
        ],
        "experience": [
            {
                "company": "HarborCloud Inc.",
                "role": "DevOps Engineer",
                "experience_type": "full_time",
                "start_date": "2023-08",
                "end_date": "Present",
                "expected_technologies": ["AWS", "Terraform", "Python", "Linux", "Docker"],
            }
        ],
        "projects": [
            {
                "title": "InfraDrift Checker",
                "role": None,
                "expected_technologies": ["Python", "Terraform"],
            }
        ],
        "skills": {
            "technical_skills": ["Terraform", "Docker", "AWS", "Linux", "Python", "Git"],
            "non_technical_skills": [],
            "contextual_skills": [],
            "forbidden_skills": [
                {"skill": "Kubernetes", "reason": "absent", "mention_text": None},
            ],
        },
        "expected_absent_fields": ["profile.linkedin_url", "profile.github_url"],
        "notes": "Two-page raster image PDF with zero embedded text layer; exercises multi-page OCR handling.",
    })
    generated_ids.append(s10_id)

    return generated_ids


if __name__ == "__main__":
    ids = generate_all()
    print(f"Generated {len(ids)} synthetic benchmark samples and manually verified ground-truth JSONs:")
    for sid in ids:
        print(f"  - {sid}")
