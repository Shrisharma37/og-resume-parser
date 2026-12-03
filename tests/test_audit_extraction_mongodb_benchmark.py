"""
tests/test_audit_extraction_mongodb_benchmark.py
Audit Phases 9, 10, and 11:
  - PDF (single-col, two-col, scanned/OCR, broken text), DOCX (headings, tables) extraction
  - Isolated mongomock persistence verifying evidence, states, audit trail, duplicates, and gating
  - Manually annotated 5-resume ground-truth benchmark computing Precision, Recall, F1, FP rate,
    evidence-grounding rate, and project-to-skill association accuracy
"""

import io
from unittest.mock import patch

import docx
import fitz
import mongomock
import pytest
from PIL import Image, ImageDraw

from src.ai.openai_repair_client import EntityPatch, FieldPatch, RepairResponse
from src.ai.patch_applier import apply_patches
from src.ai.repair_planner import RepairRequest, RepairTarget
from src.ai.repair_validator import RepairValidator
from src.adapters.legacy_resume_adapter import LegacyResumeAdapter
from src.database import MongoDBClient
from src.domain_models import CanonicalResume, Contact, Profile
from src.orchestrator import ProcessingMode, ResumeParserOrchestrator


def _build_digital_pdf(lines: list[str], links: list[str] | None = None) -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=612, height=900)
    y = 40
    for ln in lines:
        if ln:
            page.insert_text(fitz.Point(40, y), ln, fontsize=9)
        y += 16
    for i, uri in enumerate(links or []):
        page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(40, 20, 200, 35), "uri": uri})
    data = doc.tobytes()
    doc.close()
    return data


def _build_two_column_pdf(left_lines: list[str], right_lines: list[str], banner: list[str] | None = None) -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=612, height=900)
    y_top = 40
    for ln in banner or []:
        page.insert_text(fitz.Point(40, y_top), ln, fontsize=10)
        y_top += 16
    y_left = y_top + 10
    for ln in left_lines:
        if ln:
            page.insert_text(fitz.Point(36, y_left), ln, fontsize=8.5)
        y_left += 15
    y_right = y_top + 10
    for ln in right_lines:
        if ln:
            page.insert_text(fitz.Point(320, y_right), ln, fontsize=8.5)
        y_right += 15
    data = doc.tobytes()
    doc.close()
    return data


def _build_docx_with_tables() -> bytes:
    d = docx.Document()
    d.add_heading("Sneha Kulkarni", level=1)
    d.add_paragraph("sneha.kulkarni@example.com | +91 9000000001 | linkedin.com/in/snehakulkarni")

    d.add_heading("SKILLS", level=2)
    d.add_paragraph("Python, Java, PostgreSQL, Git")

    d.add_heading("EDUCATION", level=2)
    edu_tbl = d.add_table(rows=3, cols=4)
    rows_edu = [
        ("Year", "Degree", "Institute", "Score"),
        ("2025", "B.Tech CSE", "COEP Pune", "8.9/10"),
        ("2021", "Class XII", "Fergusson College", "94.0%"),
    ]
    for r_i, row_vals in enumerate(rows_edu):
        for c_i, val in enumerate(row_vals):
            edu_tbl.cell(r_i, c_i).text = val

    d.add_heading("EXPERIENCE", level=2)
    exp_tbl = d.add_table(rows=2, cols=3)
    exp_tbl.cell(0, 0).text = "FinBridge Systems"
    exp_tbl.cell(0, 1).text = "Backend Intern"
    exp_tbl.cell(0, 2).text = "Jan 2024 - Jun 2024"
    exp_tbl.cell(1, 0).text = "Highlights"
    exp_tbl.cell(1, 1).text = "Developed REST API endpoints using FastAPI and PostgreSQL."
    exp_tbl.cell(1, 2).text = ""

    d.add_heading("PROJECTS", level=2)
    d.add_paragraph("BudgetTrack")
    d.add_paragraph("• Built expense tracker using React and Node.js.")

    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def _build_scanned_pdf_bytes() -> bytes:
    img = Image.new("RGB", (600, 800), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 50, 50], fill="black")
    img_buf = io.BytesIO()
    img.save(img_buf, format="PNG")

    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(fitz.Rect(0, 0, 612, 792), stream=img_buf.getvalue())
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


# =========================================================================
# PHASE 9: Document Extraction (PDF, Two-Col PDF, Scanned/OCR, DOCX Tables, Edge Cases)
# =========================================================================

def test_phase9_docx_with_tables_and_headings():
    docx_bytes = _build_docx_with_tables()
    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    out, _ = orch.parse(docx_bytes, "sneha.docx", mode=ProcessingMode.LOCAL_FAST)

    assert out.profile.full_name == "Sneha Kulkarni"
    assert out.profile.email == "sneha.kulkarni@example.com"
    assert out.profile.linkedin_url == "https://linkedin.com/in/snehakulkarni"
    assert {"Python", "Java", "PostgreSQL", "Git"}.issubset(set(out.technical_skills.technologies))
    assert len(out.education) >= 2
    assert len(out.experience) >= 1
    assert "FastAPI" in out.experience[0].technologies
    assert "API Development" in out.experience[0].technologies
    assert len(out.projects) >= 1
    assert {"React", "Node.js"}.issubset(set(out.projects[0].technologies))


def test_phase9_two_column_pdf_reading_order_and_profile():
    pdf_bytes = _build_two_column_pdf(
        banner=["Vikram Rao | vikram.rao@example.com | +91 9000000002"],
        left_lines=[
            "SKILLS",
            "Python, FastAPI, Docker, SQL",
            "",
            "EDUCATION",
            "NIT Surathkal",
            "B.Tech CSE | 2020 - 2024 | 8.7/10",
        ],
        right_lines=[
            "EXPERIENCE",
            "PayScale Inc | Software Engineer | Jul 2024 - Present",
            "• Created REST endpoints using FastAPI and PostgreSQL.",
            "",
            "PROJECTS",
            "CodeLint",
            "• Built static code analyzer in Python.",
        ],
    )
    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    out, _ = orch.parse(pdf_bytes, "vikram_2col.pdf", mode=ProcessingMode.LOCAL_FAST)

    assert out.profile.full_name == "Vikram Rao"
    assert out.profile.email == "vikram.rao@example.com"
    assert {"Python", "FastAPI", "Docker", "SQL"}.issubset(set(out.technical_skills.technologies))
    assert len(out.education) >= 1
    assert len(out.experience) >= 1
    assert "API Development" in out.experience[0].technologies
    assert len(out.projects) >= 1
    assert "Python" in out.projects[0].technologies


def test_phase9_scanned_pdf_ocr_recovery_and_broken_text_handling():
    scanned_pdf = _build_scanned_pdf_bytes()
    ocr_text = (
        "Meera Iyer\n"
        "meera.iyer@example.com | +91 9000000003\n\n"
        "SKILLS\n"
        "Java, Spring Boot, MySQL\n\n"
        "PROJECTS\n"
        "LibraryHub\n"
        "• Built REST API endpoints in Spring Boot and MySQL.\n"
    )
    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    with patch("src.extractors.image_extractor.is_tesseract_available", return_value=True), patch(
        "src.extractors.image_extractor.extract_text_with_confidence", return_value=(ocr_text, 92.5)
    ):
        out, _ = orch.parse(scanned_pdf, "scanned.pdf", mode=ProcessingMode.LOCAL_FAST)

    assert out.metadata.is_scanned_pdf is True
    assert out.metadata.ocr_applied is True
    assert out.metadata.scanned_pages == [0]
    assert out.profile.full_name == "Meera Iyer"
    assert {"Java", "Spring Boot", "MySQL"}.issubset(set(out.technical_skills.technologies))
    assert "API Development" in out.projects[0].technologies

    # Unreadable scanned PDF (OCR attempted & failed) keeps both is_scanned=True and unreadable=True
    with patch("src.extractors.image_extractor.is_tesseract_available", return_value=False):
        from src.extractors.pdf_extractor import extract_pdf_data
        raw_fail = extract_pdf_data(scanned_pdf, "unreadable_scan.pdf")
    assert raw_fail["is_scanned"] is True
    assert raw_fail["ocr_applied"] is False
    assert 1 in raw_fail["unresolved_ocr_pages"]
    assert raw_fail["pages"][0]["ocr_attempted"] is True
    assert raw_fail["pages"][0]["ocr_succeeded"] is False
    assert raw_fail["pages"][0]["unreadable"] is True

    # Missing sections resume (profile + skills only) parses without inventing sections
    minimal_pdf = _build_digital_pdf(["Deepak Joshi", "deepak@example.com", "SKILLS", "Python, Git"])
    min_out, _ = orch.parse(minimal_pdf, "minimal.pdf", mode=ProcessingMode.LOCAL_FAST)
    assert min_out.education == []
    assert min_out.experience == []
    assert min_out.projects == []

    # Broken / unreadable binary noise PDF raises or fails safely cleanly
    noise_pdf = _build_digital_pdf(["### 12345 ;;; :::", "@@@ --- +++"])
    noise_out, _ = orch.parse(noise_pdf, "noise.pdf", mode=ProcessingMode.LOCAL_FAST)
    assert noise_out.profile.full_name is None
    assert noise_out.technical_skills.technologies == []


# =========================================================================
# PHASE 10: Isolated MongoDB Persistence Verification (mongomock)
# =========================================================================

def test_phase10_mongodb_persistence_evidence_audit_dedup_and_gating():
    client = MongoDBClient(uri="mongodb://localhost:27017")
    client._client = mongomock.MongoClient()["niyukti_audit_isolated_db"]
    client.ensure_indexes(include_candidates=True)

    raw_text = (
        "Ananya Nair\n"
        "ananya.nair@example.com | +91 9000000004\n"
        "linkedin.com/in/ananya-nair | github.com/ananyanair\n\n"
        "EDUCATION\n"
        "IIT Bombay | B.Tech CSE | 2020 - 2024 | CGPA: 9.1/10\n\n"
        "SKILLS\n"
        "Python, FastAPI, PostgreSQL\n\n"
        "EXPERIENCE\n"
        " | Backend Intern | Jan 2024 - Apr 2024\n"
        "• Developed backend services at FinEdge Corp using FastAPI and created user authentication.\n\n"
        "PROJECTS\n"
        "VaultAPI\n"
        "• Created REST endpoints using FastAPI and PostgreSQL without using Redis.\n"
    )
    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    out, _ = orch.parse(raw_text, "ananya.txt", mode=ProcessingMode.LOCAL_FAST)

    # Simulate an AI repair pass storing audit trail cleanly
    can = LegacyResumeAdapter.to_canonical(out)
    req = RepairRequest(
        repair_id="mongo_audit_repair",
        targets=[RepairTarget(entity_type="experience", entity_index=0, fields=["company"], reason="missing")],
        source_context=raw_text,
        original_text=raw_text,
    )
    resp = RepairResponse(
        repair_id="mongo_audit_repair",
        patches=[
            EntityPatch(
                entity_type="experience",
                entity_index=0,
                fields=[
                    FieldPatch(
                        field="company",
                        value="FinEdge Corp",
                        confidence=0.95,
                        evidence="Developed backend services at FinEdge Corp using FastAPI",
                        is_supported_by_source=True,
                    )
                ],
            )
        ],
    )
    acc, errs = RepairValidator.validate(resp, req)
    can = apply_patches(can, resp, req, acc, errs)
    repaired_out = LegacyResumeAdapter.to_legacy(can)

    # 1. Valid upload stores resume & syncs candidate
    up1 = client.upload_resume(repaired_out, upsert_by_hash=True, sync_candidate=True)
    assert up1["success"] is True
    assert up1["candidate_id"] is not None
    assert client.count_resumes() == 1
    assert client.count_candidates() == 1

    # 2. Duplicate hash upserts cleanly without creating second doc
    up2 = client.upload_resume(repaired_out, upsert_by_hash=True, sync_candidate=True)
    assert up2["action"] == "updated"
    assert client.count_resumes() == 1

    # 3. Retrieved records retain evidence, states, and audit trail
    fetched_dict = client.get_resume(up1["document_id"])
    assert fetched_dict["education"][0]["source_evidence"]
    assert fetched_dict["technical_skills"]["skill_evidence"]
    assert fetched_dict["projects"][0]["technology_evidence"]["API Development"][0]["match_type"] == "semantic"
    assert "Redis" not in fetched_dict["projects"][0]["technologies"]
    assert len(fetched_dict["metadata"]["ai_audit_trail"]) == 1
    assert fetched_dict["metadata"]["validation_status"] in ("validated", "needs_review")

    fetched_legacy = client.get_legacy_resume(up1["document_id"])
    assert fetched_legacy.projects[0].technologies == repaired_out.projects[0].technologies

    # 4. Invalid upload rejected when reject_invalid=True, and isolated from candidates when reject_invalid=False
    bad = repaired_out.model_copy(deep=True)
    bad.profile.full_name = "BadName123"
    bad.metadata.file_hash = "bad_hash_999"
    with pytest.raises(ValueError, match="failed domain/semantic validation"):
        client.upload_resume(bad, sync_candidate=True, reject_invalid=True)
    assert client.count_resumes() == 1

    bad_stored = client.upload_resume(bad, sync_candidate=True, reject_invalid=False)
    assert bad_stored["candidate_id"] is None
    assert client.count_candidates() == 1  # Bad record did not pollute candidates collection
    saved_bad = client.get_resume(bad_stored["document_id"])
    assert saved_bad["metadata"]["status"] == "needs_review"
    assert saved_bad["profile"]["full_name"] == "BadName123"


# =========================================================================
# PHASE 11: Verifiable Annotated Benchmark Suite (Precision, Recall, F1, Evidence)
# =========================================================================

def _f1(p: float, r: float) -> float:
    return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def test_phase11_annotated_ground_truth_benchmark():
    """
    Runs 5 manually annotated resumes across TXT, Digital PDF, Two-Column PDF,
    and DOCX-with-tables, computing exact Precision, Recall, F1, FP rate,
    evidence grounding accuracy, and project-to-skill association accuracy.
    """
    samples = [
        {
            "name": "s1_digital_pdf",
            "bytes": _build_digital_pdf(
                [
                    "Rohan Kapoor",
                    "rohan.kapoor@example.com | +91 9000000005 | linkedin.com/in/rohan-kapoor | github.com/rohankapoor",
                    "SKILLS",
                    "Python, FastAPI, PostgreSQL, Docker",
                    "EDUCATION",
                    "IIT Roorkee | B.Tech CSE | 2020 - 2024 | CGPA: 8.8/10",
                    "EXPERIENCE",
                    "FinStack | Backend Intern | Jan 2024 - May 2024",
                    "• Built REST API endpoints in FastAPI and PostgreSQL.",
                    "PROJECTS",
                    "AuthGate",
                    "• Implemented login, signup and role-based access control without using Redis.",
                ]
            ),
            "filename": "s1.pdf",
            "gt": {
                "full_name": "Rohan Kapoor",
                "email": "rohan.kapoor@example.com",
                "phone": "+91 9000000005",
                "edu_count": 1,
                "exp_count": 1,
                "proj_count": 1,
                "skills": {"Python", "FastAPI", "PostgreSQL", "Docker"},
                "proj_skills": {"Authentication"},
                "forbidden": {"Redis", "AWS", "Kubernetes"},
            },
        },
        {
            "name": "s2_two_column_pdf",
            "bytes": _build_two_column_pdf(
                banner=["Neha Verma | neha.verma@example.com | +91 9000000006"],
                left_lines=[
                    "SKILLS",
                    "Java, Spring Boot, MySQL, Git",
                    "EDUCATION",
                    "DTU Delhi | B.Tech IT | 2021 - 2025 | 8.5/10",
                ],
                right_lines=[
                    "EXPERIENCE",
                    "ShopNow | SDE Intern | May 2024 - Jul 2024",
                    "• Built checkout services in Java and Spring Boot.",
                    "PROJECTS",
                    "AWS Cloud Explorer",
                    "• Created a desktop organizer in Python and SQLite.",
                ],
            ),
            "filename": "s2.pdf",
            "gt": {
                "full_name": "Neha Verma",
                "email": "neha.verma@example.com",
                "phone": "+91 9000000006",
                "edu_count": 1,
                "exp_count": 1,
                "proj_count": 1,
                "skills": {"Java", "Spring Boot", "MySQL", "Git"},
                "proj_skills": {"Python", "SQLite"},
                "forbidden": {"AWS", "Docker", "Kubernetes"},
            },
        },
        {
            "name": "s3_docx_tables",
            "bytes": _build_docx_with_tables(),
            "filename": "s3.docx",
            "gt": {
                "full_name": "Sneha Kulkarni",
                "email": "sneha.kulkarni@example.com",
                "phone": "+91 9000000001",
                "edu_count": 2,
                "exp_count": 1,
                "proj_count": 1,
                "skills": {"Python", "Java", "PostgreSQL", "Git"},
                "proj_skills": {"React", "Node.js"},
                "forbidden": {"Docker", "AWS", "Redis"},
            },
        },
        {
            "name": "s4_multi_project_text",
            "bytes": (
                "Arjun Mehta\narjun.mehta@example.com | +91 9000000007\n\n"
                "SKILLS\nTypeScript, React, SQL\n\n"
                "EDUCATION\nBITS Pilani | B.E. CSE | 2020 - 2024 | 8.4/10\n\n"
                "EXPERIENCE\nDataGrid | Intern | Jun 2023 - Dec 2023\n"
                "• Built batch jobs using Python and Apache Spark.\n\n"
                "PROJECTS\n"
                "Project Alpha\n• Built a backend using Java and Spring Boot.\n\n"
                "Project Beta\n• Created a data analysis tool using Python and Pandas.\n"
            ).encode("utf-8"),
            "filename": "s4.txt",
            "gt": {
                "full_name": "Arjun Mehta",
                "email": "arjun.mehta@example.com",
                "phone": "+91 9000000007",
                "edu_count": 1,
                "exp_count": 1,
                "proj_count": 2,
                "skills": {"TypeScript", "React", "SQL"},
                "proj_skills": {"Java", "Spring Boot", "Python", "Pandas"},
                "forbidden": {"AWS", "Kubernetes", "TensorFlow"},
            },
        },
        {
            "name": "s5_noisy_aspirational_text",
            "bytes": (
                "José García\njose.garcia@example.com | +34 600000001\n\n"
                "SKILLS\nPython, PostgreSQL\n\n"
                "PROJECTS\nCloud Study\n"
                "• Developed a scalable cloud-based application in Python.\n"
                "• Planning to learn Docker and Kubernetes.\n"
                "• Worked on machine learning concepts.\n"
            ).encode("utf-8"),
            "filename": "s5.txt",
            "gt": {
                "full_name": "José García",
                "email": "jose.garcia@example.com",
                "phone": "+34 600000001",
                "edu_count": 0,
                "exp_count": 0,
                "proj_count": 1,
                "skills": {"Python", "PostgreSQL"},
                "proj_skills": {"Python"},
                "forbidden": {"AWS", "Azure", "Docker", "Kubernetes", "TensorFlow", "PyTorch", "Scikit-Learn"},
            },
        },
    ]

    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)

    name_hits = 0
    contact_hits = 0
    contact_total = 0
    edu_tp = edu_ext = edu_gt = 0
    exp_tp = exp_ext = exp_gt = 0
    proj_tp = proj_ext = proj_gt = 0
    sk_tp = sk_fp = sk_fn = 0
    psk_tp = psk_fp = psk_fn = 0
    forbidden_fp = 0
    forbidden_total = 0
    evidence_grounded = 0
    evidence_total = 0

    for item in samples:
        out, _ = orch.parse(item["bytes"], item["filename"], mode=ProcessingMode.LOCAL_FAST)
        gt = item["gt"]

        if (out.profile.full_name or "").strip().lower() == gt["full_name"].lower():
            name_hits += 1

        contact_total += 2
        if (out.profile.email or "").strip().lower() == gt["email"].lower():
            contact_hits += 1
        if (out.profile.phone or "").strip() == gt["phone"]:
            contact_hits += 1

        edu_ext += len(out.education)
        edu_gt += gt["edu_count"]
        edu_tp += min(len(out.education), gt["edu_count"])

        exp_ext += len(out.experience)
        exp_gt += gt["exp_count"]
        exp_tp += min(len(out.experience), gt["exp_count"])

        proj_ext += len(out.projects)
        proj_gt += gt["proj_count"]
        proj_tp += min(len(out.projects), gt["proj_count"])

        ext_sk = set(out.technical_skills.technologies)
        gt_sk = gt["skills"]
        sk_tp += len(ext_sk & gt_sk)
        sk_fp += len(ext_sk - gt_sk)
        sk_fn += len(gt_sk - ext_sk)

        ext_psk = {t for p in out.projects for t in p.technologies}
        gt_psk = gt["proj_skills"]
        psk_tp += len(ext_psk & gt_psk)
        psk_fp += len(ext_psk - gt_psk)
        psk_fn += len(gt_psk - ext_psk)

        all_extracted = ext_sk | ext_psk
        forbidden_total += len(gt["forbidden"])
        forbidden_fp += len(all_extracted & gt["forbidden"])

        # Evidence grounding check against extracted project technologies
        for p in out.projects:
            for t in p.technologies:
                evidence_total += 1
                evs = (p.technology_evidence or {}).get(t) or []
                if evs and any(ev.get("text") for ev in evs):
                    evidence_grounded += 1

    name_acc = name_hits / len(samples)
    contact_acc = contact_hits / contact_total
    sk_prec = sk_tp / (sk_tp + sk_fp) if (sk_tp + sk_fp) else 0.0
    sk_rec = sk_tp / (sk_tp + sk_fn) if (sk_tp + sk_fn) else 0.0
    sk_f1 = _f1(sk_prec, sk_rec)
    psk_prec = psk_tp / (psk_tp + psk_fp) if (psk_tp + psk_fp) else 0.0
    psk_rec = psk_tp / (psk_tp + psk_fn) if (psk_tp + psk_fn) else 0.0
    fp_rate = forbidden_fp / forbidden_total if forbidden_total else 0.0
    ev_acc = evidence_grounded / evidence_total if evidence_total else 0.0

    print(
        f"\nBENCHMARK METRICS: name_acc={name_acc:.3f}, contact_acc={contact_acc:.3f}, "
        f"edu={edu_tp}/{edu_gt}, exp={exp_tp}/{exp_gt}, proj={proj_tp}/{proj_gt}, "
        f"skill_P={sk_prec:.3f}, skill_R={sk_rec:.3f}, skill_F1={sk_f1:.3f}, "
        f"proj_skill_P={psk_prec:.3f}, proj_skill_R={psk_rec:.3f}, "
        f"unsupported_FP_rate={fp_rate:.3f}, evidence_grounding={ev_acc:.3f}"
    )

    assert name_acc >= 0.80
    assert contact_acc >= 0.80
    assert sk_f1 >= 0.90
    assert fp_rate == 0.0
    assert ev_acc == 1.0
