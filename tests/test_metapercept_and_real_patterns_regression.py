"""
Regression tests for general parser fixes covering:
- Project segmentation without merging and without classifying section headers as projects
- Project-level technical skills extraction (Ollama, Vosk, Kokoro-ONNX, SimPy, React Native, etc.)
- Achievements & Leadership section detection (ACHIEVEMENTS & LEADERSHIP) and summary guard
- Experience segmentation, date-in-company cleanup, and bullet-year non-splitting
"""

from __future__ import annotations

from src.orchestrator import ProcessingMode, ResumeParserOrchestrator
from src.schemas import to_target_resume_json


def test_project_segmentation_and_project_level_technologies():
    raw_resume = (
        "Candidate Name\n"
        "candidate@example.com | +91-9999999999\n\n"
        "PROFESSIONAL SUMMARY\n"
        "Final-year Computer Science student who won 1st place in a college event and builds AI systems.\n\n"
        "TECHNICAL SKILLS\n"
        "Python, TypeScript, FastAPI, Docker, Next.js, React Native, Ollama, Vosk, Kokoro-ONNX, "
        "SimPy, Forecasting, Webhook Security, HMAC Signatures, LLM Integration\n\n"
        "PROJECTS\n"
        "B.O.N.E. — Offline Personal AI Assistant\n"
        "• Built an offline voice assistant using Python, Ollama, Vosk, Kokoro-ONNX, PowerShell, and Large Language Models.\n"
        "• Implemented local LLM integration for privacy-first desktop automation.\n"
        "GitHub: https://github.com/example/bone\n"
        "AGRIM — Predictive Supply Chain Platform\n"
        "• Engineered demand forecasting and simulation pipelines using Python, FastAPI, scikit-learn, SimPy, Docker, Next.js, and pytest.\n"
        "GitHub: https://github.com/example/agrim\n"
        "Automated Ticketing System\n"
        "• Built mobile and backend workflows using Python, TypeScript, and React Native.\n"
        "• Secured webhook endpoints with HMAC signatures.\n\n"
        "ACHIEVEMENTS & LEADERSHIP\n"
        "• Winner, MeshMerize Robotics Competition\n"
        "• Finalist, Tech Hackathon 2025\n"
        "• 2nd Runner-up, DevCraft\n"
        "• Top Contributor, GSSoC\n"
        "• Lead, GDGoC Campus Chapter\n"
        "• Volunteer Coordinator, NSS\n"
    )

    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    output, _ = orch.parse(raw_resume, "regression_projects.txt", mode=ProcessingMode.LOCAL_FAST)
    target = to_target_resume_json(output)

    # 3 distinct projects (not merged, and ACHIEVEMENTS & LEADERSHIP not classified as project)
    proj_names = [p["name"] for p in target["projects"]]
    assert len(target["projects"]) == 3, f"Expected 3 projects, got {proj_names}"
    assert any("B.O.N.E" in (n or "") for n in proj_names)
    assert any("AGRIM" in (n or "") for n in proj_names)
    assert any("Automated Ticketing System" in (n or "") for n in proj_names)
    assert not any("ACHIEVEMENTS" in (n or "").upper() for n in proj_names)

    # Project-specific technologies (global skills NOT blindly copied into every project)
    bone = next(p for p in target["projects"] if "B.O.N.E" in (p["name"] or ""))
    agrim = next(p for p in target["projects"] if "AGRIM" in (p["name"] or ""))
    ticket = next(p for p in target["projects"] if "Ticketing" in (p["name"] or ""))

    for tech in ("Python", "Ollama", "Vosk", "Kokoro-ONNX", "PowerShell", "Large Language Models"):
        assert tech in bone["technologies"], f"Missing {tech} in B.O.N.E.: {bone['technologies']}"
    assert "React Native" not in bone["technologies"]

    for tech in ("Python", "FastAPI", "Scikit-Learn", "SimPy", "Docker", "Next.js", "Pytest"):
        assert tech in agrim["technologies"], f"Missing {tech} in AGRIM: {agrim['technologies']}"
    assert "Ollama" not in agrim["technologies"]

    for tech in ("Python", "TypeScript", "React Native"):
        assert tech in ticket["technologies"], f"Missing {tech} in Ticketing: {ticket['technologies']}"

    # URLs associated with right project
    assert bone["url"] == "https://github.com/example/bone"
    assert agrim["url"] == "https://github.com/example/agrim"

    # Global skills include all new technical terms
    global_skills = set(target["technical_skills"]["skills"])
    for expected in (
        "Ollama", "Webhook Security", "Forecasting", "SimPy",
        "React Native", "HMAC Signatures", "LLM Integration", "Kokoro-ONNX", "Vosk",
    ):
        assert expected in global_skills, f"Missing {expected} in global skills"

    # Achievements extracted cleanly, summary NOT promoted as achievement
    ach_titles = [a["title"] for a in target["achievements"]]
    assert len(ach_titles) == 6
    assert any("MeshMerize" in t for t in ach_titles)
    assert any("DevCraft" in t for t in ach_titles)
    assert any("GSSoC" in t for t in ach_titles)
    assert not any("Final-year Computer Science student" in t for t in ach_titles)


def test_experience_segmentation_dates_and_non_truncation():
    raw_resume = (
        "Candidate Name\n"
        "candidate@example.com\n\n"
        "EXPERIENCE\n"
        "Adobe Student Insider | Campus Ambassador (October 2026 - Present)\n"
        "• Organized creative cloud workshops and student hackathons.\n"
        "33 Degree Tilted Media | Software Intern (June 2026 - September 2026)\n"
        "• Built internal analytics dashboards for 2025-2026 campaign metrics.\n"
        "Amaze Global Exports | Backend Intern (March 2026 - April 2026)\n"
        "• Developed Python APIs for shipment tracking.\n"
        "IWM (Internship with Mayar), IMC Indore | Software Intern (December 2025 - February 2026)\n"
        "• Automated municipal reporting pipelines.\n\n"
        "ACHIEVEMENTS & LEADERSHIP\n"
        "• Winner, National Innovation Challenge 2025\n"
    )

    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    output, _ = orch.parse(raw_resume, "regression_experience.txt", mode=ProcessingMode.LOCAL_FAST)
    target = to_target_resume_json(output)

    # 4 experiences, not split by 2025-2026 inside bullet, and not absorbing achievements
    assert len(target["experience"]) == 4, f"Got experiences: {target['experience']}"
    companies = [e["company"] or "" for e in target["experience"]]
    roles = [e["role"] or "" for e in target["experience"]]
    assert any("Adobe Student Insider" in r or "Adobe Student Insider" in c for r, c in zip(roles, companies))
    assert any("33 Degree Tilted Media" in c for c in companies)
    assert any("Amaze Global Exports" in c for c in companies)
    assert any("IWM" in c for c in companies)

    # No dates left inside company names
    for e in target["experience"]:
        comp = e["company"] or ""
        assert "2026" not in comp and "2025" not in comp, f"Date leaked into company: {comp}"
        assert len(e["responsibilities"]) >= 1, f"Missing responsibilities for {comp}"

    # Achievement did not get absorbed into IWM responsibilities
    iwm = next(e for e in target["experience"] if "IWM" in (e["company"] or ""))
    assert not any("National Innovation Challenge" in r for r in iwm["responsibilities"])
    assert any("National Innovation Challenge" in a["title"] for a in target["achievements"])


def test_shared_year_month_ranges_adobe_role_and_seven_achievements():
    raw_resume = (
        "Candidate Name\n"
        "candidate@example.com\n\n"
        "EXPERIENCE\n"
        "Adobe Student Insider | Adobe, India (October 2026 - Present)\n"
        "• Built campus creative AI demos.\n"
        "33 Degree Tilted Media | Software Intern (June–September 2026)\n"
        "• Built analytics dashboards.\n"
        "Amaze Global Exports | Backend Intern (March–April 2026)\n"
        "• Built shipment tracking APIs.\n\n"
        "ACHIEVEMENTS & LEADERSHIP\n"
        "• MeshMerize, IIT Bombay Techfest 2025 — Finalist and team lead.\n"
        "• Tech Hackathon 2025 (IMC) — Top 24 of 500+ teams.\n"
        "• DevCraft (IIT Indore and MapmyIndia) — Top 14 nationwide.\n"
        "• GSSoC Student Ambassador — Rank 19 in India.\n"
        "• GSSoC open-source contributor — Top 1,000 of 24,000.\n"
        "• Operations Team Lead, GDGoC IET-DAVV.\n"
        "• Content and Technical Team Head, NSS IET-DAVV.\n"
    )

    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    output, _ = orch.parse(raw_resume, "regression_targeted.txt", mode=ProcessingMode.LOCAL_FAST)
    target = to_target_resume_json(output)

    # Experience dates & Adobe role
    exp_by_comp = {(e["company"] or ""): e for e in target["experience"]}
    assert any("Adobe" in c for c in exp_by_comp)
    adobe = next(e for c, e in exp_by_comp.items() if "Adobe" in c)
    assert adobe["role"] == "Adobe Student Insider"
    assert adobe["start_date"] == "2026-10"
    assert adobe["end_date"] is None

    tilted = next(e for c, e in exp_by_comp.items() if "33 Degree Tilted Media" in c)
    assert tilted["start_date"] == "2026-06"
    assert tilted["end_date"] == "2026-09"

    amaze = next(e for c, e in exp_by_comp.items() if "Amaze Global Exports" in c)
    assert amaze["start_date"] == "2026-03"
    assert amaze["end_date"] == "2026-04"

    # 7 distinct achievements with structured attributes
    achs = target["achievements"]
    assert len(achs) == 7, f"Expected 7 achievements, got {len(achs)}: {achs}"
    mesh = next(a for a in achs if "MeshMerize" in a["title"])
    assert mesh["organization"] == "IIT Bombay Techfest"
    assert mesh["year"] == 2025
    assert "finalist" in (mesh["position"] or "").lower()

    imc = next(a for a in achs if "Tech Hackathon" in a["title"])
    assert imc["organization"] == "IMC"
    assert "Top 24 of 500+" in (imc["score"] or "")
    assert imc["year"] == 2025

    gssoc_amb = next(a for a in achs if "Student Ambassador" in a["title"])
    assert "Rank 19" in (gssoc_amb["score"] or "")

    gdgoc = next(a for a in achs if "GDGoC" in a["title"])
    assert gdgoc["organization"] == "GDGoC IET-DAVV"
    assert gdgoc["category"] == "leadership"

    nss = next(a for a in achs if "NSS" in a["title"])
    assert nss["organization"] == "NSS IET-DAVV"
    assert nss["category"] == "leadership"

