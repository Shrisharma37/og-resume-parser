"""
tests/test_audit_semantic_and_evidence.py
Audit Phases 3, 4, and 5:
  - Semantic & explicit skill extraction across Skills, Projects, Experience
  - Ambiguous phrasing, negative/aspirational masking, and misleading project titles
  - Evidence traceability, match_type, source_section, and real-snippet spoofing checks
  - Multi-project (3+) isolation, experience separation, and global TechnicalSkills isolation
"""

from src.ai.openai_repair_client import EntityPatch, FieldPatch, RepairResponse
from src.ai.repair_planner import RepairRequest, RepairTarget
from src.ai.repair_validator import RepairValidator
from src.orchestrator import ProcessingMode, ResumeParserOrchestrator
from src.parsers.experience_parser import parse_experience
from src.parsers.projects_parser import parse_projects
from src.parsers.skills_parser import extract_skills_with_evidence


# =========================================================================
# PHASE 3: Semantic Skill Extraction (Cases A - I)
# =========================================================================

def test_phase3_case_a_explicit_skills_and_api_dev_across_sections():
    sentence = "Developed REST APIs using Spring Boot, Java and PostgreSQL."

    # 1. Skills section
    sk_acc, _ = extract_skills_with_evidence(sentence, source_section="skills", enable_semantic=False)
    sk_names = {s.canonical_name for s in sk_acc}
    assert {"Spring Boot", "Java", "PostgreSQL"}.issubset(sk_names)

    # 2. Project description
    proj = parse_projects(f"Order API\n• {sentence}")[0]
    assert {"Spring Boot", "Java", "PostgreSQL", "REST API", "API Development"}.issubset(set(proj.technologies))

    # 3. Work experience description
    exp = parse_experience(f"Backend Developer | FinTech Co\nJan 2024 - Jun 2024\n• {sentence}")[0]
    assert {"Spring Boot", "Java", "PostgreSQL", "REST API", "API Development"}.issubset(set(exp.technologies))


def test_phase3_case_b_contextual_authentication_without_inventing_jwt_oauth():
    proj = parse_projects(
        "Auth Module\n"
        "• Implemented login, signup and role-based access control."
    )[0]
    assert "Authentication" in proj.technologies
    assert proj.technology_evidence["Authentication"][0]["match_type"] == "semantic"
    for invented in ("JWT", "OAuth", "OAuth 2.0", "Spring Security", "SAML"):
        assert invented not in proj.technologies


def test_phase3_case_c_negative_statement_rejects_redis():
    proj = parse_projects(
        "Core App\n"
        "• Developed the application without using Redis."
    )[0]
    assert "Redis" not in proj.technologies
    assert any(i["canonical_name"] == "Redis" for i in proj.low_confidence_technologies)


def test_phase3_case_d_aspirational_docker_kubernetes_rejected():
    proj = parse_projects(
        "Container Lab\n"
        "• Built local CLI tool in Python. Interested in learning Docker and Kubernetes."
    )[0]
    assert "Python" in proj.technologies
    assert "Docker" not in proj.technologies
    assert "Kubernetes" not in proj.technologies
    low_names = {i["canonical_name"] for i in proj.low_confidence_technologies}
    assert {"Docker", "Kubernetes"}.issubset(low_names)


def test_phase3_case_e_scalable_cloud_never_infers_aws_azure_docker_k8s():
    proj = parse_projects(
        "Cloud App\n"
        "• Developed a scalable cloud-based application."
    )[0]
    for tech in ("AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform"):
        assert tech not in proj.technologies


def test_phase3_case_f_ml_concepts_never_infers_frameworks():
    proj = parse_projects(
        "Research Study\n"
        "• Worked on machine learning concepts."
    )[0]
    for fw in ("TensorFlow", "PyTorch", "Scikit-Learn", "Keras", "XGBoost"):
        assert fw not in proj.technologies


def test_phase3_case_g_ambiguous_auth_features_sent_to_review_no_frameworks():
    """
    Ambiguous statement 'Worked with authentication-related features.' must NOT invent
    JWT/OAuth/Spring Security and should not treat ambiguous wording as high-confidence proven Authentication.
    """
    proj = parse_projects(
        "Portal Support\n"
        "• Worked with authentication-related features."
    )[0]
    for sec_fw in ("JWT", "OAuth", "OAuth 2.0", "Spring Security", "SAML"):
        assert sec_fw not in proj.technologies
    # Ambiguous phrasing ('authentication-related features') should be routed to review rather than accepted as verified
    assert "Authentication" not in proj.technologies


def test_phase3_case_h_misleading_project_title_aws_not_extracted_java_kept():
    proj = parse_projects(
        "AWS Cloud Management System\n"
        "• Created a simple student management application using Java."
    )[0]
    assert "Java" in proj.technologies
    assert "AWS" not in proj.technologies
    assert any(
        i["canonical_name"] == "AWS" and i["reason"] == "title_only_without_body_evidence"
        for i in proj.low_confidence_technologies
    )


def test_phase3_case_i_unrelated_technology_elsewhere_never_cross_contaminates():
    resume_text = (
        "Priya Nair\npriya@example.com\n\n"
        "SKILLS\nPython, PostgreSQL, Docker\n\n"
        "EXPERIENCE\nBackend Engineer | BetaCorp\n2023 - 2024\n"
        "• Built ETL pipelines using Apache Spark and Kafka.\n\n"
        "PROJECTS\nTaskTracker\n"
        "• Built personal notes manager in Python and SQLite.\n"
    )
    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    out, _ = orch.parse(resume_text, "priya.txt", mode=ProcessingMode.LOCAL_FAST)

    proj_techs = set(out.projects[0].technologies)
    assert "Python" in proj_techs and "SQLite" in proj_techs
    for foreign in ("Docker", "PostgreSQL", "Apache Spark", "Kafka"):
        assert foreign not in proj_techs


# =========================================================================
# PHASE 4: Evidence Traceability & Anti-Hallucination Grounding
# =========================================================================

def test_phase4_evidence_classifications_spans_and_section_fidelity():
    text = (
        "Languages: Python\n"
        "Built ReactJS dashboards and created REST endpoints with FastAPI.\n"
        "Planning to learn Kubernetes."
    )
    accepted, low_conf = extract_skills_with_evidence(
        text, source_section="projects", raw_full_text=text, enable_semantic=True
    )
    by_name = {s.canonical_name: s for s in accepted}

    assert by_name["Python"].evidence[0].match_type == "explicit"
    assert by_name["React"].evidence[0].match_type == "alias"
    assert by_name["API Development"].evidence[0].match_type == "semantic"

    for sk in accepted:
        ev = sk.evidence[0]
        assert ev.source_section == "projects"
        assert ev.text in text
        assert 0.45 <= sk.confidence <= 1.0

    low_by_name = {s.canonical_name: s for s in low_conf}
    assert "Kubernetes" in low_by_name
    assert low_by_name["Kubernetes"].evidence[0].match_type == "unsupported"


def test_phase4_unrelated_real_evidence_cannot_validate_other_company_from_corpus():
    """
    If 'Google' appears in Certification/Summary text and the AI proposes company='Google'
    while quoting an unrelated real Experience line ('Acme Labs | Backend Intern'),
    RepairValidator MUST reject it instead of treating unrelated corpus occurrence as evidence.
    """
    orig = (
        "Google Cloud Certified Engineer.\n"
        "Experience:\n"
        "Acme Labs | Backend Intern | Built REST APIs in Python."
    )
    req = RepairRequest(
        repair_id="spoof_cross_corpus",
        targets=[RepairTarget(entity_type="experience", entity_index=0, fields=["company"], reason="missing")],
        source_context=orig,
        original_text=orig,
    )
    resp = RepairResponse(
        repair_id="spoof_cross_corpus",
        patches=[
            EntityPatch(
                entity_type="experience",
                entity_index=0,
                fields=[
                    FieldPatch(
                        field="company",
                        value="Google",
                        confidence=0.98,
                        evidence="Acme Labs | Backend Intern | Built REST APIs in Python.",
                        is_supported_by_source=True,
                    )
                ],
            )
        ],
    )
    accepted, errors = RepairValidator.validate(resp, req)
    assert len(accepted) == 0, f"Unrelated evidence validated 'Google' from elsewhere in corpus: {accepted}"
    assert len(errors) == 1


def test_phase4_high_confidence_never_overrides_missing_evidence():
    req = RepairRequest(
        repair_id="missing_ev",
        targets=[RepairTarget(entity_type="experience", entity_index=0, fields=["company"], reason="missing")],
        source_context="Built services in Python.",
        original_text="Built services in Python.",
    )
    resp = RepairResponse(
        repair_id="missing_ev",
        patches=[
            EntityPatch(
                entity_type="experience",
                entity_index=0,
                fields=[
                    FieldPatch(
                        field="company",
                        value="Amazon",
                        confidence=0.99,
                        evidence="",
                        is_supported_by_source=True,
                    )
                ],
            )
        ],
    )
    accepted, errors = RepairValidator.validate(resp, req)
    assert len(accepted) == 0
    assert len(errors) == 1


# =========================================================================
# PHASE 5: Multi-Project (3+) & Experience Isolation
# =========================================================================

def test_phase5_three_projects_plus_experience_and_global_skills_isolation():
    resume_text = (
        "Karan Malhotra\n"
        "karan.malhotra@example.com | +91 9000000011\n\n"
        "SKILLS\n"
        "Git, SQL\n\n"
        "EXPERIENCE\n"
        "CloudScale | Software Intern | Jan 2024 - Jun 2024\n"
        "• Engineered microservices using Go and Docker.\n"
        "• Integrated Go workers with Redis streams.\n\n"
        "PROJECTS\n"
        "Project A\n"
        "• Built a backend using Java and Spring Boot.\n\n"
        "Project B\n"
        "• Created a data analysis application using Python and Pandas.\n"
        "• Cleaned CSV tables in Python.\n\n"
        "Project C\n"
        "• Developed a frontend using React and JavaScript.\n"
    )
    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)
    out, _ = orch.parse(resume_text, "karan.txt", mode=ProcessingMode.LOCAL_FAST)

    # Global skills exclude project-only and experience-only tools
    assert set(out.technical_skills.technologies) == {"Git", "SQL"}

    # Experience isolation
    assert len(out.experience) == 1
    assert {"Go", "Docker", "Redis"}.issubset(set(out.experience[0].technologies))
    assert "Spring Boot" not in out.experience[0].technologies
    assert "Pandas" not in out.experience[0].technologies
    assert "React" not in out.experience[0].technologies

    # 3 isolated projects
    assert len(out.projects) == 3
    pa, pb, pc = out.projects
    assert {"Java", "Spring Boot"}.issubset(set(pa.technologies))
    assert "Python" not in pa.technologies and "React" not in pa.technologies

    assert {"Python", "Pandas"}.issubset(set(pb.technologies))
    assert pb.technologies.count("Python") == 1
    assert len(pb.technology_evidence["Python"]) == 2
    assert "Java" not in pb.technologies and "React" not in pb.technologies

    assert {"React", "JavaScript"}.issubset(set(pc.technologies))
    assert "Java" not in pc.technologies and "Pandas" not in pc.technologies
    assert "C" not in pc.technologies


# =========================================================================
# Additional Regression Edge Cases for Fixes 1, 2, 3 & Experience Parity
# =========================================================================

def test_fix1_regression_cross_project_tech_and_fabricated_snippet_vs_valid_evidence():
    orig = (
        "Project 1: CacheEngine\nBuilt distributed caching with Redis and Go.\n"
        "Project 2: NoteApp\nBuilt REST service using Python.\n"
        "Experience:\nAcme Labs | Backend Intern | Built ETL pipelines in Python."
    )
    req = RepairRequest(
        repair_id="fix1_reg",
        targets=[
            RepairTarget(entity_type="project", entity_index=1, fields=["technologies", "description"], reason="low_confidence"),
            RepairTarget(entity_type="experience", entity_index=0, fields=["company"], reason="missing"),
        ],
        source_context=orig,
        original_text=orig,
    )
    # 1. Tech from unrelated Project 1 ('Redis') + fabricated metric with real snippet must REJECT;
    #    Valid company ('Acme Labs') supported by its actual snippet MUST ACCEPT.
    resp = RepairResponse(
        repair_id="fix1_reg",
        patches=[
            EntityPatch(
                entity_type="project",
                entity_index=1,
                fields=[
                    FieldPatch(
                        field="technologies",
                        value="Redis",
                        confidence=0.95,
                        evidence="Built REST service using Python.",
                        is_supported_by_source=True,
                    ),
                    FieldPatch(
                        field="description",
                        value="Scaled throughput by 50x across clusters.",
                        confidence=0.95,
                        evidence="Built REST service using Python.",
                        is_supported_by_source=True,
                    ),
                ],
            ),
            EntityPatch(
                entity_type="experience",
                entity_index=0,
                fields=[
                    FieldPatch(
                        field="company",
                        value="Acme Labs",
                        confidence=0.94,
                        evidence="Acme Labs | Backend Intern | Built ETL pipelines in Python.",
                        is_supported_by_source=True,
                    )
                ],
            ),
        ],
    )
    accepted, errors = RepairValidator.validate(resp, req)
    assert len(errors) == 2
    assert len(accepted) == 1
    assert accepted[0].entity_type == "experience"
    assert accepted[0].fields[0].value == "Acme Labs"


def test_fix2_regression_label_c_exclusion_delimited_headers_and_non_title_evidence():
    # Labels Project C, Section C, Grade C must never trigger C language
    accepted, _ = extract_skills_with_evidence(
        "Project C overview\nSection C notes\nGrade C achieved\nBuilt in Java.",
        source_section="projects",
        enable_semantic=False,
    )
    names = {s.canonical_name for s in accepted}
    assert "Java" in names
    assert "C" not in names

    # Title with Python + Tech Stack line -> evidence anchors to Tech Stack line, NOT title alone
    projs = parse_projects(
        "Python Utility — Automation Tool\n"
        "Jan 2024 - Mar 2024\n"
        "Tech Stack: Python\n"
        "• Automated CSV cleanups.\n\n"
        "React Portal | Frontend, TypeScript\n"
        "• Built interactive views in React and TypeScript.\n"
    )
    assert len(projs) == 2
    assert "Python" in projs[0].technologies
    assert projs[0].technology_evidence["Python"][0]["text"] != "Python Utility — Automation Tool"
    assert {"React", "TypeScript"}.issubset(set(projs[1].technologies))


def test_fix3_regression_ambiguous_related_phrases_vs_valid_auth_wordings():
    for phrase in (
        "Authentication-related features.",
        "Worked with security-related functionality.",
        "Familiar with database-related concepts.",
    ):
        acc, low = extract_skills_with_evidence(phrase, source_section="projects", enable_semantic=True)
        assert "Authentication" not in {s.canonical_name for s in acc}, f"Unexpected accept on '{phrase}': {acc}"
        if "authentication" in phrase.lower():
            assert any(s.canonical_name == "Authentication" for s in low)

    for valid_phrase in (
        "Implemented user authentication.",
        "Developed login and signup functionality.",
        "Implemented role-based access control.",
    ):
        acc, _ = extract_skills_with_evidence(valid_phrase, source_section="projects", enable_semantic=True)
        acc_names = {s.canonical_name for s in acc}
        assert "Authentication" in acc_names, f"Missing Authentication on '{valid_phrase}'"
        for fw in ("JWT", "OAuth", "OAuth 2.0", "Spring Security"):
            assert fw not in acc_names


def test_experience_negative_protection_and_semantic_isolation_validation():
    from src.schemas import Experience as LegacyExperience, Metadata, Profile as LegacyProfile, ResumeOutput, TechnicalSkills
    from src.validation.resume_validator import validate_resume

    exps = parse_experience(
        "Backend Intern | SafeCorp\n"
        "Jan 2024 - May 2024\n"
        "• Built APIs in Python without using Redis.\n"
    )
    assert len(exps) == 1
    assert "Python" in exps[0].technologies
    assert "Redis" not in exps[0].technologies
    assert any(i["canonical_name"] == "Redis" for i in exps[0].low_confidence_technologies)

    # Resume validator warns if experience.technologies contains unsupported tech absent from description
    fake_resume = ResumeOutput(
        profile=LegacyProfile(full_name="Ananya Sharma", email="ananya@example.com"),
        technical_skills=TechnicalSkills(technologies=["Python"]),
        experience=[
            LegacyExperience(
                company="SafeCorp",
                role="Backend Intern",
                description="Built APIs in Python.",
                technologies=["Python", "Terraform"],
            )
        ],
        metadata=Metadata(
            created_at="2026-12-03T00:00:00Z",
            parsed_at="2026-12-03T00:00:00Z",
            file_name="exp.pdf",
            file_hash="exp_hash",
            file_size_bytes=120,
        ),
    )
    rep = validate_resume(fake_resume)
    assert any(
        i.layer == "semantic" and "experience[0].technologies" in i.field_path and "Terraform" in i.message
        for i in rep.issues
    )
