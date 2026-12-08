"""
src/adapters/legacy_resume_adapter.py
Bidirectional adapter translating between legacy ResumeOutput and CanonicalResume.
Preserves existing data, separates local vs global skills, and standardizes grades.

Flow Role:
    - orchestrator.parse() & database.get_canonical_resume() -> LegacyResumeAdapter.to_canonical()
    - patch_applier.apply_patches() -> LegacyResumeAdapter.to_legacy() -> ResumeOutput
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Union

from src.domain_models import (
    CanonicalResume,
    Contact,
    DegreeLevel,
    Education,
    Experience,
    Grade,
    GradeKind,
    Profile,
    Project,
    Skill,
    SkillCategory,
    SkillEvidence,
)
from src.parsers.skills_constants import SKILL_TAXONOMY
from src.schemas import (
    CURRENT_SCHEMA_VERSION,
    AchievementDetail,
    CertificationDetail,
    EducationItem as LegacyEducationItem,
    Experience as LegacyExperience,
    Metadata as LegacyMetadata,
    Profile as LegacyProfile,
    Project as LegacyProject,
    ResumeOutput as LegacyResumeOutput,
    TechnicalSkills as LegacyTechnicalSkills,
)

# =========================================================================
# SECTION 1: Grade, Degree Level & Skill Categorization Helpers
# =========================================================================
_VALID_SKILL_CATEGORIES: Set[str] = {
    "languages",
    "frameworks_libraries",
    "databases",
    "cloud_devops",
    "ai_ml_data",
    "mobile",
    "testing_qa",
    "security",
    "developer_tools",
    "design_product",
    "other",
}
_VALID_SKILL_PROFICIENCIES: Set[str] = {"beginner", "intermediate", "advanced", "expert", "unknown"}
_VALID_MATCH_TYPES: Set[str] = {"explicit", "alias", "semantic", "unsupported"}
_CORE_DETAIL_KEYS: Set[str] = {"canonical_name", "category", "aliases", "confidence", "match_type", "evidence", "proficiency"}

PERCENTAGE_RE = re.compile(r"([0-9]{1,3}(?:\.[0-9]+)?)\s*%", re.IGNORECASE)
SLASH_GRADE_RE = re.compile(
    r"([0-9]+(?:\.[0-9]+)?)\s*/\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE
)
STANDALONE_GRADE_RE = re.compile(
    r"(?:CGPA|GPA|SGPA)[:\s]*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE
)


def _infer_degree_level(degree_str: Optional[str]) -> Optional[DegreeLevel]:
    """Infers standardized degree level from raw degree text."""
    if not degree_str:
        return None
    lower = degree_str.lower()
    if any(k in lower for k in ("ph.d", "phd", "doctorate", "doctoral")):
        return "phd"
    if any(k in lower for k in ("m.tech", "m.e", "master", "mca", "msc", "m.sc", "mba", "post graduate")):
        return "masters"
    if any(k in lower for k in ("b.tech", "b.e", "bachelor", "bca", "bsc", "b.sc", "bba", "undergraduate", "b.com", "b.a")):
        return "bachelors"
    if "associate" in lower:
        return "associate"
    if any(k in lower for k in ("diploma", "polytechnic")):
        return "diploma"
    if any(k in lower for k in ("12th", "class xii", "class 12", "10+2", "higher secondary", "senior secondary", "intermediate", "hsc")):
        return "higher_secondary"
    if any(k in lower for k in ("10th", "class x", "class 10", "secondary school", "ssc", "matriculation")):
        return "secondary"
    return "other"


def _parse_grade(grade_raw: Optional[str], context: str = "") -> Optional[Grade]:
    """
    Parses a grade or GPA string into a structured Grade domain model.
    Infers grade.scale only when explicitly present (e.g. '8.5/10' or '3.8/4.0' or '85%').
    Infers kind as cgpa, sgpa, gpa, percentage, marks, division, or other when detectable.
    """
    if not grade_raw or not str(grade_raw).strip():
        return None

    raw = str(grade_raw).strip()
    search_text = f"{raw} {context}".lower()

    # 1. Percentage check e.g. "85%", "85.5 %"
    pct_match = PERCENTAGE_RE.search(raw)
    if pct_match:
        try:
            val = float(pct_match.group(1))
            return Grade(raw=raw, value=val, scale=100.0, kind="percentage")
        except ValueError:
            return Grade(raw=raw, kind="percentage")

    # 2. Explicit scale with slash e.g. "8.5/10", "3.8/4.0"
    slash_match = SLASH_GRADE_RE.search(raw)
    if slash_match:
        try:
            val = float(slash_match.group(1))
            scale = float(slash_match.group(2))
            kind: GradeKind = "other"
            if "cgpa" in search_text:
                kind = "cgpa"
            elif "sgpa" in search_text:
                kind = "sgpa"
            elif "gpa" in search_text:
                kind = "gpa"
            elif "marks" in search_text:
                kind = "marks"
            elif scale == 10.0:
                kind = "cgpa"
            elif scale == 4.0:
                kind = "gpa"
            return Grade(raw=raw, value=val, scale=scale, kind=kind)
        except ValueError:
            pass

    # 3. Explicit keywords without slash e.g. "CGPA: 8.5", "GPA 3.8"
    standalone_match = STANDALONE_GRADE_RE.search(raw)
    if standalone_match:
        try:
            val = float(standalone_match.group(1))
            kind = "cgpa" if "cgpa" in search_text else ("sgpa" if "sgpa" in search_text else "gpa")
            return Grade(raw=raw, value=val, scale=None, kind=kind)
        except ValueError:
            pass

    # 4. Division / Class detection e.g. "First Class with Distinction", "1st Division"
    if any(k in search_text for k in ("first class", "second class", "division", "distinction")):
        return Grade(raw=raw, value=None, scale=None, kind="division")

    # 5. Fallback for unrecognized grade formats
    return Grade(raw=raw, value=None, scale=None, kind="other")


def _categorize_skill(tech_name: str) -> SkillCategory:
    """Classifies a skill into a SkillCategory based on the knowledge base taxonomy."""
    lower = tech_name.lower()
    for cat, skills_set in SKILL_TAXONOMY.items():
        if tech_name in skills_set or lower in {s.lower() for s in skills_set}:
            if cat in (
                "languages",
                "frameworks_libraries",
                "databases",
                "cloud_devops",
                "ai_ml_data",
                "mobile",
                "testing_qa",
                "security",
                "developer_tools",
                "design_product",
            ):
                return cat  # type: ignore[return-value]
    return "other"


def _url_to_str(url_obj: Any) -> Optional[str]:
    """Converts HttpUrl to string, avoiding unwanted root trailing slashes added by parser."""
    if not url_obj:
        return None
    s = str(url_obj)
    if s.endswith("/") and s.count("/") == 3:
        return s[:-1]
    return s


# =========================================================================
# SECTION 2: Adapter Interface (Legacy ResumeOutput <-> CanonicalResume)
# =========================================================================
class LegacyResumeAdapter:
    """
    Transforms legacy ResumeOutput models and MongoDB documents into CanonicalResume
    and vice versa, ensuring lossless round-trip conversions and schema versioning.
    """

    @classmethod
    def to_canonical(
        cls, legacy_resume: Union[LegacyResumeOutput, Dict[str, Any]]
    ) -> CanonicalResume:
        """Converts legacy ResumeOutput or MongoDB dictionary to CanonicalResume."""
        if isinstance(legacy_resume, dict):
            # Normalize legacy dict to LegacyResumeOutput first to guarantee valid field access
            legacy_model = LegacyResumeOutput.model_validate(legacy_resume)
            extra_metadata = {
                k: v
                for k, v in legacy_resume.items()
                if k not in LegacyResumeOutput.model_fields
            }
        elif isinstance(legacy_resume, LegacyResumeOutput):
            legacy_model = legacy_resume
            extra_metadata = {}
        else:
            raise TypeError(
                f"Expected LegacyResumeOutput or dict, got {type(legacy_resume).__name__}"
            )

        # Step 1: Parse scalar profile + contact URLs/emails into typed Contact model
        contact = Contact(
            email=legacy_model.profile.email,
            phone_raw=legacy_model.profile.phone,
            phone_e164=legacy_model.profile.phone,
            location=legacy_model.profile.location,
            linkedin_url=legacy_model.profile.linkedin_url,  # type: ignore[arg-type]
            github_url=legacy_model.profile.github_url,      # type: ignore[arg-type]
            portfolio_url=legacy_model.profile.portfolio_url,# type: ignore[arg-type]
        )
        profile = Profile(
            full_name=legacy_model.profile.full_name,
            contact=contact,
            summary=legacy_model.profile.summary,
        )

        # Step 2: Map education entries and enrich degree_level / structured Grade
        education_list: List[Education] = []
        for edu in legacy_model.education:
            grade_obj = _parse_grade(edu.grade_or_gpa, context=edu.degree or "")
            degree_level = _infer_degree_level(edu.degree)
            is_current = bool(
                edu.end_date
                and edu.end_date.strip().lower() in ("present", "current", "ongoing", "now")
            )
            is_expected = bool(
                edu.end_date and "expected" in edu.end_date.strip().lower()
            ) or bool(edu.degree and "expected" in edu.degree.strip().lower())

            education_list.append(
                Education(
                    institution=edu.institution,
                    degree=edu.degree,
                    course=edu.course,
                    degree_level=degree_level,
                    field_of_study=edu.field_of_study,
                    specialization=edu.specialization,
                    start_date=edu.start_date,
                    end_date=edu.end_date,
                    start_year=edu.start_year,
                    end_year=edu.end_year,
                    is_current=is_current,
                    is_expected=is_expected,
                    grade=grade_obj,
                    cgpa=edu.cgpa,
                    percentage=edu.percentage,
                    backlogs=edu.backlogs,
                    source_evidence=edu.source_evidence,
                )
            )

        # Step 3: Map global technical skills while preserving exact skill_details metadata & spans
        skills_list: List[Skill] = []
        skill_ev_map = legacy_model.technical_skills.skill_evidence or {}
        raw_skill_details = list(legacy_model.technical_skills.skill_details or [])
        details_by_name: Dict[str, Dict[str, Any]] = {}
        detail_extras_by_name: Dict[str, Dict[str, Any]] = {}
        ordered_techs: List[str] = list(legacy_model.technical_skills.technologies or [])

        for d in raw_skill_details:
            if not isinstance(d, dict):
                continue
            d_name = str(d.get("canonical_name") or "").strip()
            if not d_name:
                continue
            d_low = d_name.lower()
            if d_low not in details_by_name:
                details_by_name[d_low] = d
            extra_fields = {k: v for k, v in d.items() if k not in _CORE_DETAIL_KEYS}
            if "proficiency" in d:
                extra_fields["_explicit_proficiency"] = True
            if extra_fields:
                detail_extras_by_name[d_low] = extra_fields
            if not any(t.strip().lower() == d_low for t in ordered_techs):
                ordered_techs.append(d_name)

        seen_skills: Set[str] = set()
        for tech in ordered_techs:
            clean_tech = tech.strip()
            if not clean_tech:
                continue
            tech_low = clean_tech.lower()
            if tech_low in seen_skills:
                continue
            seen_skills.add(tech_low)

            detail = details_by_name.get(tech_low)
            if detail is not None:
                raw_cat = detail.get("category")
                cat: SkillCategory = (
                    raw_cat if isinstance(raw_cat, str) and raw_cat in _VALID_SKILL_CATEGORIES else _categorize_skill(clean_tech)
                )  # type: ignore[assignment]
                raw_prof = detail.get("proficiency")
                proficiency = (
                    raw_prof if isinstance(raw_prof, str) and raw_prof in _VALID_SKILL_PROFICIENCIES else "unknown"
                )
                try:
                    confidence = float(detail.get("confidence", 1.0))
                except (TypeError, ValueError):
                    confidence = 1.0
                aliases = [str(a) for a in (detail.get("aliases") or []) if a]
                default_mt = detail.get("match_type")
                default_match_type = default_mt if isinstance(default_mt, str) and default_mt in _VALID_MATCH_TYPES else "explicit"

                ev_objs: List[SkillEvidence] = []
                for ev in detail.get("evidence") or []:
                    if isinstance(ev, SkillEvidence):
                        ev_objs.append(ev)
                    elif isinstance(ev, dict) and ev.get("text"):
                        ev_mt = ev.get("match_type")
                        ev_objs.append(
                            SkillEvidence(
                                text=str(ev["text"]),
                                source_section=ev.get("source_section") or "skills",
                                match_type=ev_mt if isinstance(ev_mt, str) and ev_mt in _VALID_MATCH_TYPES else default_match_type,  # type: ignore[arg-type]
                                page=ev.get("page"),
                                start=ev.get("start"),
                                end=ev.get("end"),
                            )
                        )
                if not ev_objs:
                    ev_txt = skill_ev_map.get(clean_tech) or skill_ev_map.get(tech)
                    if ev_txt:
                        ev_objs = [SkillEvidence(text=ev_txt, source_section="skills", match_type=default_match_type)]  # type: ignore[arg-type]
                skills_list.append(
                    Skill(
                        canonical_name=clean_tech,
                        category=cat,
                        aliases=aliases,
                        confidence=confidence,
                        evidence=ev_objs,
                        proficiency=proficiency,  # type: ignore[arg-type]
                    )
                )
            else:
                cat = _categorize_skill(clean_tech)
                ev_txt = skill_ev_map.get(clean_tech) or skill_ev_map.get(tech)
                ev_objs = [SkillEvidence(text=ev_txt, source_section="skills")] if ev_txt else []
                skills_list.append(
                    Skill(
                        canonical_name=clean_tech,
                        category=cat,
                        aliases=[],
                        confidence=1.0,
                        evidence=ev_objs,
                        proficiency="unknown",
                    )
                )

        # 4. Experience Mapping (item-level technologies preserved)
        experience_list: List[Experience] = []
        for exp in legacy_model.experience:
            exp_type = exp.experience_type if exp.experience_type else "full_time"
            if exp_type not in (
                "virtual_internship",
                "internship",
                "volunteer",
                "freelance",
                "contract",
                "part_time",
                "full_time",
            ):
                exp_type = "full_time"

            experience_list.append(
                Experience(
                    company=exp.company,
                    organization=exp.organization,
                    role=exp.role,
                    experience_type=exp_type,  # type: ignore[arg-type]
                    start_date=exp.start_date,
                    end_date=exp.end_date,
                    description=exp.description,
                    responsibilities=list(exp.responsibilities or []),
                    technologies=list(exp.technologies or []),
                    achievements=list(exp.achievements or []),
                    technology_evidence=dict(exp.technology_evidence or {}),
                    low_confidence_technologies=list(exp.low_confidence_technologies or []),
                    confidence=1.0 if (exp.company and exp.role) else 0.4,
                    source_evidence=exp.source_evidence,
                )
            )

        # 5. Projects Mapping (item-level technologies, features & descriptions preserved)
        project_list: List[Project] = []
        for proj in legacy_model.projects:
            p_title = proj.title or proj.name
            p_conf = 1.0 if (p_title and p_title.lower() not in ("untitled project", "untitled")) else 0.3
            project_list.append(
                Project(
                    title=p_title,
                    subtitle=proj.subtitle,
                    role=proj.role,
                    description=proj.description,
                    problem_statement=proj.problem_statement,
                    technologies=list(proj.technologies or []),
                    features=list(proj.features or []),
                    implementation_details=list(proj.implementation_details or []),
                    contributions=list(proj.contributions or []),
                    achievements=list(proj.achievements or []),
                    technology_evidence=dict(proj.technology_evidence or {}),
                    low_confidence_technologies=list(proj.low_confidence_technologies or []),
                    link=proj.link or proj.url,  # type: ignore[arg-type]
                    confidence=p_conf,
                    source_evidence=proj.source_evidence,
                )
            )

        # Step 6: Copy metadata, attach schema_version='2.0', and track skill_details flag for lossless return
        meta_dict = legacy_model.metadata.model_dump()
        meta_dict["schema_version"] = CURRENT_SCHEMA_VERSION
        meta_dict["_has_skill_details"] = bool(raw_skill_details)
        if detail_extras_by_name:
            meta_dict["_skill_details_extra"] = detail_extras_by_name
        if extra_metadata:
            meta_dict.setdefault("extra", {}).update(extra_metadata)

        return CanonicalResume(
            profile=profile,
            education=education_list,
            skills=skills_list,
            projects=project_list,
            experience=experience_list,
            certifications=list(legacy_model.certifications or []),
            achievements=list(legacy_model.achievements or []),
            achievement_details=[a.model_dump() for a in (legacy_model.achievement_details or [])],
            certification_details=[c.model_dump() for c in (legacy_model.certification_details or [])],
            metadata=meta_dict,
        )

    @classmethod
    def to_legacy(cls, canonical_resume: CanonicalResume) -> LegacyResumeOutput:
        """Converts CanonicalResume back to legacy-compatible ResumeOutput without data loss."""
        # 1. Profile Mapping
        contact = canonical_resume.profile.contact
        legacy_profile = LegacyProfile(
            full_name=canonical_resume.profile.full_name,
            email=str(contact.email) if contact.email else None,
            phone=contact.phone_raw or contact.phone_e164,
            location=contact.location,
            linkedin_url=_url_to_str(contact.linkedin_url),
            github_url=_url_to_str(contact.github_url),
            portfolio_url=_url_to_str(contact.portfolio_url),
            summary=canonical_resume.profile.summary,
        )

        # 2. Education Mapping
        legacy_edu: List[LegacyEducationItem] = []
        for edu in canonical_resume.education:
            grade_str = edu.grade.raw if edu.grade else None
            legacy_edu.append(
                LegacyEducationItem(
                    institution=edu.institution,
                    degree=edu.degree,
                    course=edu.course,
                    field_of_study=edu.field_of_study,
                    specialization=edu.specialization,
                    start_date=edu.start_date,
                    end_date=edu.end_date,
                    start_year=edu.start_year,
                    end_year=edu.end_year,
                    grade_or_gpa=grade_str,
                    cgpa=edu.cgpa,
                    percentage=edu.percentage,
                    backlogs=edu.backlogs,
                    source_evidence=edu.source_evidence,
                )
            )

        # 3. Technical Skills Mapping (preserve technologies, skill_evidence, and skill_details)
        global_techs: List[str] = []
        skill_ev_map: Dict[str, str] = {}
        skill_details_list: List[Dict[str, Any]] = []
        seen_skill_names: Set[str] = set()

        has_details_flag = canonical_resume.metadata.get("_has_skill_details")
        detail_extras_map = canonical_resume.metadata.get("_skill_details_extra") or {}
        emit_skill_details = (
            has_details_flag is True
            or (has_details_flag is None and any(bool(s.evidence) for s in canonical_resume.skills))
        )

        for s in canonical_resume.skills:
            c_name = s.canonical_name.strip()
            if not c_name:
                continue
            c_low = c_name.lower()
            if c_low in seen_skill_names:
                continue
            seen_skill_names.add(c_low)

            global_techs.append(c_name)
            if s.evidence and s.evidence[0].text:
                skill_ev_map[c_name] = s.evidence[0].text

            if emit_skill_details:
                detail_entry: Dict[str, Any] = {
                    "canonical_name": c_name,
                    "category": s.category,
                    "confidence": s.confidence,
                    "match_type": s.evidence[0].match_type if s.evidence else "explicit",
                    "evidence": [e.model_dump() for e in s.evidence],
                }
                if s.aliases:
                    detail_entry["aliases"] = list(s.aliases)
                extra = detail_extras_map.get(c_low) or {}
                if (s.proficiency and s.proficiency != "unknown") or extra.get("_explicit_proficiency"):
                    detail_entry["proficiency"] = s.proficiency
                for ek, ev in extra.items():
                    if ek != "_explicit_proficiency" and ek not in detail_entry:
                        detail_entry[ek] = ev
                skill_details_list.append(detail_entry)

        legacy_skills = LegacyTechnicalSkills(
            technologies=global_techs,
            skill_evidence=skill_ev_map,
            skill_details=skill_details_list,
        )

        # 4. Experience Mapping
        legacy_exp: List[LegacyExperience] = []
        for exp in canonical_resume.experience:
            legacy_exp.append(
                LegacyExperience(
                    company=exp.company,
                    organization=exp.organization,
                    role=exp.role,
                    experience_type=exp.experience_type,
                    employment_type=exp.experience_type,
                    start_date=exp.start_date,
                    end_date=exp.end_date,
                    description=exp.description,
                    responsibilities=list(exp.responsibilities or []),
                    technologies=list(exp.technologies or []),
                    achievements=list(exp.achievements or []),
                    technology_evidence=dict(exp.technology_evidence or {}),
                    low_confidence_technologies=list(exp.low_confidence_technologies or []),
                    source_evidence=exp.source_evidence,
                )
            )

        # 5. Projects Mapping (preserve full rich descriptions, features, subtitle & URL)
        legacy_proj: List[LegacyProject] = []
        for proj in canonical_resume.projects:
            resolved_url = _url_to_str(proj.link)
            legacy_proj.append(
                LegacyProject(
                    title=proj.title,
                    name=proj.title,
                    subtitle=proj.subtitle,
                    role=proj.role,
                    description=proj.description,
                    problem_statement=proj.problem_statement,
                    technologies=list(proj.technologies or []),
                    features=list(proj.features or []),
                    implementation_details=list(proj.implementation_details or []),
                    contributions=list(proj.contributions or []),
                    achievements=list(proj.achievements or []),
                    technology_evidence=dict(proj.technology_evidence or {}),
                    low_confidence_technologies=list(proj.low_confidence_technologies or []),
                    link=resolved_url,
                    url=resolved_url,
                    source_evidence=proj.source_evidence,
                )
            )

        # 6. Metadata Mapping
        meta_dict = dict(canonical_resume.metadata)
        # Ensure standard legacy fields exist with sensible fallbacks
        created_at = meta_dict.get("created_at") or meta_dict.get("parsed_at", "")
        parsed_at = meta_dict.get("parsed_at") or created_at
        file_name = meta_dict.get("file_name", "unknown.pdf")
        file_hash = meta_dict.get("file_hash", "")
        file_size = meta_dict.get("file_size_bytes", 0)

        legacy_metadata = LegacyMetadata(
            schema_version=CURRENT_SCHEMA_VERSION,
            parser_version=meta_dict.get("parser_version", "2.0"),
            status=meta_dict.get("status", "completed"),
            created_at=str(created_at),
            parsed_at=str(parsed_at),
            file_name=str(file_name),
            file_hash=str(file_hash),
            file_size_bytes=int(file_size),
            ai_called_for_projects_or_experience=meta_dict.get(
                "ai_called_for_projects_or_experience", True
            ),
            ai_used=meta_dict.get("ai_used", False),
            confidence=meta_dict.get("confidence"),
            unresolved_blocks=meta_dict.get("unresolved_blocks"),
            ai_repairs=meta_dict.get("ai_repairs", []),
            ai_audit_trail=meta_dict.get("ai_audit_trail", []),
            manual_review_fields=meta_dict.get("manual_review_fields", []),
            is_scanned_pdf=meta_dict.get("is_scanned_pdf", False),
            scanned_pages=meta_dict.get("scanned_pages", []),
            ocr_applied=meta_dict.get("ocr_applied", False),
            validation_status=meta_dict.get("validation_status"),
            validation_summary=meta_dict.get("validation_summary"),
            provenance=meta_dict.get("provenance"),
            normalization_stats=meta_dict.get("normalization_stats"),
            normalization_report=meta_dict.get("normalization_report"),
            semantic_validation_report=meta_dict.get("semantic_validation_report"),
            confidence_breakdown=meta_dict.get("confidence_breakdown"),
        )

        return LegacyResumeOutput(
            profile=legacy_profile,
            education=legacy_edu,
            technical_skills=legacy_skills,
            projects=legacy_proj,
            experience=legacy_exp,
            certifications=list(canonical_resume.certifications or []),
            achievements=list(canonical_resume.achievements or []),
            achievement_details=[
                AchievementDetail.model_validate(a)
                for a in (canonical_resume.achievement_details or [])
            ],
            certification_details=[
                CertificationDetail.model_validate(c)
                for c in (canonical_resume.certification_details or [])
            ],
            metadata=legacy_metadata,
        )
