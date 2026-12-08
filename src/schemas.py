"""
src/schemas.py
External API, Streamlit UI, and MongoDB Persistence Contracts (Pydantic v2).

Flow Role:
    Produced by orchestrator deterministic/repaired pipelines, validated by
    src/validation/resume_validator.py, normalized into API responses by
    src/normalization/data_normalizer.py, and stored directly in MongoDB via
    src/database.py. Adapted to/from internal CanonicalResume models by LegacyResumeAdapter.
"""

from datetime import datetime
import re
from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator


# -------------------------------------------------------------------------
# 1. Core Candidate & Education Contracts
# -------------------------------------------------------------------------
class Profile(BaseModel):
    full_name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    linkedin_url: Optional[str] = None
    github_url: Optional[str] = None
    portfolio_url: Optional[str] = None
    summary: Optional[str] = None

class EducationItem(BaseModel):
    institution: Optional[str] = None
    degree: Optional[str] = None
    course: Optional[str] = None
    field_of_study: Optional[str] = None
    specialization: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    start_year: Optional[int] = None
    end_year: Optional[int] = None
    grade_or_gpa: Optional[str] = None
    cgpa: Optional[float] = None
    percentage: Optional[float] = None
    backlogs: Optional[int] = None
    source_evidence: Optional[str] = None

# -------------------------------------------------------------------------
# 2. Skills, Experience, Project, Achievement & Certification Contracts
# -------------------------------------------------------------------------
class TechnicalSkills(BaseModel):
    technologies: List[str] = Field(default_factory=list)
    skill_evidence: Dict[str, str] = Field(default_factory=dict)
    skill_details: List[Dict[str, Any]] = Field(default_factory=list)

class Project(BaseModel):
    title: Optional[str] = None
    name: Optional[str] = None
    subtitle: Optional[str] = None
    role: Optional[str] = None
    description: Optional[str] = None
    problem_statement: Optional[str] = None
    technologies: List[str] = Field(default_factory=list)
    features: List[str] = Field(default_factory=list)
    implementation_details: List[str] = Field(default_factory=list)
    contributions: List[str] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)
    technology_evidence: Dict[str, List[Dict[str, Any]]] = Field(default_factory=dict)
    low_confidence_technologies: List[Dict[str, Any]] = Field(default_factory=list)
    link: Optional[str] = None
    url: Optional[str] = None
    source_evidence: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def normalize_input(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "title" not in data and "name" in data:
                data["title"] = data.get("name")
            elif "title" in data and not data["title"] and data.get("name"):
                data["title"] = data["name"]
            if not data.get("link") and data.get("url"):
                data["link"] = data.get("url")
            elif not data.get("url") and data.get("link"):
                data["url"] = data.get("link")
            if isinstance(data.get("description"), list):
                data["description"] = "\n".join(data["description"])
            return data
        elif hasattr(data, "model_dump") or hasattr(data, "__dict__"):
            dump = data.model_dump() if hasattr(data, "model_dump") else getattr(data, "__dict__", {})
            title = dump.get("title") or dump.get("name")
            desc = dump.get("description")
            if not desc and dump.get("highlights"):
                desc = "\n".join(dump["highlights"])
            elif isinstance(desc, list):
                desc = "\n".join(desc)
            resolved_url = dump.get("url") or dump.get("link")
            return {
                "title": title,
                "name": dump.get("name") or title,
                "subtitle": dump.get("subtitle"),
                "role": dump.get("role"),
                "description": desc,
                "problem_statement": dump.get("problem_statement"),
                "technologies": dump.get("technologies") or [],
                "features": dump.get("features") or [],
                "implementation_details": dump.get("implementation_details") or [],
                "contributions": dump.get("contributions") or [],
                "achievements": dump.get("achievements") or [],
                "technology_evidence": dump.get("technology_evidence") or {},
                "low_confidence_technologies": dump.get("low_confidence_technologies") or [],
                "link": resolved_url,
                "url": resolved_url,
                "source_evidence": dump.get("source_evidence"),
            }
        return data

class Experience(BaseModel):
    company: Optional[str] = None
    organization: Optional[str] = None
    role: Optional[str] = None
    experience_type: Optional[str] = "full_time"  # internship, volunteer, other, etc.
    employment_type: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    description: Optional[str] = None
    responsibilities: List[str] = Field(default_factory=list)
    technologies: List[str] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)
    technology_evidence: Dict[str, List[Dict[str, Any]]] = Field(default_factory=dict)
    low_confidence_technologies: List[Dict[str, Any]] = Field(default_factory=list)
    source_evidence: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def normalize_input(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "role" not in data and "title" in data:
                data["role"] = data.get("title")
            if not data.get("company") and data.get("organization"):
                data["company"] = data.get("organization")
            if not data.get("employment_type") and data.get("experience_type"):
                data["employment_type"] = data.get("experience_type")
            if isinstance(data.get("description"), list):
                data["description"] = "\n".join(data["description"])
            return data
        elif hasattr(data, "model_dump") or hasattr(data, "__dict__"):
            dump = data.model_dump() if hasattr(data, "model_dump") else getattr(data, "__dict__", {})
            desc = dump.get("description")
            if not desc and dump.get("highlights"):
                desc = "\n".join(dump["highlights"])
            elif isinstance(desc, list):
                desc = "\n".join(desc)
            exp_type = dump.get("experience_type", "full_time")
            return {
                "company": dump.get("company") or dump.get("organization"),
                "organization": dump.get("organization") or dump.get("company"),
                "role": dump.get("role") or dump.get("title"),
                "experience_type": exp_type,
                "employment_type": dump.get("employment_type") or exp_type,
                "start_date": dump.get("start_date"),
                "end_date": dump.get("end_date"),
                "description": desc,
                "responsibilities": dump.get("responsibilities") or dump.get("highlights") or [],
                "technologies": dump.get("technologies") or [],
                "achievements": dump.get("achievements") or [],
                "technology_evidence": dump.get("technology_evidence") or {},
                "low_confidence_technologies": dump.get("low_confidence_technologies") or [],
                "source_evidence": dump.get("source_evidence"),
            }
        return data


class AchievementDetail(BaseModel):
    """Structured representation for standalone or embedded candidate achievements."""
    title: str
    description: Optional[str] = None
    organization: Optional[str] = None
    position: Optional[str] = None
    score: Optional[str] = None
    year: Optional[int] = None
    associated_project: Optional[str] = None
    category: str = "general"
    raw: Optional[str] = None
    source_evidence: Optional[str] = None


class CertificationDetail(BaseModel):
    """Structured representation for certifications retaining name, issuer, dates, IDs, and skills."""
    name: str
    issuing_organization: Optional[str] = None
    issue_date: Optional[str] = None
    year: Optional[int] = None
    expiration_date: Optional[str] = None
    credential_id: Optional[str] = None
    credential_url: Optional[str] = None
    skills: List[str] = Field(default_factory=list)
    raw: Optional[str] = None
    source_evidence: Optional[str] = None

# -------------------------------------------------------------------------
# 3. AI Audit Trail, Execution Metadata & Top-Level Output Container
# -------------------------------------------------------------------------
class AISuggestionAuditEntry(BaseModel):
    model_config = ConfigDict(extra="ignore")

    repair_id: str
    entity_type: str
    entity_index: Optional[int] = None
    field: str
    proposed_value: Any = None
    status: Literal["accepted", "rejected"]
    confidence: Optional[float] = None
    evidence: Optional[str] = None
    evidence_strength: Optional[str] = None
    rejection_reason: Optional[str] = None
    manual_review_required: bool = False


CURRENT_SCHEMA_VERSION = "2.0"


class Metadata(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schema_version: str = CURRENT_SCHEMA_VERSION
    parser_version: str = "2.0"
    status: str = "completed"
    created_at: str
    parsed_at: str
    file_name: str
    file_hash: str
    file_size_bytes: int
    ai_called_for_projects_or_experience: bool = True
    ai_used: bool = False
    confidence: Optional[Dict[str, float]] = None
    unresolved_blocks: Optional[Dict[str, Any]] = None
    ai_repairs: List[Dict[str, Any]] = Field(default_factory=list)
    ai_audit_trail: List[Dict[str, Any]] = Field(default_factory=list)
    manual_review_fields: List[str] = Field(default_factory=list)
    is_scanned_pdf: bool = False
    scanned_pages: List[int] = Field(default_factory=list)
    ocr_applied: bool = False
    validation_status: Optional[str] = None
    validation_summary: Optional[Dict[str, Any]] = None
    provenance: Optional[List[Dict[str, Any]]] = None
    normalization_stats: Optional[Dict[str, Any]] = None
    normalization_report: Optional[Dict[str, Any]] = None
    semantic_validation_report: Optional[Dict[str, Any]] = None
    confidence_breakdown: Optional[Dict[str, Any]] = None

class ResumeOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    profile: Profile
    education: List[EducationItem] = Field(default_factory=list)
    technical_skills: TechnicalSkills
    projects: List[Project] = Field(default_factory=list)
    experience: List[Experience] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)
    achievement_details: List[AchievementDetail] = Field(default_factory=list)
    certification_details: List[CertificationDetail] = Field(default_factory=list)
    metadata: Metadata


# -------------------------------------------------------------------------
# 4. Lossless Structured JSON Export Schema & Converter
# Preserves full candidate data (summary, multi-entry education + schooling,
# categorized skills, rich project descriptions/features/achievements,
# experience responsibilities, structured achievements & certification metadata)
# without exposing internal pipeline telemetry (`metadata`).
# -------------------------------------------------------------------------
class ContactDetailsSchema(BaseModel):
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None


class LinksSchema(BaseModel):
    github: Optional[str] = None
    linkedin: Optional[str] = None
    portfolio: Optional[str] = None


class ProfileTargetSchema(BaseModel):
    full_name: Optional[str] = None
    summary: Optional[str] = None
    contact: ContactDetailsSchema = Field(default_factory=ContactDetailsSchema)
    links: LinksSchema = Field(default_factory=LinksSchema)


class DegreeSchema(BaseModel):
    institution: Optional[str] = None
    Course: Optional[str] = None
    specialization: Optional[str] = None
    start_year: Optional[int] = None
    end_year: Optional[int] = None
    cgpa: Optional[float] = None
    backlogs: Optional[int] = None


class SchoolingSchema(BaseModel):
    class_10_percentage: Optional[float] = None
    class_12_percentage: Optional[float] = None
    class_10_school: Optional[str] = None
    class_12_school: Optional[str] = None
    class_10_year: Optional[int] = None
    class_12_year: Optional[int] = None


class EducationEntrySchema(BaseModel):
    institution: Optional[str] = None
    degree: Optional[str] = None
    course: Optional[str] = None
    specialization: Optional[str] = None
    start_year: Optional[int] = None
    end_year: Optional[int] = None
    graduation_year: Optional[int] = None
    cgpa: Optional[float] = None
    percentage: Optional[float] = None
    backlogs: Optional[int] = None


class EducationTargetSchema(BaseModel):
    degree: DegreeSchema = Field(default_factory=DegreeSchema)
    schooling: SchoolingSchema = Field(default_factory=SchoolingSchema)
    entries: List[EducationEntrySchema] = Field(default_factory=list)


class TechnicalSkillsTargetSchema(BaseModel):
    skills: List[str] = Field(default_factory=list)
    categories: Dict[str, List[str]] = Field(default_factory=dict)


class ProjectTargetItem(BaseModel):
    name: Optional[str] = None
    subtitle: Optional[str] = None
    role: Optional[str] = None
    description: Optional[str] = None
    problem_statement: Optional[str] = None
    technologies: List[str] = Field(default_factory=list)
    features: List[str] = Field(default_factory=list)
    implementation_details: List[str] = Field(default_factory=list)
    contributions: List[str] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)
    url: Optional[str] = None


class ExperienceTargetItem(BaseModel):
    company: Optional[str] = None
    organization: Optional[str] = None
    role: Optional[str] = None
    employment_type: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    description: Optional[str] = None
    responsibilities: List[str] = Field(default_factory=list)
    technologies: List[str] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)


class CertificationTargetItem(BaseModel):
    name: str
    issuing_organization: Optional[str] = None
    issue_date: Optional[str] = None
    year: Optional[int] = None
    expiration_date: Optional[str] = None
    credential_id: Optional[str] = None
    credential_url: Optional[str] = None
    skills: List[str] = Field(default_factory=list)


_YEAR_INT_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_FLOAT_GRADE_RE = re.compile(r"(\d+(?:\.\d+)?)")
_CLASS_10_RE = re.compile(r"\b(?:class\s*(?:x|10(?:th)?)|10th|ssc|matriculation)\b", re.IGNORECASE)
_CLASS_12_RE = re.compile(
    r"\b(?:class\s*(?:xii|12(?:th)?)|12th|hsc|10\s*\+\s*2|(?:higher|senior)\s+secondary|intermediate)\b",
    re.IGNORECASE,
)


def _extract_year_int(date_str: Optional[str]) -> Optional[int]:
    if not date_str:
        return None
    m = _YEAR_INT_RE.search(str(date_str))
    return int(m.group(1)) if m else None


def _extract_float_score(grade_str: Optional[str]) -> Optional[float]:
    if not grade_str:
        return None
    m = _FLOAT_GRADE_RE.search(str(grade_str))
    return float(m.group(1)) if m else None


def _split_project_title_subtitle(title: Optional[str], subtitle: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    if subtitle:
        if title and subtitle in title:
            short = re.split(r"\s*[—–·|]\s*", title, maxsplit=1)[0].strip()
            return short or title, subtitle
        return title, subtitle
    if title:
        for sep in (" — ", " – ", " · "):
            if sep in title:
                left, right = title.split(sep, 1)
                if left.strip() and right.strip():
                    return left.strip(), right.strip()
    return title, None


class ResumeJSONSchema(BaseModel):
    """Complete, lossless structured JSON export contract (excludes internal telemetry metadata)."""

    profile: ProfileTargetSchema = Field(default_factory=ProfileTargetSchema)
    education: EducationTargetSchema = Field(default_factory=EducationTargetSchema)
    technical_skills: TechnicalSkillsTargetSchema = Field(default_factory=TechnicalSkillsTargetSchema)
    projects: List[ProjectTargetItem] = Field(default_factory=list)
    experience: List[ExperienceTargetItem] = Field(default_factory=list)
    achievements: List[AchievementDetail] = Field(default_factory=list)
    certifications: List[CertificationTargetItem] = Field(default_factory=list)

    @classmethod
    def from_resume_output(cls, source: Union[ResumeOutput, Dict[str, Any]]) -> "ResumeJSONSchema":
        """Converts an internal ResumeOutput model or MongoDB dict into lossless structured JSON."""
        model = source if isinstance(source, ResumeOutput) else ResumeOutput.model_validate(
            {k: v for k, v in source.items() if k != "_id"}
        )

        # 1. Profile + Summary
        profile_out = ProfileTargetSchema(
            full_name=model.profile.full_name,
            summary=model.profile.summary,
            contact=ContactDetailsSchema(
                email=model.profile.email,
                phone=model.profile.phone,
                location=model.profile.location,
            ),
            links=LinksSchema(
                github=model.profile.github_url,
                linkedin=model.profile.linkedin_url,
                portfolio=model.profile.portfolio_url,
            ),
        )

        # 2. Education -> preserves all entries + structured {degree, schooling} view
        degree_out = DegreeSchema()
        class_10: Optional[float] = None
        class_12: Optional[float] = None
        class_10_school: Optional[str] = None
        class_12_school: Optional[str] = None
        class_10_year: Optional[int] = None
        class_12_year: Optional[int] = None
        edu_entries: List[EducationEntrySchema] = []
        primary_edu_selected = False

        def _clean_inst_label(inst: Optional[str]) -> Optional[str]:
            if not inst:
                return None
            cleaned = re.sub(
                r"^(?:Class\s+(?:XII|X|12(?:th)?|10(?:th)?)\s*[\(]?[A-Z]*[\)]?\s*[-–—·|,:]*\s*)",
                "",
                inst.strip(),
                flags=re.IGNORECASE,
            )
            cleaned = re.sub(r"^[·\-–—|,:\s]+", "", cleaned).strip()
            return cleaned or inst.strip()

        for edu in model.education:
            deg_str = (edu.degree or "").strip()
            inst_str = _clean_inst_label(edu.institution) or ""
            combined_edu = f"{deg_str} {inst_str}".strip()
            raw_grade = edu.grade_or_gpa or ""
            grade_val = edu.cgpa if edu.cgpa is not None else (
                edu.percentage if edu.percentage is not None else _extract_float_score(raw_grade)
            )
            is_pct = "%" in raw_grade or (grade_val is not None and grade_val > 10.0)
            s_yr = edu.start_year if edu.start_year is not None else _extract_year_int(edu.start_date)
            e_yr = edu.end_year if edu.end_year is not None else _extract_year_int(edu.end_date)
            cgpa_val = edu.cgpa if edu.cgpa is not None else (
                grade_val if (grade_val is not None and not is_pct and grade_val <= 10.0) else None
            )
            pct_val = edu.percentage if edu.percentage is not None else (grade_val if is_pct else None)

            clean_inst_out = _clean_inst_label(edu.institution)
            edu_entries.append(
                EducationEntrySchema(
                    institution=clean_inst_out,
                    degree=edu.degree,
                    course=edu.course or edu.degree,
                    specialization=edu.specialization or edu.field_of_study,
                    start_year=s_yr,
                    end_year=e_yr,
                    graduation_year=e_yr,
                    cgpa=cgpa_val,
                    percentage=pct_val,
                    backlogs=edu.backlogs,
                )
            )

            if _CLASS_10_RE.search(combined_edu):
                if class_10 is None:
                    class_10 = pct_val if pct_val is not None else grade_val
                    class_10_school = clean_inst_out
                    class_10_year = e_yr
                continue
            if _CLASS_12_RE.search(combined_edu):
                if class_12 is None:
                    class_12 = pct_val if pct_val is not None else grade_val
                    class_12_school = clean_inst_out
                    class_12_year = e_yr
                continue

            if not primary_edu_selected:
                degree_out = DegreeSchema(
                    institution=clean_inst_out,
                    Course=edu.course or edu.degree,
                    specialization=edu.specialization or edu.field_of_study,
                    start_year=s_yr,
                    end_year=e_yr,
                    cgpa=cgpa_val,
                    backlogs=edu.backlogs,
                )
                primary_edu_selected = True

        education_out = EducationTargetSchema(
            degree=degree_out,
            schooling=SchoolingSchema(
                class_10_percentage=class_10,
                class_12_percentage=class_12,
                class_10_school=class_10_school,
                class_12_school=class_12_school,
                class_10_year=class_10_year,
                class_12_year=class_12_year,
            ),
            entries=edu_entries,
        )

        # 3. Technical Skills -> categorized + original names preserved
        from src.normalization.data_normalizer import _normalize_skills_section

        raw_techs = list(model.technical_skills.technologies or [])
        skills_norm, _, _ = _normalize_skills_section(raw_techs)
        tech_out = TechnicalSkillsTargetSchema(
            skills=skills_norm.get("technologies", raw_techs),
            categories=skills_norm.get("categories", {}),
        )

        # 4. Projects -> full rich fields preserved (never technologies-only)
        projects_out: List[ProjectTargetItem] = []
        for proj in model.projects or []:
            raw_title = proj.name or proj.title
            proj_name, proj_sub = _split_project_title_subtitle(raw_title, proj.subtitle)
            projects_out.append(
                ProjectTargetItem(
                    name=proj_name,
                    subtitle=proj_sub,
                    role=proj.role,
                    description=proj.description,
                    problem_statement=proj.problem_statement,
                    technologies=list(proj.technologies or []),
                    features=list(proj.features or []),
                    implementation_details=list(proj.implementation_details or []),
                    contributions=list(proj.contributions or []),
                    achievements=list(proj.achievements or []),
                    url=proj.url or proj.link,
                )
            )

        # 5. Experience -> organization, employment_type, responsibilities & achievements preserved
        exp_out: List[ExperienceTargetItem] = []
        for exp in model.experience or []:
            resps = list(exp.responsibilities or [])
            if not resps and exp.description:
                resps = [ln.strip() for ln in exp.description.splitlines() if ln.strip()]
            exp_out.append(
                ExperienceTargetItem(
                    company=exp.company,
                    organization=exp.organization or exp.company,
                    role=exp.role,
                    employment_type=exp.employment_type or exp.experience_type,
                    start_date=exp.start_date,
                    end_date=exp.end_date,
                    description=exp.description,
                    responsibilities=resps,
                    technologies=list(exp.technologies or []),
                    achievements=list(exp.achievements or []),
                )
            )

        # 6. Achievements -> structured AchievementDetail objects
        ach_out: List[AchievementDetail] = []
        if model.achievement_details:
            ach_out = list(model.achievement_details)
        elif model.achievements:
            from src.normalization.data_normalizer import _parse_achievements

            for item in _parse_achievements(model.achievements):
                ach_out.append(
                    AchievementDetail(
                        title=item.get("title") or item.get("raw") or "",
                        description=item.get("description") or item.get("details"),
                        organization=item.get("organization"),
                        position=item.get("position"),
                        score=item.get("score"),
                        year=item.get("year"),
                        associated_project=item.get("associated_project"),
                        category=item.get("category") or "general",
                        raw=item.get("raw"),
                    )
                )

        # 7. Certifications -> full CertificationTargetItem (name, issuer, dates, credential ID/URL & skills)
        certs_out: List[CertificationTargetItem] = []
        if model.certification_details:
            for c in model.certification_details:
                certs_out.append(
                    CertificationTargetItem(
                        name=c.name,
                        issuing_organization=c.issuing_organization,
                        issue_date=c.issue_date,
                        year=c.year,
                        expiration_date=c.expiration_date,
                        credential_id=c.credential_id,
                        credential_url=c.credential_url,
                        skills=list(c.skills or []),
                    )
                )
        elif model.certifications:
            from src.normalization.data_normalizer import _parse_certification_entry

            for cert_text in model.certifications:
                if not cert_text or not str(cert_text).strip():
                    continue
                parsed_c = _parse_certification_entry(str(cert_text))
                yr_val = int(parsed_c["year"]) if parsed_c.get("year") and str(parsed_c["year"]).isdigit() else None
                certs_out.append(
                    CertificationTargetItem(
                        name=parsed_c.get("name") or str(cert_text).strip(),
                        issuing_organization=parsed_c.get("issuing_organization") or parsed_c.get("issuer"),
                        issue_date=parsed_c.get("issue_date"),
                        year=yr_val,
                        expiration_date=parsed_c.get("expiration_date"),
                        credential_id=parsed_c.get("credential_id"),
                        credential_url=parsed_c.get("credential_url"),
                        skills=list(parsed_c.get("skills") or []),
                    )
                )

        return cls(
            profile=profile_out,
            education=education_out,
            technical_skills=tech_out,
            projects=projects_out,
            experience=exp_out,
            achievements=ach_out,
            certifications=certs_out,
        )


def to_target_resume_json(source: Union[ResumeOutput, Dict[str, Any]]) -> Dict[str, Any]:
    """Serialize a parsed ResumeOutput (or dict) into complete lossless target JSON."""
    return ResumeJSONSchema.from_resume_output(source).model_dump()


# =========================================================================
# SCHEMA CHANGELOG & REVIVAL REFERENCE (REVERSIBLE MIGRATION GUIDE)
# =========================================================================
# Lossless Schema Upgrade vs previous stripped ResumeJSONSchema / flat ResumeOutput:
#   1. Profile retains `summary` alongside `full_name`, nested `contact`, and `links`.
#   2. Education retains ALL entries in `education.entries` (with course, specialization,
#      start_year, end_year, graduation_year, cgpa, percentage, backlogs) plus convenience
#      `education.degree` and `education.schooling` (including school names & years).
#   3. Technical skills preserve both `skills` and 8-category breakdown (`categories`).
#   4. Projects retain `name`, `subtitle`, `role`, `description`, `problem_statement`,
#      `technologies`, `features`, `implementation_details`, `contributions`, `achievements`, `url`
#      (previously stripped down to `{"skills": [...]}`).
#   5. Experience retains `company`, `organization`, `role`, `employment_type`, `start_date`,
#      `end_date`, `description`, `responsibilities`, `technologies`, `achievements`.
#   6. Achievements are retained as a dedicated structured list (`AchievementDetail`:
#      title, description, organization, position, score, year, associated_project).
#   7. Certifications retain `name`, `issuing_organization`, `issue_date`, `year`,
#      `expiration_date`, `credential_id`, `credential_url`, and associated `skills`.
#   8. Internal `ResumeOutput` keeps full backward compatibility with MongoDB v1/v2 records,
#      4-layer validation, LegacyResumeAdapter, and all unit/integration tests.
#
# HOW TO REVIVE PREVIOUS FLAT UI JSON FORMAT IF NEEDED:
#   In `ui/streamlit_app.py`, replace `to_target_resume_json(data)` with `_without_metadata(data)`
#   or pass raw `ResumeOutput.model_dump()` directly.
# =========================================================================