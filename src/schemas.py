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
    field_of_study: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    grade_or_gpa: Optional[str] = None
    source_evidence: Optional[str] = None

# -------------------------------------------------------------------------
# 2. Skills, Experience & Project Contracts (with list/object normalization)
# -------------------------------------------------------------------------
class TechnicalSkills(BaseModel):
    technologies: List[str] = Field(default_factory=list)
    skill_evidence: Dict[str, str] = Field(default_factory=dict)
    skill_details: List[Dict[str, Any]] = Field(default_factory=list)

class Project(BaseModel):
    title: Optional[str] = None
    name: Optional[str] = None
    role: Optional[str] = None
    description: Optional[str] = None
    technologies: List[str] = Field(default_factory=list)
    technology_evidence: Dict[str, List[Dict[str, Any]]] = Field(default_factory=dict)
    low_confidence_technologies: List[Dict[str, Any]] = Field(default_factory=list)
    link: Optional[str] = None
    source_evidence: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def normalize_input(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "title" not in data and "name" in data:
                data["title"] = data.get("name")
            elif "title" in data and not data["title"] and data.get("name"):
                data["title"] = data["name"]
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
            return {
                "title": title,
                "name": dump.get("name") or title,
                "role": dump.get("role"),
                "description": desc,
                "technologies": dump.get("technologies") or [],
                "technology_evidence": dump.get("technology_evidence") or {},
                "low_confidence_technologies": dump.get("low_confidence_technologies") or [],
                "link": dump.get("link"),
                "source_evidence": dump.get("source_evidence"),
            }
        return data

class Experience(BaseModel):
    company: Optional[str] = None
    role: Optional[str] = None
    experience_type: Optional[str] = "full_time"  # internship, volunteer, other, etc.
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    description: Optional[str] = None
    technologies: List[str] = Field(default_factory=list)
    technology_evidence: Dict[str, List[Dict[str, Any]]] = Field(default_factory=dict)
    low_confidence_technologies: List[Dict[str, Any]] = Field(default_factory=list)
    source_evidence: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def normalize_input(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "role" not in data and "title" in data:
                data["role"] = data.get("title")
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
            return {
                "company": dump.get("company"),
                "role": dump.get("role") or dump.get("title"),
                "experience_type": dump.get("experience_type", "full_time"),
                "start_date": dump.get("start_date"),
                "end_date": dump.get("end_date"),
                "description": desc,
                "technologies": dump.get("technologies") or [],
                "technology_evidence": dump.get("technology_evidence") or {},
                "low_confidence_technologies": dump.get("low_confidence_technologies") or [],
                "source_evidence": dump.get("source_evidence"),
            }
        return data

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
    metadata: Metadata


# -------------------------------------------------------------------------
# 4. Target Placement Export JSON Schema & Converter (Strict Format)
# Maps internal ResumeOutput -> UI / External JSON format without breaking
# validation, orchestrator telemetry, or MongoDB persistence.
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


class EducationTargetSchema(BaseModel):
    degree: DegreeSchema = Field(default_factory=DegreeSchema)
    schooling: SchoolingSchema = Field(default_factory=SchoolingSchema)


class TechnicalSkillsTargetSchema(BaseModel):
    skills: List[str] = Field(default_factory=list)


class ProjectTargetItem(BaseModel):
    skills: List[str] = Field(default_factory=list)


class CertificationTargetItem(BaseModel):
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


class ResumeJSONSchema(BaseModel):
    """Strict nested placement JSON export contract (excludes internal metadata)."""

    profile: ProfileTargetSchema = Field(default_factory=ProfileTargetSchema)
    education: EducationTargetSchema = Field(default_factory=EducationTargetSchema)
    technical_skills: TechnicalSkillsTargetSchema = Field(default_factory=TechnicalSkillsTargetSchema)
    projects: List[ProjectTargetItem] = Field(default_factory=list)
    experience: List[Dict[str, Any]] = Field(default_factory=list)
    certifications: List[CertificationTargetItem] = Field(default_factory=list)

    @classmethod
    def from_resume_output(cls, source: Union[ResumeOutput, Dict[str, Any]]) -> "ResumeJSONSchema":
        """Converts an internal ResumeOutput model or MongoDB dict into the strict target JSON format."""
        model = source if isinstance(source, ResumeOutput) else ResumeOutput.model_validate(
            {k: v for k, v in source.items() if k != "_id"}
        )

        # 1. Profile -> {full_name, contact: {email, phone, location}, links: {github, linkedin, portfolio}}
        profile_out = ProfileTargetSchema(
            full_name=model.profile.full_name,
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

        # 2. Education -> {degree: {...}, schooling: {class_10_percentage, class_12_percentage}}
        degree_out = DegreeSchema()
        class_10: Optional[float] = None
        class_12: Optional[float] = None
        primary_edu_selected = False

        for edu in model.education:
            deg_str = (edu.degree or "").strip()
            inst_str = (edu.institution or "").strip()
            combined_edu = f"{deg_str} {inst_str}".strip()

            if _CLASS_10_RE.search(combined_edu):
                if class_10 is None:
                    class_10 = _extract_float_score(edu.grade_or_gpa)
                continue
            if _CLASS_12_RE.search(combined_edu):
                if class_12 is None:
                    class_12 = _extract_float_score(edu.grade_or_gpa)
                continue

            if not primary_edu_selected:
                raw_grade = edu.grade_or_gpa or ""
                grade_val = _extract_float_score(raw_grade)
                # Treat out-of-10 values cleanly as CGPA (skip percentage-only scores unless <= 10)
                cgpa_val = grade_val if (grade_val is not None and "%" not in raw_grade and grade_val <= 10.0) else None
                degree_out = DegreeSchema(
                    institution=edu.institution,
                    Course=edu.degree,
                    specialization=edu.field_of_study,
                    start_year=_extract_year_int(edu.start_date),
                    end_year=_extract_year_int(edu.end_date),
                    cgpa=cgpa_val,
                    backlogs=None,
                )
                primary_edu_selected = True

        education_out = EducationTargetSchema(
            degree=degree_out,
            schooling=SchoolingSchema(
                class_10_percentage=class_10,
                class_12_percentage=class_12,
            ),
        )

        # 3. Technical Skills -> {"skills": [...]}
        tech_out = TechnicalSkillsTargetSchema(skills=list(model.technical_skills.technologies or []))

        # 4. Projects -> [{"skills": [...]}]
        projects_out = [
            ProjectTargetItem(skills=list(proj.technologies or []))
            for proj in (model.projects or [])
        ]

        # 5. Experience -> sanitized public entries ([] when none)
        exp_out = [
            {
                "company": exp.company,
                "role": exp.role,
                "experience_type": exp.experience_type,
                "start_date": exp.start_date,
                "end_date": exp.end_date,
                "description": exp.description,
                "technologies": list(exp.technologies or []),
            }
            for exp in (model.experience or [])
        ]

        # 6. Certifications -> [{"skills": [...]}] using deterministic skills extractor
        certs_out: List[CertificationTargetItem] = []
        if model.certifications:
            from src.parsers.skills_parser import extract_skills_with_evidence

            for cert_text in model.certifications:
                if not cert_text or not str(cert_text).strip():
                    continue
                accepted_sk, _ = extract_skills_with_evidence(
                    str(cert_text),
                    source_section="certifications",
                    raw_full_text=str(cert_text),
                    enable_semantic=False,
                )
                certs_out.append(
                    CertificationTargetItem(skills=[s.canonical_name for s in accepted_sk])
                )

        return cls(
            profile=profile_out,
            education=education_out,
            technical_skills=tech_out,
            projects=projects_out,
            experience=exp_out,
            certifications=certs_out,
        )


def to_target_resume_json(source: Union[ResumeOutput, Dict[str, Any]]) -> Dict[str, Any]:
    """Serialize a parsed ResumeOutput (or dict) into the strict target JSON dictionary."""
    return ResumeJSONSchema.from_resume_output(source).model_dump()


# =========================================================================
# SCHEMA CHANGELOG & REVIVAL REFERENCE (REVERSIBLE MIGRATION GUIDE)
# =========================================================================
# What changed in the strict target export schema (`ResumeJSONSchema`) vs `ResumeOutput`:
#   1. Top-level metadata & achievements removed from JSON export:
#        - Previously: ResumeOutput included `metadata` and `achievements`.
#        - Now: `ResumeJSONSchema` omits `metadata` and `achievements` cleanly.
#   2. Profile restructured into nested sub-objects:
#        - Previously: flat `profile.{full_name, email, phone, location, linkedin_url, github_url, portfolio_url, summary}`
#        - Now: `profile.full_name`,
#               `profile.contact.{email, phone, location}`,
#               `profile.links.{github, linkedin, portfolio}` (URL suffix `_url` dropped).
#   3. Education restructured from flat list into `{degree, schooling}`:
#        - Previously: `education: List[{institution, degree, field_of_study, start_date, end_date, grade_or_gpa, source_evidence}]`
#        - Now: `education.degree.{institution, Course, specialization, start_year, end_year, cgpa, backlogs}`
#               (exact key `Course`, integer years, numeric `cgpa`),
#               `education.schooling.{class_10_percentage, class_12_percentage}`.
#   4. Technical skills renamed & simplified:
#        - Previously: `technical_skills.{technologies, skill_evidence, skill_details}`
#        - Now: `technical_skills.{skills}` (plain list of skill names).
#   5. Projects & Certifications simplified to skill arrays per item:
#        - Previously: `projects: List[Project]`, `certifications: List[str]`
#        - Now: `projects: List[{"skills": [...]}]`, `certifications: List[{"skills": [...]}]`.
#   6. Internal `ResumeOutput` (Sections 1-3 above) was preserved unchanged so orchestrator,
#      4-layer validator, CanonicalResume adapter, MongoDB persistence, and all tests keep working.
#
# HOW TO REVIVE THE PREVIOUS FLAT UI JSON FORMAT IF NEEDED:
#   Option A (UI only - instant revert):
#     In `ui/streamlit_app.py`:
#       - Replace `display_data = to_target_resume_json(data)` -> `display_data = _without_metadata(data)` (or `data`)
#       - Replace `st.json(to_target_resume_json(r))` -> `st.json(_without_metadata(r))` (or `r`)
#
#   Option B (Full standalone flat schema snapshot - previous ResumeOutput reference):
#     class LegacyFlatResumeOutput(BaseModel):
#         profile: {full_name, email, phone, location, linkedin_url, github_url, portfolio_url, summary}
#         education: List[{institution, degree, field_of_study, start_date, end_date, grade_or_gpa, source_evidence}]
#         technical_skills: {technologies: List[str], skill_evidence: Dict[str, str], skill_details: List[Dict]}
#         projects: List[{title, name, role, description, technologies, technology_evidence, low_confidence_technologies, link, source_evidence}]
#         experience: List[{company, role, experience_type, start_date, end_date, description, technologies, ...}]
#         certifications: List[str]
#         achievements: List[str]
#         metadata: Metadata
# =========================================================================