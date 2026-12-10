"""
src/domain_models.py
Internal canonical resume domain models (Pydantic v2).
Richer internal representation for downstream intelligence and candidate search;
separate from the existing MongoDB persistence schema.

Flow Role:
    LegacyResumeAdapter.to_canonical() converts ResumeOutput -> CanonicalResume
    before AI repair (RepairPlanner / patch_applier) and candidate resolution
    (src/candidate_resolver.py), then LegacyResumeAdapter.to_legacy() converts back.
"""

from __future__ import annotations

from typing import Any, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, EmailStr, Field, HttpUrl, field_validator


# =========================================================================
# SECTION 1: Identity & Normalized Contact Value Objects
# =========================================================================
class Contact(BaseModel):
    model_config = ConfigDict(extra="ignore")

    email: EmailStr | None = None
    phone_raw: str | None = None
    phone_e164: str | None = None
    location: str | None = None
    linkedin_url: HttpUrl | None = None
    github_url: HttpUrl | None = None
    portfolio_url: HttpUrl | None = None

    @field_validator("linkedin_url", "github_url", "portfolio_url", mode="before")
    @classmethod
    def normalize_http_url(cls, v: Any) -> Any:
        if isinstance(v, str):
            v_str = v.strip()
            if not v_str:
                return None
            if not v_str.startswith(("http://", "https://")):
                v_str = f"https://{v_str}"
            return v_str
        return v

    @field_validator("email", mode="before")
    @classmethod
    def clean_email(cls, v: Any) -> Any:
        if isinstance(v, str):
            v_str = v.strip()
            return v_str if v_str else None
        return v


class Profile(BaseModel):
    model_config = ConfigDict(extra="ignore")

    full_name: str | None = None
    contact: Contact = Field(default_factory=Contact)
    summary: str | None = None


# =========================================================================
# SECTION 2: Canonical Skills & Source Evidence Models
# =========================================================================
class SkillEvidence(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str
    source_section: str | None = None
    source_name: str | None = None
    match_type: Literal["explicit", "alias", "semantic", "unsupported"] = "explicit"
    extraction_type: Literal["explicit", "inferred"] = "explicit"
    page: int | None = None
    start: int | None = None
    end: int | None = None


SkillCategory = Literal[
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
    "domain_specific",
    "soft_skills",
    "other",
]

SkillProficiency = Literal[
    "beginner",
    "intermediate",
    "advanced",
    "expert",
    "unknown",
]


class Skill(BaseModel):
    model_config = ConfigDict(extra="ignore")

    canonical_name: str
    category: SkillCategory = "other"
    aliases: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    evidence: list[SkillEvidence] = Field(default_factory=list)
    proficiency: SkillProficiency = "unknown"


# =========================================================================
# SECTION 3: Structured Education, Experience & Project Domain Models
# =========================================================================
GradeKind = Literal[
    "cgpa",
    "sgpa",
    "gpa",
    "percentage",
    "marks",
    "division",
    "other",
]


class Grade(BaseModel):
    model_config = ConfigDict(extra="ignore")

    raw: str
    value: float | None = None
    scale: float | None = None
    kind: GradeKind = "other"


DegreeLevel = Literal[
    "phd",
    "masters",
    "bachelors",
    "associate",
    "diploma",
    "secondary",
    "higher_secondary",
    "other",
]


class Education(BaseModel):
    model_config = ConfigDict(extra="ignore")

    institution: str | None = None
    degree: str | None = None
    course: str | None = None
    degree_level: DegreeLevel | None = None
    field_of_study: str | None = None
    specialization: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    start_year: int | None = None
    end_year: int | None = None
    is_current: bool = False
    is_expected: bool = False
    grade: Grade | None = None
    cgpa: float | None = None
    percentage: float | None = None
    backlogs: int | None = None
    source_evidence: str | None = None


ExperienceType = Literal[
    "virtual_internship",
    "internship",
    "volunteer",
    "freelance",
    "contract",
    "part_time",
    "full_time",
]


class Experience(BaseModel):
    model_config = ConfigDict(extra="ignore")

    company: str | None = None
    organization: str | None = None
    role: str | None = None
    experience_type: ExperienceType = "full_time"
    start_date: str | None = None
    end_date: str | None = None
    description: str | None = None
    responsibilities: list[str] = Field(default_factory=list)
    technologies: list[str] = Field(default_factory=list)
    achievements: list[str] = Field(default_factory=list)
    technology_evidence: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    low_confidence_technologies: list[dict[str, Any]] = Field(default_factory=list)
    confidence: float = 0.0
    source_evidence: str | None = None


class Project(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str | None = None
    subtitle: str | None = None
    role: str | None = None
    description: str | None = None
    problem_statement: str | None = None
    technologies: list[str] = Field(default_factory=list)
    features: list[str] = Field(default_factory=list)
    implementation_details: list[str] = Field(default_factory=list)
    contributions: list[str] = Field(default_factory=list)
    achievements: list[str] = Field(default_factory=list)
    technology_evidence: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    low_confidence_technologies: list[dict[str, Any]] = Field(default_factory=list)
    link: HttpUrl | None = None
    confidence: float = 0.0
    source_evidence: str | None = None

    @field_validator("link", mode="before")
    @classmethod
    def normalize_link(cls, v: Any) -> Any:
        if isinstance(v, str):
            v_str = v.strip()
            if not v_str:
                return None
            if not v_str.startswith(("http://", "https://")):
                v_str = f"https://{v_str}"
            return v_str
        return v


# =========================================================================
# SECTION 4: Top-Level Canonical Aggregate & Multi-Resume Candidate Profile
# Next -> Consumed by RepairPlanner, apply_patches, CandidateResolver, and MongoDBClient.
# =========================================================================
class CanonicalResume(BaseModel):
    model_config = ConfigDict(extra="ignore")

    profile: Profile = Field(default_factory=lambda: Profile(contact=Contact()))
    education: list[Education] = Field(default_factory=list)
    skills: list[Skill] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    experience: list[Experience] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    achievements: list[str] = Field(default_factory=list)
    achievement_details: list[dict[str, Any]] = Field(default_factory=list)
    certification_details: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Candidate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    candidate_id: str
    primary_profile: Profile = Field(default_factory=lambda: Profile(contact=Contact()))
    aggregated_skills: list[str] = Field(default_factory=list)
    education_history: list[Education] = Field(default_factory=list)
    experience_history: list[Experience] = Field(default_factory=list)
    project_history: list[Project] = Field(default_factory=list)
    resume_ids: list[str] = Field(default_factory=list)
    latest_resume_id: str | None = None
    file_hashes: list[str] = Field(default_factory=list)
    created_at: str
    updated_at: str

