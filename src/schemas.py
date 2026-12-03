from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator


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