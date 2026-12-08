"""
src/validation/resume_validator.py
Four-layer resume validation engine designed for high-reliability placement pipelines:
  Layer 1: Structural validation (types, required structures, schema version, unexpected keys).
  Layer 2: Field-level validation (contact formats, separate CGPA/SGPA/%, 10th/12th isolation, dates, skills).
  Layer 3: Semantic cross-field validation (chronology, swapped grades, tech leakage, institution-as-name).
  Layer 4: Provenance validation (evidence tracing to original text, page lookup, method vs validation status).

Flow Role:
    Called twice inside orchestrator.parse() (Pre-AI + Post-AI) and before MongoDB
    persistence inside database.MongoDBClient.upload_resume().
    Execution order inside validate_resume():
      validate_structural() -> validate_fields() -> validate_semantic()
        -> build_and_validate_provenance() -> _build_field_states_and_confidence()
        -> ValidationReport
"""

from __future__ import annotations

import datetime
import re
import time
from typing import Any, Dict, List, Literal, Optional, Set, Tuple, Union
from pydantic import BaseModel, EmailStr, Field, HttpUrl, TypeAdapter, ValidationError

from src.adapters.legacy_resume_adapter import LegacyResumeAdapter
from src.domain_models import CanonicalResume
from src.parsers.date_parser import _iso_to_comparable_bounds, validate_date_sequence, validate_date_value
from src.validation.profile_validator import (
    validate_full_name,
    validate_github_url,
    validate_linkedin_url,
)
from src.schemas import (
    CURRENT_SCHEMA_VERSION,
    EducationItem,
    Experience as LegacyExperience,
    Metadata,
    Profile as LegacyProfile,
    Project as LegacyProject,
    ResumeOutput,
    TechnicalSkills,
)

_EMAIL_ADAPTER = TypeAdapter(EmailStr)
_URL_ADAPTER = TypeAdapter(HttpUrl)

_PHONE_FORBIDDEN_RE = re.compile(
    r"^(?:\d{4}\s*[-–—]\s*\d{4}|\d{1,2}(?:\.\d+)?\s*/\s*10|\d{1,2}\s*%)$"
)
_INSTITUTION_KEYWORDS = {
    "college", "university", "institute", "institution", "school", "academy",
    "polytechnic", "engineering", "vidyalaya", "board",
}
_PLACEHOLDER_STRINGS = {
    "unknown", "unknown company", "unknown project", "untitled", "untitled project",
    "n/a", "na", "not specified", "not available", "none", "null", "company",
    "achievements", "awards", "projects", "education", "skills", "certifications",
}
_ASPIRATIONAL_SKILL_PHRASE_RE = re.compile(
    r"\b(?:interested\s+in\s+learning|currently\s+learning|eager\s+to\s+learn|"
    r"want\s+to\s+learn|planning\s+to\s+learn|beginner\s+in)\b",
    re.IGNORECASE,
)


class ValidationIssue(BaseModel):
    layer: Literal["structural", "field", "semantic", "provenance"]
    severity: Literal["error", "warning"]
    field_path: str
    message: str
    value: Any = None


class FieldProvenance(BaseModel):
    field_path: str
    value: Any
    source_section: Optional[str] = None
    evidence_snippet: Optional[str] = None
    page_number: Optional[int] = None
    extraction_method: Literal[
        "python_heuristic", "python_regex", "ai_repair", "ocr_tesseract", "unknown"
    ] = "python_heuristic"
    validation_status: Literal[
        "verified", "needs_review", "invalid", "unverified", "ai_repaired"
    ] = "unverified"
    extraction_confidence: Optional[float] = None
    evidence_strength: Literal["exact", "normalized", "contextual", "none"] = "none"


FieldState = Literal["VALID", "MISSING", "INVALID", "AMBIGUOUS", "NEEDS_REVIEW"]


class ValidationReport(BaseModel):
    is_structurally_valid: bool = True
    is_valid: bool = True
    status: Literal["validated", "needs_review", "invalid"] = "validated"
    issues: List[ValidationIssue] = Field(default_factory=list)
    unresolved_fields: List[str] = Field(default_factory=list)
    provenance: List[FieldProvenance] = Field(default_factory=list)
    field_states: Dict[str, FieldState] = Field(default_factory=dict)
    confidence_breakdown: Dict[str, Any] = Field(default_factory=dict)
    semantic_validation_report: Dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0


# =========================================================================
# LAYER 1: Structural Schema & Unexpected-Field Validation
# =========================================================================
def _collect_unexpected_fields(raw_dict: Dict[str, Any], model_cls: Any, prefix: str) -> List[ValidationIssue]:
    issues: List[ValidationIssue] = []
    allowed = set(model_cls.model_fields.keys())
    if prefix == "":
        allowed.update({"_id", "uploaded_at", "extra"})
    for key in raw_dict.keys():
        if key not in allowed:
            issues.append(
                ValidationIssue(
                    layer="structural",
                    severity="warning",
                    field_path=f"{prefix}.{key}".lstrip("."),
                    message=f"Unexpected or unsupported field '{key}'",
                    value=raw_dict.get(key),
                )
            )
    return issues


def validate_structural(
    resume_data: Union[ResumeOutput, CanonicalResume, Dict[str, Any]]
) -> Tuple[Optional[ResumeOutput], Optional[CanonicalResume], List[ValidationIssue]]:
    """
    Layer 1: Structural Validation against ResumeOutput and CanonicalResume.
    Checks required fields, types, nested structures, schema_version, and unexpected keys.
    """
    issues: List[ValidationIssue] = []
    legacy_model: Optional[ResumeOutput] = None
    canonical_model: Optional[CanonicalResume] = None

    if isinstance(resume_data, ResumeOutput):
        legacy_model = resume_data
    elif isinstance(resume_data, CanonicalResume):
        canonical_model = resume_data
        try:
            legacy_model = LegacyResumeAdapter.to_legacy(canonical_model)
        except Exception as err:
            issues.append(
                ValidationIssue(
                    layer="structural",
                    severity="error",
                    field_path="root",
                    message=f"Canonical-to-legacy conversion failed: {err}",
                )
            )
            return None, canonical_model, issues
    elif isinstance(resume_data, dict):
        # Check unexpected keys on root and sub-models before Pydantic extra='ignore' strips them
        issues.extend(_collect_unexpected_fields(resume_data, ResumeOutput, ""))
        if isinstance(resume_data.get("profile"), dict):
            issues.extend(_collect_unexpected_fields(resume_data["profile"], LegacyProfile, "profile"))
        if isinstance(resume_data.get("technical_skills"), dict):
            issues.extend(_collect_unexpected_fields(resume_data["technical_skills"], TechnicalSkills, "technical_skills"))
        if isinstance(resume_data.get("metadata"), dict):
            issues.extend(_collect_unexpected_fields(resume_data["metadata"], Metadata, "metadata"))
        for idx, edu_d in enumerate(resume_data.get("education") or []):
            if isinstance(edu_d, dict):
                issues.extend(_collect_unexpected_fields(edu_d, EducationItem, f"education[{idx}]"))
        for idx, exp_d in enumerate(resume_data.get("experience") or []):
            if isinstance(exp_d, dict):
                issues.extend(_collect_unexpected_fields(exp_d, LegacyExperience, f"experience[{idx}]"))
        for idx, proj_d in enumerate(resume_data.get("projects") or []):
            if isinstance(proj_d, dict):
                issues.extend(_collect_unexpected_fields(proj_d, LegacyProject, f"projects[{idx}]"))

        data_copy = {k: v for k, v in resume_data.items() if k != "_id"}
        try:
            legacy_model = ResumeOutput.model_validate(data_copy)
        except ValidationError as err:
            for e in err.errors():
                loc = ".".join(str(x) for x in e.get("loc", [])) or "root"
                issues.append(
                    ValidationIssue(
                        layer="structural",
                        severity="error",
                        field_path=loc,
                        message=e.get("msg", "Structural validation failed"),
                    )
                )
            return None, None, issues
    else:
        issues.append(
            ValidationIssue(
                layer="structural",
                severity="error",
                field_path="root",
                message=f"Unsupported type '{type(resume_data).__name__}'",
            )
        )
        return None, None, issues

    # Schema version verification
    schema_ver = getattr(legacy_model.metadata, "schema_version", None)
    if not schema_ver:
        issues.append(
            ValidationIssue(
                layer="structural",
                severity="warning",
                field_path="metadata.schema_version",
                message=f"Missing schema_version; expected '{CURRENT_SCHEMA_VERSION}'",
            )
        )
    elif str(schema_ver) not in (CURRENT_SCHEMA_VERSION, "1.0"):
        issues.append(
            ValidationIssue(
                layer="structural",
                severity="warning",
                field_path="metadata.schema_version",
                message=f"Unsupported schema_version '{schema_ver}'",
                value=schema_ver,
            )
        )

    # CanonicalResume conversion check
    if canonical_model is None:
        try:
            canonical_model = LegacyResumeAdapter.to_canonical(legacy_model)
        except ValidationError as err:
            for e in err.errors():
                loc = ".".join(str(x) for x in e.get("loc", [])) or "canonical"
                issues.append(
                    ValidationIssue(
                        layer="structural",
                        severity="error",
                        field_path=loc,
                        message=f"CanonicalResume validation failed: {e.get('msg')}",
                    )
                )
            return legacy_model, None, issues

    return legacy_model, canonical_model, issues


# =========================================================================
# LAYER 2: Domain & Format Field Validation (Contact, Education, Exp, Projects, Skills)
# Next -> Field issues merge with structural issues before semantic checks (Layer 3).
# =========================================================================
def validate_fields(
    legacy: ResumeOutput,
    canonical: Optional[CanonicalResume] = None,
) -> List[ValidationIssue]:
    """
    Layer 2: Field-level domain validation across contact, education, experience, projects, and skills.
    """
    issues: List[ValidationIssue] = []
    profile = legacy.profile

    # 1. Profile & Contact validation (single source of truth in profile_validator)
    if profile.full_name is not None and str(profile.full_name).strip():
        name_res = validate_full_name(profile.full_name)
        if not name_res.is_valid:
            issues.append(
                ValidationIssue(
                    layer="field",
                    severity="error",
                    field_path="profile.full_name",
                    message=name_res.reason or f"Invalid candidate name '{profile.full_name}'",
                    value=profile.full_name,
                )
            )

    if profile.email:
        try:
            _EMAIL_ADAPTER.validate_python(profile.email.strip())
        except ValidationError:
            issues.append(
                ValidationIssue(
                    layer="field",
                    severity="error",
                    field_path="profile.email",
                    message=f"Invalid email format '{profile.email}'",
                    value=profile.email,
                )
            )

    if profile.phone:
        p_str = profile.phone.strip()
        digits = re.findall(r"\d", p_str)
        if _PHONE_FORBIDDEN_RE.match(p_str) or not (7 <= len(digits) <= 15):
            issues.append(
                ValidationIssue(
                    layer="field",
                    severity="error",
                    field_path="profile.phone",
                    message=f"Invalid phone number format '{p_str}'",
                    value=p_str,
                )
            )

    if profile.linkedin_url:
        li_res = validate_linkedin_url(profile.linkedin_url)
        if not li_res.is_valid:
            issues.append(
                ValidationIssue(
                    layer="field",
                    severity="error",
                    field_path="profile.linkedin_url",
                    message=li_res.reason or f"Invalid LinkedIn profile URL '{profile.linkedin_url}'",
                    value=profile.linkedin_url,
                )
            )

    if profile.github_url:
        gh_res = validate_github_url(profile.github_url)
        if not gh_res.is_valid:
            issues.append(
                ValidationIssue(
                    layer="field",
                    severity="error",
                    field_path="profile.github_url",
                    message=gh_res.reason or f"Invalid GitHub profile URL '{profile.github_url}'",
                    value=profile.github_url,
                )
            )

    if profile.portfolio_url:
        url_str = str(profile.portfolio_url).strip()
        normalized_url = url_str if url_str.startswith(("http://", "https://")) else f"https://{url_str}"
        try:
            _URL_ADAPTER.validate_python(normalized_url)
        except ValidationError:
            issues.append(
                ValidationIssue(
                    layer="field",
                    severity="error",
                    field_path="profile.portfolio_url",
                    message=f"Invalid URL format '{url_str}'",
                    value=url_str,
                )
            )

    # 2. Education field-level checks
    current_year = datetime.date.today().year
    can_edu_list = canonical.education if canonical else []
    for idx, edu in enumerate(legacy.education):
        prefix = f"education[{idx}]"
        can_edu = can_edu_list[idx] if idx < len(can_edu_list) else None

        seq_ok, seq_err = validate_date_sequence(
            edu.start_date,
            edu.end_date,
            is_current=can_edu.is_current if can_edu else False,
            is_expected=can_edu.is_expected if can_edu else False,
        )
        if not seq_ok and seq_err:
            issues.append(
                ValidationIssue(
                    layer="field",
                    severity="error",
                    field_path=f"{prefix}.dates",
                    message=seq_err,
                    value={"start_date": edu.start_date, "end_date": edu.end_date},
                )
            )

        # Validate grade bounds and kind separation (CGPA / SGPA / percentage)
        if can_edu and can_edu.grade and can_edu.grade.value is not None:
            g = can_edu.grade
            if g.kind in ("cgpa", "sgpa") and g.value > 10.0:
                issues.append(
                    ValidationIssue(
                        layer="field",
                        severity="error",
                        field_path=f"{prefix}.grade_or_gpa",
                        message=f"{g.kind.upper()} value {g.value} exceeds max 10.0 scale",
                        value=edu.grade_or_gpa,
                    )
                )
            elif g.kind == "gpa":
                max_scale = g.scale if g.scale else 10.0
                if g.value > max_scale:
                    issues.append(
                        ValidationIssue(
                            layer="field",
                            severity="error",
                            field_path=f"{prefix}.grade_or_gpa",
                            message=f"GPA value {g.value} exceeds scale {max_scale}",
                            value=edu.grade_or_gpa,
                        )
                    )
            elif g.kind == "percentage" and not (0.0 <= g.value <= 100.0):
                issues.append(
                    ValidationIssue(
                        layer="field",
                        severity="error",
                        field_path=f"{prefix}.grade_or_gpa",
                        message=f"Percentage value {g.value} outside valid 0-100 range",
                        value=edu.grade_or_gpa,
                    )
                )

        # Ensure 10th and 12th markers are not mixed in a single entry
        combined_deg = f"{edu.degree or ''} {edu.field_of_study or ''}".lower()
        has_10 = bool(re.search(r"\b(?:10th|class\s*x|ssc|matriculation)\b", combined_deg))
        has_12 = bool(re.search(r"\b(?:12th|class\s*xii|hsc|intermediate)\b", combined_deg))
        if has_10 and has_12:
            issues.append(
                ValidationIssue(
                    layer="field",
                    severity="error",
                    field_path=f"{prefix}.degree",
                    message="Single education entry mixes 10th and 12th qualifications",
                    value=edu.degree,
                )
            )

        # Check expected vs completed graduation year
        if edu.end_date and re.fullmatch(r"\d{4}", edu.end_date.strip()):
            end_yr = int(edu.end_date.strip())
            if end_yr > current_year and can_edu and not can_edu.is_expected and not can_edu.is_current:
                issues.append(
                    ValidationIssue(
                        layer="field",
                        severity="warning",
                        field_path=f"{prefix}.end_date",
                        message=f"Future graduation year '{end_yr}' should be treated as expected graduation",
                        value=edu.end_date,
                    )
                )

    # 3. Experience field-level checks
    for idx, exp in enumerate(legacy.experience):
        prefix = f"experience[{idx}]"
        is_cur = bool(exp.end_date and exp.end_date.strip().lower() in ("present", "current", "now"))
        seq_ok, seq_err = validate_date_sequence(exp.start_date, exp.end_date, is_current=is_cur)
        if not seq_ok and seq_err:
            issues.append(
                ValidationIssue(
                    layer="field",
                    severity="error",
                    field_path=f"{prefix}.dates",
                    message=seq_err,
                    value={"start_date": exp.start_date, "end_date": exp.end_date},
                )
            )

        comp_low = (exp.company or "").strip().lower()
        role_low = (exp.role or "").strip().lower()
        if comp_low in _PLACEHOLDER_STRINGS and exp.company is not None:
            issues.append(
                ValidationIssue(
                    layer="field",
                    severity="warning",
                    field_path=f"{prefix}.company",
                    message=f"Suspicious or placeholder company name '{exp.company}'",
                    value=exp.company,
                )
            )
        if not comp_low and not role_low:
            issues.append(
                ValidationIssue(
                    layer="field",
                    severity="error",
                    field_path=prefix,
                    message="Experience entry has neither company nor role",
                )
            )

    # 4. Projects field-level checks
    for idx, proj in enumerate(legacy.projects):
        prefix = f"projects[{idx}]"
        p_title = (proj.title or proj.name or "").strip().lower()
        if not p_title or p_title in _PLACEHOLDER_STRINGS:
            issues.append(
                ValidationIssue(
                    layer="field",
                    severity="warning",
                    field_path=f"{prefix}.title",
                    message=f"Project title missing or placeholder '{proj.title}'",
                    value=proj.title,
                )
            )
        if not proj.description or not proj.description.strip():
            issues.append(
                ValidationIssue(
                    layer="field",
                    severity="warning",
                    field_path=f"{prefix}.description",
                    message=f"Project '{proj.title or idx}' has missing description",
                )
            )
        else:
            from src.parsers.skills_parser import extract_skills as _extract_skills
            desc_skills = {
                s
                for bucket, skills in _extract_skills(f"{proj.title or ''} {proj.description}").items()
                for s in skills
                if s.lower() not in {"user experience", "artificial intelligence", "machine learning", "deep learning", "natural language processing", "computer vision", "retrieval-augmented generation", "scalability"}
            }
            existing_techs_low = {t.strip().lower() for t in (proj.technologies or [])}
            missing_named = sorted(s for s in desc_skills if s.lower() not in existing_techs_low)
            if missing_named:
                issues.append(
                    ValidationIssue(
                        layer="field",
                        severity="warning",
                        field_path=f"{prefix}.technologies",
                        message=f"Named technologies present in description missing from project technologies: {', '.join(missing_named)}",
                        value=missing_named,
                    )
                )

    # 5. Certifications field-level checks (duplicates, unrelated links)
    seen_certs: Set[str] = set()
    for c_idx, cert in enumerate(legacy.certifications):
        c_clean = cert.strip()
        c_low = c_clean.lower()
        if re.search(r"(?:^embedded\s+links:?$|^(?:https?://|mailto:|www\.)\S+$|linkedin\.com/|github\.com/)", c_low):
            issues.append(
                ValidationIssue(
                    layer="field",
                    severity="warning",
                    field_path=f"certifications[{c_idx}]",
                    message=f"Unrelated URL or link metadata inside certifications: '{c_clean}'",
                    value=c_clean,
                )
            )
        elif c_low in seen_certs:
            issues.append(
                ValidationIssue(
                    layer="field",
                    severity="warning",
                    field_path=f"certifications[{c_idx}]",
                    message=f"Duplicate certification '{c_clean}' detected",
                    value=c_clean,
                )
            )
        seen_certs.add(c_low)

    # 6. Skills field-level checks (duplicates, proficiency, aspirational, non-tech phrases)
    seen_skills: Set[str] = set()
    for s_idx, skill_name in enumerate(legacy.technical_skills.technologies):
        clean_sk = skill_name.strip()
        sk_low = clean_sk.lower()
        if sk_low in seen_skills:
            issues.append(
                ValidationIssue(
                    layer="field",
                    severity="warning",
                    field_path=f"technical_skills.technologies[{s_idx}]",
                    message=f"Duplicate skill '{clean_sk}' detected",
                    value=clean_sk,
                )
            )
        seen_skills.add(sk_low)

        if sk_low in {"user experience", "scalability", "problem solving"}:
            issues.append(
                ValidationIssue(
                    layer="field",
                    severity="warning",
                    field_path=f"technical_skills.technologies[{s_idx}]",
                    message=f"Generic conceptual phrase '{clean_sk}' classified as technical skill",
                    value=clean_sk,
                )
            )

        if _ASPIRATIONAL_SKILL_PHRASE_RE.search(clean_sk):
            issues.append(
                ValidationIssue(
                    layer="field",
                    severity="error",
                    field_path=f"technical_skills.technologies[{s_idx}]",
                    message=f"Aspirational phrase stored as skill '{clean_sk}'",
                    value=clean_sk,
                )
            )

    return issues


# =========================================================================
# LAYER 3: Cross-Field Semantic Consistency Validation
# Next -> All issues pass into Layer 4 provenance tracing & confidence breakdown.
# =========================================================================
def validate_semantic(
    legacy: ResumeOutput,
    canonical: Optional[CanonicalResume] = None,
) -> List[ValidationIssue]:
    """
    Layer 3: Semantic cross-field validation.
    Flags contradictions or likely mistakes for review rather than rejecting legitimate histories.
    """
    issues: List[ValidationIssue] = []

    # 1. Name vs Institution/Company check
    full_name = (legacy.profile.full_name or "").strip()
    if full_name:
        tokens = set(re.findall(r"\b[a-zA-Z]+\b", full_name.lower()))
        if tokens & _INSTITUTION_KEYWORDS or full_name.lower() in _PLACEHOLDER_STRINGS:
            issues.append(
                ValidationIssue(
                    layer="semantic",
                    severity="warning",
                    field_path="profile.full_name",
                    message=f"Candidate name '{full_name}' resembles an institution or heading",
                    value=full_name,
                )
            )

    # 2. CGPA vs Percentage interchange detection
    if canonical:
        for idx, edu in enumerate(canonical.education):
            if edu.grade and edu.grade.value is not None:
                if edu.grade.kind == "percentage" and edu.grade.value <= 10.0:
                    issues.append(
                        ValidationIssue(
                            layer="semantic",
                            severity="warning",
                            field_path=f"education[{idx}].grade_or_gpa",
                            message=f"Suspicious low percentage ({edu.grade.value}%): possible CGPA/percentage interchange",
                            value=edu.grade.raw,
                        )
                    )
                if edu.grade.kind in ("cgpa", "sgpa") and edu.grade.value > 10.0:
                    issues.append(
                        ValidationIssue(
                            layer="semantic",
                            severity="warning",
                            field_path=f"education[{idx}].grade_or_gpa",
                            message=f"Suspicious CGPA ({edu.grade.value}): possible percentage/CGPA interchange",
                            value=edu.grade.raw,
                        )
                    )

        # 3. Cross-record Education degree level chronology (10th <= 12th <= Bachelors <= Masters <= PhD)
        level_rank = {
            "secondary": 1,
            "higher_secondary": 2,
            "diploma": 2,
            "associate": 2,
            "bachelors": 3,
            "masters": 4,
            "phd": 5,
        }
        dated_levels: List[Tuple[int, int, str, int]] = []
        for idx, edu in enumerate(canonical.education):
            rank = level_rank.get(edu.degree_level or "", 0)
            if rank and edu.end_date:
                dv = validate_date_value(edu.end_date)
                bounds = _iso_to_comparable_bounds(dv.get("normalized_iso"), is_end=True)
                if bounds:
                    dated_levels.append((rank, bounds[0], edu.degree or edu.degree_level or "", idx))

        for i in range(len(dated_levels)):
            for j in range(i + 1, len(dated_levels)):
                r1, y1, d1, idx1 = dated_levels[i]
                r2, y2, d2, idx2 = dated_levels[j]
                if r1 < r2 and y1 > y2:
                    issues.append(
                        ValidationIssue(
                            layer="semantic",
                            severity="warning",
                            field_path=f"education[{idx1}].end_date",
                            message=f"Lower degree '{d1}' ({y1}) ends after higher degree '{d2}' ({y2}); flagged for review",
                            value={"lower": (d1, y1), "higher": (d2, y2)},
                        )
                    )
                elif r1 > r2 and y1 < y2:
                    issues.append(
                        ValidationIssue(
                            layer="semantic",
                            severity="warning",
                            field_path=f"education[{idx1}].end_date",
                            message=f"Higher degree '{d1}' ({y1}) ends before lower degree '{d2}' ({y2}); flagged for review",
                            value={"higher": (d1, y1), "lower": (d2, y2)},
                        )
                    )

    # 4. Project technology isolation check (do not copy unrelated technologies)
    for idx, proj in enumerate(legacy.projects):
        if not proj.technologies:
            continue
        proj_blob = f"{proj.title or ''} {proj.name or ''} {proj.description or ''}".lower()
        if not proj_blob.strip():
            continue
        # Only flag if proj.description is non-empty and tech has zero token presence anywhere in proj_blob
        # Note: explicit 'Tech Stack:' lines are usually preserved in proj.technologies, so check if any other project had it
        for tech in proj.technologies:
            t_low = tech.strip().lower()
            if len(t_low) >= 4 and t_low not in proj_blob:
                # Allow verified project technology_evidence anchored in project text
                tech_evs = (getattr(proj, "technology_evidence", None) or {}).get(tech) or []
                ev_hit = any(
                    isinstance(ev, dict)
                    and ev.get("text")
                    and str(ev["text"]).strip().lower() in (f"{proj_blob} {(proj.source_evidence or '').lower()}")
                    for ev in tech_evs
                )
                # Allow common normalized synonyms e.g. 'aws' vs 'amazon web services', 'js' vs 'javascript'
                alias_hit = (
                    ev_hit
                    or (t_low == "retrieval-augmented generation" and "rag" in proj_blob)
                    or (t_low == "large language models" and "llm" in proj_blob)
                    or (t_low == "natural language processing" and "nlp" in proj_blob)
                    or (t_low == "computer vision" and ("cv" in proj_blob or "opencv" in proj_blob))
                    or (t_low == "artificial intelligence" and ("ai" in proj_blob or "agent" in proj_blob))
                )
                if not alias_hit:
                    # Also check if single words overlap significantly
                    issues.append(
                        ValidationIssue(
                            layer="semantic",
                            severity="warning",
                            field_path=f"projects[{idx}].technologies",
                            message=f"Technology '{tech}' lacks local evidence in project '{proj.title}'",
                            value=tech,
                        )
                    )

    # 4b. Experience technology isolation check (equivalent check when description is present)
    for idx, exp in enumerate(legacy.experience):
        if not exp.technologies or not (exp.description or "").strip():
            continue
        exp_blob = f"{exp.role or ''} {exp.company or ''} {exp.description or ''}".lower()
        for tech in exp.technologies:
            t_low = tech.strip().lower()
            if len(t_low) >= 4 and t_low not in exp_blob:
                tech_evs = (getattr(exp, "technology_evidence", None) or {}).get(tech) or []
                ev_hit = any(
                    isinstance(ev, dict)
                    and ev.get("text")
                    and str(ev["text"]).strip().lower() in (f"{exp_blob} {(exp.source_evidence or '').lower()}")
                    for ev in tech_evs
                )
                alias_hit = (
                    ev_hit
                    or (t_low == "retrieval-augmented generation" and "rag" in exp_blob)
                    or (t_low == "large language models" and "llm" in exp_blob)
                    or (t_low == "natural language processing" and "nlp" in exp_blob)
                    or (t_low == "computer vision" and ("cv" in exp_blob or "opencv" in exp_blob))
                    or (t_low == "artificial intelligence" and ("ai" in exp_blob or "agent" in exp_blob))
                )
                if not alias_hit:
                    issues.append(
                        ValidationIssue(
                            layer="semantic",
                            severity="warning",
                            field_path=f"experience[{idx}].technologies",
                            message=f"Technology '{tech}' lacks local evidence in experience '{exp.role or exp.company or idx}'",
                            value=tech,
                        )
                    )

    # 5. Completely empty resume content check (prevent empty candidate marked as validated)
    has_identity = bool(legacy.profile.full_name or legacy.profile.email or legacy.profile.phone)
    has_content = bool(
        legacy.education
        or legacy.experience
        or legacy.projects
        or legacy.technical_skills.technologies
    )
    if not has_identity and not has_content:
        issues.append(
            ValidationIssue(
                layer="semantic",
                severity="error",
                field_path="root",
                message="Extracted resume contains neither candidate identity nor structured resume content",
            )
        )
    elif not has_content:
        issues.append(
            ValidationIssue(
                layer="semantic",
                severity="warning",
                field_path="root",
                message="No education, experience, projects, or technical skills could be extracted",
            )
        )

    return issues


# =========================================================================
# LAYER 4: Pre-Indexed Evidence Tracing & Per-Field Provenance Builder
# =========================================================================
_WS_RE = re.compile(r"\s+")
_DASH_SEP_RE = re.compile(r"\s*[—–·\-]\s*")
_URL_SCHEME_RE = re.compile(r"^https?://", re.IGNORECASE)
_URL_WWW_RE = re.compile(r"^www\.", re.IGNORECASE)
_YEAR_MONTH_RE = re.compile(r"\d{4}-\d{2}")


def _norm_dashes_and_ws(text: str) -> str:
    """Normalizes horizontal separator dashes/middots and whitespace for provenance lookup."""
    out = _DASH_SEP_RE.sub(" - ", text.lower())
    return _WS_RE.sub(" ", out).strip()


class _CorpusIndex:
    """Precomputed lazy O(N) text & page lookup index shared across all provenance lookups for one resume."""

    __slots__ = ("original_text", "orig_lower", "_norm_orig", "_dash_lines", "_pages_lower")

    def __init__(self, original_text: str, pages: Optional[List[Dict[str, Any]]] = None) -> None:
        self.original_text = original_text
        self.orig_lower = original_text.lower() if original_text else ""
        self._norm_orig: Optional[str] = None
        self._dash_lines: Optional[List[Tuple[str, str]]] = None
        self._pages_lower: Optional[List[Tuple[Optional[int], str]]] = (
            [
                (p.get("page_number"), (p.get("original_text") or p.get("text") or "").lower())
                for p in pages
            ]
            if pages
            else None
        )

    @property
    def norm_orig(self) -> str:
        if self._norm_orig is None:
            self._norm_orig = _WS_RE.sub(" ", self.orig_lower)
        return self._norm_orig

    @property
    def dash_lines(self) -> List[Tuple[str, str]]:
        if self._dash_lines is None:
            self._dash_lines = [
                (clean, _norm_dashes_and_ws(clean))
                for orig_line in self.original_text.splitlines()
                if (clean := orig_line.strip())
            ]
        return self._dash_lines

    def lookup_page(self, needle_low: str) -> Optional[int]:
        if not self._pages_lower or not needle_low:
            return None
        for p_num, p_txt_low in self._pages_lower:
            if needle_low in p_txt_low:
                return p_num
        return None


def _find_evidence_in_text(
    value: Any,
    original_text: str,
    pages: Optional[List[Dict[str, Any]]] = None,
    corpus_idx: Optional[_CorpusIndex] = None,
) -> Tuple[Optional[str], Literal["exact", "normalized", "contextual", "none"], Optional[int]]:
    """Traces an extracted field value back to the original document text and page number in O(1) amortized corpus setup."""
    if value is None:
        return None, "none", None
    val_str = str(value).strip()
    if not val_str:
        return None, "none", None

    if not original_text:
        return None, "none", None

    c_idx = corpus_idx if corpus_idx is not None else _CorpusIndex(original_text, pages)
    val_low = val_str.lower()
    page_num = c_idx.lookup_page(val_low)

    # 1. Exact case-insensitive match in original text
    idx = c_idx.orig_lower.find(val_low)
    if idx != -1:
        start = max(0, idx - 25)
        end = min(len(original_text), idx + len(val_str) + 25)
        snippet = original_text[start:end].replace("\n", " ").strip()
        return snippet, "exact", page_num

    # 2. Whitespace/case-normalized match
    norm_orig = c_idx.norm_orig
    norm_val = _WS_RE.sub(" ", val_low)
    idx_norm = norm_orig.find(norm_val)
    if idx_norm != -1:
        start = max(0, idx_norm - 25)
        end = min(len(norm_orig), idx_norm + len(norm_val) + 25)
        return norm_orig[start:end].strip(), "normalized", page_num

    # 2b. URL scheme-less equivalence (e.g. 'https://linkedin.com/in/x' -> 'linkedin.com/in/x' in original_text)
    if _URL_SCHEME_RE.match(val_str):
        bare_url = _URL_SCHEME_RE.sub("", val_str)
        no_www = _URL_WWW_RE.sub("", bare_url)
        for variant in (bare_url, no_www):
            if not variant:
                continue
            var_low = variant.lower()
            v_idx = c_idx.orig_lower.find(var_low)
            if v_idx != -1:
                start = max(0, v_idx - 25)
                end = min(len(original_text), v_idx + len(variant) + 25)
                snippet = original_text[start:end].replace("\n", " ").strip()
                return snippet, "normalized", page_num or c_idx.lookup_page(var_low)

    # 2c. Dash/middot equivalence preserving original line text (e.g. 'Title — Sub' <-> 'Title · Sub')
    dash_val = _norm_dashes_and_ws(val_str)
    if dash_val and len(dash_val) >= 4:
        for orig_clean, orig_dash in c_idx.dash_lines:
            if dash_val in orig_dash:
                return orig_clean[:120], "normalized", page_num or c_idx.lookup_page(orig_clean.lower())

    # 3. Date token numeric anchor check (e.g. '2024-02' matching 'Feb 2024')
    if _YEAR_MONTH_RE.fullmatch(val_str):
        yr = val_str[:4]
        if yr in original_text:
            return yr, "contextual", page_num

    return None, "none", page_num


def build_and_validate_provenance(
    legacy: ResumeOutput,
    original_text: str = "",
    issues: Optional[List[ValidationIssue]] = None,
    pages: Optional[List[Dict[str, Any]]] = None,
    section_confidences: Optional[Dict[str, Optional[float]]] = None,
) -> List[FieldProvenance]:
    """
    Layer 4: Constructs traceable per-field provenance distinguishing Python-extracted,
    OCR-extracted, AI-repaired, and unverified/needs_review fields.
    """
    issues = issues or []
    error_paths = {iss.field_path for iss in issues if iss.severity == "error"}
    warning_paths = {iss.field_path for iss in issues if iss.severity == "warning"}

    # Build AI-repaired field map from metadata.ai_repairs
    ai_repaired_map: Dict[str, Tuple[Optional[str], Optional[float], bool]] = {}
    for repair_rec in legacy.metadata.ai_repairs or []:
        for acc in repair_rec.get("accepted_fields", []):
            e_type = acc.get("entity_type")
            e_idx = acc.get("entity_index")
            f_name = acc.get("field")
            if e_type == "profile":
                path = f"profile.{f_name}"
            else:
                base = "projects" if e_type == "project" else e_type
                path = f"{base}[{e_idx}].{f_name}"
            ai_repaired_map[path] = (
                acc.get("evidence"),
                acc.get("confidence"),
                bool(acc.get("manual_review_required", False)),
            )

    is_ocr_doc = bool(getattr(legacy.metadata, "ocr_applied", False))
    default_method: Literal["python_heuristic", "ocr_tesseract"] = (
        "ocr_tesseract" if is_ocr_doc else "python_heuristic"
    )
    confs = section_confidences or (legacy.metadata.confidence or {})

    records: List[FieldProvenance] = []
    corpus_idx = _CorpusIndex(original_text, pages)

    def _add(
        path: str,
        val: Any,
        section: str,
        base_conf: Optional[float] = None,
        explicit_evidence: Optional[str] = None,
    ) -> None:
        if val is None or (isinstance(val, str) and not val.strip()):
            return
        if path in ai_repaired_map:
            ev_snip, ai_conf, manual_review_req = ai_repaired_map[path]
            ev_snip_low = ev_snip.lower() if ev_snip else ""
            strength = "exact" if (ev_snip_low and corpus_idx.orig_lower and ev_snip_low in corpus_idx.orig_lower) else (
                "contextual" if ev_snip else "none"
            )
            page_num = corpus_idx.lookup_page(ev_snip_low) if ev_snip_low else None
            # Never treat high AI confidence alone as proof without exact/normalized text grounding
            weak_grounding = strength not in ("exact", "normalized") or manual_review_req
            status: Literal["verified", "needs_review", "invalid", "unverified", "ai_repaired"] = (
                "invalid"
                if path in error_paths
                else ("needs_review" if (path in warning_paths or weak_grounding) else "ai_repaired")
            )
            records.append(
                FieldProvenance(
                    field_path=path,
                    value=val,
                    source_section=section,
                    evidence_snippet=ev_snip,
                    page_number=page_num,
                    extraction_method="ai_repair",
                    validation_status=status,
                    extraction_confidence=ai_conf,
                    evidence_strength=strength,
                )
            )
            return

        snip, strength, page_num = _find_evidence_in_text(val, original_text, pages, corpus_idx=corpus_idx)
        if strength == "none" and explicit_evidence:
            ev_clean = str(explicit_evidence).strip()
            ev_clean_low = ev_clean.lower()
            if ev_clean and (
                not original_text
                or ev_clean_low in corpus_idx.orig_lower
                or _WS_RE.sub(" ", ev_clean_low) in corpus_idx.norm_orig
            ):
                snip = ev_clean[:120]
                strength = "contextual"
            elif ev_clean and original_text:
                # Match an individual line from entity source_evidence that exists verbatim in original_text
                for ev_line in ev_clean.splitlines():
                    ln = ev_line.strip()
                    if ln and len(ln) >= 4 and ln.lower() in corpus_idx.orig_lower:
                        snip = ln[:120]
                        strength = "contextual"
                        break
        if path in error_paths:
            status = "invalid"
        elif path in warning_paths:
            status = "needs_review"
        elif original_text and strength in ("exact", "normalized"):
            status = "verified"
        elif original_text and strength == "none":
            status = "needs_review"
        else:
            status = "unverified"

        records.append(
            FieldProvenance(
                field_path=path,
                value=val,
                source_section=section,
                evidence_snippet=snip,
                page_number=page_num,
                extraction_method=default_method,
                validation_status=status,
                extraction_confidence=base_conf,
                evidence_strength=strength,
            )
        )

    prof_conf = confs.get("profile")
    for f_name in ("full_name", "email", "phone", "location", "linkedin_url", "github_url", "portfolio_url"):
        _add(f"profile.{f_name}", getattr(legacy.profile, f_name, None), "profile", prof_conf)

    edu_conf = confs.get("education")
    for idx, edu in enumerate(legacy.education):
        _add(f"education[{idx}].institution", edu.institution, "education", edu_conf, edu.source_evidence)
        _add(f"education[{idx}].degree", edu.degree, "education", edu_conf, edu.source_evidence)
        _add(f"education[{idx}].field_of_study", edu.field_of_study, "education", edu_conf, edu.source_evidence)
        _add(f"education[{idx}].start_date", edu.start_date, "education", edu_conf, edu.source_evidence)
        _add(f"education[{idx}].end_date", edu.end_date, "education", edu_conf, edu.source_evidence)
        _add(f"education[{idx}].grade_or_gpa", edu.grade_or_gpa, "education", edu_conf, edu.source_evidence)

    exp_conf = confs.get("experience")
    for idx, exp in enumerate(legacy.experience):
        _add(f"experience[{idx}].company", exp.company, "experience", exp_conf, exp.source_evidence)
        _add(f"experience[{idx}].role", exp.role, "experience", exp_conf, exp.source_evidence)
        _add(f"experience[{idx}].start_date", exp.start_date, "experience", exp_conf, exp.source_evidence)
        _add(f"experience[{idx}].end_date", exp.end_date, "experience", exp_conf, exp.source_evidence)
        _add(f"experience[{idx}].description", exp.description, "experience", exp_conf, exp.source_evidence)

    proj_conf = confs.get("projects")
    for idx, proj in enumerate(legacy.projects):
        _add(f"projects[{idx}].title", proj.title or proj.name, "projects", proj_conf, proj.source_evidence)
        _add(f"projects[{idx}].role", proj.role, "projects", proj_conf, proj.source_evidence)
        _add(f"projects[{idx}].description", proj.description, "projects", proj_conf, proj.source_evidence)

    skill_conf = confs.get("skills")
    skill_ev_map = legacy.technical_skills.skill_evidence or {}
    for s_idx, skill_name in enumerate(legacy.technical_skills.technologies):
        _add(
            f"technical_skills.technologies[{s_idx}]",
            skill_name,
            "skills",
            skill_conf,
            skill_ev_map.get(skill_name),
        )

    for c_idx, cert in enumerate(legacy.certifications):
        _add(f"certifications[{c_idx}]", cert, "certifications")

    for a_idx, ach in enumerate(legacy.achievements):
        _add(f"achievements[{a_idx}]", ach, "achievements")

    return records


# =========================================================================
# LAYER 4B & TOP-LEVEL ORCHESTRATOR: 5-State Confidence & validate_resume()
# Next -> Returned ValidationReport populates ResumeOutput.metadata & metrics.
# =========================================================================
def _build_field_states_and_confidence(
    legacy: ResumeOutput,
    canonical: Optional[CanonicalResume],
    all_issues: List[ValidationIssue],
    provenance: List[FieldProvenance],
) -> Tuple[Dict[str, FieldState], Dict[str, Any], Dict[str, Any]]:
    """
    Computes 5-state field statuses (VALID, MISSING, INVALID, AMBIGUOUS, NEEDS_REVIEW),
    explainable field & section confidence scores, and the semantic_validation_report.
    """
    error_paths = {iss.field_path for iss in all_issues if iss.severity == "error"}
    warning_paths = {iss.field_path for iss in all_issues if iss.severity == "warning"}
    prov_map = {p.field_path: p for p in provenance}

    field_states: Dict[str, FieldState] = {}
    field_scores: Dict[str, float] = {}
    field_reasons: Dict[str, str] = {}

    def _classify_field(
        path: str,
        val: Any,
        optional: bool = False,
        ambiguous_cond: bool = False,
        ambiguous_reason: str = "",
    ) -> None:
        is_empty = val is None or (isinstance(val, str) and not val.strip())
        if path in error_paths:
            state: FieldState = "INVALID"
            score = 0.15
            reason = "failed field/semantic validation"
        elif is_empty:
            state = "MISSING"
            score = 0.0
            reason = "not present in resume source" + (" (optional)" if optional else "")
        elif ambiguous_cond:
            state = "AMBIGUOUS"
            score = 0.45
            reason = ambiguous_reason or "ambiguous mapping or missing scale"
        elif path in warning_paths or (prov_map.get(path) and prov_map[path].validation_status == "needs_review"):
            state = "NEEDS_REVIEW"
            score = 0.55
            reason = (
                "AI repair lacks exact source verification; flagged for manual review"
                if (prov_map.get(path) and prov_map[path].extraction_method == "ai_repair")
                else "flagged for human review"
            )
        else:
            state = "VALID"
            prov = prov_map.get(path)
            if prov and prov.evidence_strength == "exact":
                score = 1.0
                reason = "verified with exact source evidence"
            elif prov and prov.evidence_strength in ("normalized", "contextual"):
                score = 0.90
                reason = f"verified via {prov.evidence_strength} match"
            else:
                score = 0.85
                reason = "structurally & semantically valid"

        field_states[path] = state
        field_scores[path] = round(score, 2)
        field_reasons[path] = reason

    # 1. Profile fields
    _classify_field("profile.full_name", legacy.profile.full_name, optional=False)
    _classify_field("profile.email", legacy.profile.email, optional=False)
    _classify_field("profile.phone", legacy.profile.phone, optional=False)
    _classify_field("profile.location", legacy.profile.location, optional=True)
    _classify_field("profile.linkedin_url", legacy.profile.linkedin_url, optional=True)
    _classify_field("profile.github_url", legacy.profile.github_url, optional=True)
    _classify_field("profile.portfolio_url", legacy.profile.portfolio_url, optional=True)

    # 2. Education fields
    from src.adapters.legacy_resume_adapter import _parse_grade as _parse_grade_fallback

    can_edus = canonical.education if canonical else []
    for idx, edu in enumerate(legacy.education):
        c_edu = can_edus[idx] if idx < len(can_edus) else None
        grade_parsed = c_edu.grade if (c_edu and c_edu.grade) else _parse_grade_fallback(edu.grade_or_gpa, context=edu.degree or "")
        has_date_err = f"education[{idx}].dates" in error_paths
        is_ambig_grade = bool(
            edu.grade_or_gpa
            and grade_parsed
            and (
                grade_parsed.kind == "other"
                or (grade_parsed.kind in ("cgpa", "sgpa", "gpa") and grade_parsed.scale is None)
            )
        )
        _classify_field(f"education[{idx}].institution", edu.institution, optional=False)
        _classify_field(f"education[{idx}].degree", edu.degree, optional=False)
        _classify_field(f"education[{idx}].field_of_study", edu.field_of_study, optional=True)
        if has_date_err:
            field_states[f"education[{idx}].end_date"] = "INVALID"
            field_scores[f"education[{idx}].end_date"] = 0.15
            field_reasons[f"education[{idx}].end_date"] = "chronological or calendar date error"
        else:
            _classify_field(f"education[{idx}].end_date", edu.end_date, optional=False)
        _classify_field(
            f"education[{idx}].grade_or_gpa",
            edu.grade_or_gpa,
            optional=True,
            ambiguous_cond=is_ambig_grade,
            ambiguous_reason="grade/CGPA lacks explicit scale (e.g. /10 or /4.0)",
        )

    # 3. Experience fields
    for idx, exp in enumerate(legacy.experience):
        has_date_err = f"experience[{idx}].dates" in error_paths
        _classify_field(f"experience[{idx}].company", exp.company, optional=False)
        _classify_field(f"experience[{idx}].role", exp.role, optional=False)
        if has_date_err:
            field_states[f"experience[{idx}].start_date"] = "INVALID"
            field_scores[f"experience[{idx}].start_date"] = 0.15
            field_reasons[f"experience[{idx}].start_date"] = "invalid or inverted date range"
        else:
            _classify_field(f"experience[{idx}].start_date", exp.start_date, optional=True)
            _classify_field(f"experience[{idx}].end_date", exp.end_date, optional=True)
        _classify_field(f"experience[{idx}].description", exp.description, optional=True)

    # 4. Project fields
    for idx, proj in enumerate(legacy.projects):
        _classify_field(f"projects[{idx}].title", proj.title or proj.name, optional=False)
        _classify_field(f"projects[{idx}].description", proj.description, optional=False)
        _classify_field(f"projects[{idx}].role", proj.role, optional=True)
        _classify_field(
            f"projects[{idx}].technologies",
            ", ".join(proj.technologies) if proj.technologies else None,
            optional=True,
        )

    # Compute honest explainable section confidences (never blind 1.0 when defects exist)
    def _section_score(prefix: str, core_fields: List[str], has_items: bool) -> Tuple[float, str]:
        if not has_items:
            return 0.0, "no items extracted"
        sec_paths = [p for p in core_fields if p in field_scores]
        if not sec_paths:
            return 0.0, "no core fields available"
        avg = sum(field_scores[p] for p in sec_paths) / len(sec_paths)
        has_defect = any(field_states[p] in ("INVALID", "AMBIGUOUS", "NEEDS_REVIEW") for p in sec_paths)
        has_missing_core = any(field_states[p] == "MISSING" for p in sec_paths)
        if has_defect or has_missing_core:
            avg = min(avg, 0.92)
        notes = []
        if any(field_states[p] == "INVALID" for p in sec_paths):
            notes.append("contains INVALID fields")
        if any(field_states[p] == "AMBIGUOUS" for p in sec_paths):
            notes.append("contains AMBIGUOUS fields")
        if has_missing_core:
            notes.append("some core fields MISSING")
        return round(avg, 2), (", ".join(notes) if notes else "all core fields verified")

    prof_core = ["profile.full_name", "profile.email", "profile.phone"]
    edu_core = [f"education[{i}].{f}" for i in range(len(legacy.education)) for f in ("institution", "degree", "end_date")]
    exp_core = [f"experience[{i}].{f}" for i in range(len(legacy.experience)) for f in ("company", "role")]
    proj_core = [f"projects[{i}].{f}" for i in range(len(legacy.projects)) for f in ("title", "description")]

    sec_scores: Dict[str, float] = {}
    sec_explanations: Dict[str, str] = {}

    sec_scores["profile"], sec_explanations["profile"] = _section_score("profile", prof_core, True)
    sec_scores["education"], sec_explanations["education"] = _section_score("education", edu_core, bool(legacy.education))
    sec_scores["experience"], sec_explanations["experience"] = _section_score("experience", exp_core, bool(legacy.experience))
    sec_scores["projects"], sec_explanations["projects"] = _section_score("projects", proj_core, bool(legacy.projects))

    # Skills section score
    if legacy.technical_skills.technologies:
        skill_err = any(i.field_path.startswith("technical_skills") and i.severity == "error" for i in all_issues)
        skill_warn = any(i.field_path.startswith("technical_skills") and i.severity == "warning" for i in all_issues)
        sec_scores["skills"] = 0.25 if skill_err else (0.78 if skill_warn else 0.95)
        sec_explanations["skills"] = "aspirational/invalid skill error" if skill_err else (
            "contains duplicate or conceptual warning" if skill_warn else "deduplicated canonical skills"
        )
    else:
        sec_scores["skills"] = 0.0
        sec_explanations["skills"] = "no technical skills extracted"

    # Certifications section score
    if legacy.certifications:
        cert_warn = any(i.field_path.startswith("certifications") for i in all_issues)
        sec_scores["certifications"] = 0.70 if cert_warn else 0.95
        sec_explanations["certifications"] = "contains link/duplicate warning" if cert_warn else "clean certification items"
    else:
        sec_scores["certifications"] = 0.0
        sec_explanations["certifications"] = "no certifications extracted"

    confidence_breakdown = {
        "sections": sec_scores,
        "fields": field_scores,
        "reasons": field_reasons,
        "explanations": sec_explanations,
    }

    # Build semantic_validation_report
    def _check_status(prefix_tuple: Tuple[str, ...]) -> str:
        rel = [i for i in all_issues if i.field_path.startswith(prefix_tuple)]
        if any(i.severity == "error" for i in rel):
            return "failed"
        if rel or any(field_states.get(p) in ("AMBIGUOUS", "NEEDS_REVIEW") for p in field_states if p.startswith(prefix_tuple)):
            return "passed_with_warnings"
        return "passed"

    checks = {
        "profile": _check_status(("profile",)),
        "education": _check_status(("education",)),
        "skills": _check_status(("technical_skills", "skill")),
        "projects": _check_status(("projects",)),
        "experience": _check_status(("experience",)),
        "certifications": _check_status(("certifications",)),
    }
    errors = [i.model_dump() for i in all_issues if i.severity == "error"]
    warnings = [i.model_dump() for i in all_issues if i.severity == "warning"]
    ambiguous_paths = sorted(p for p, st in field_states.items() if st in ("AMBIGUOUS", "NEEDS_REVIEW", "INVALID"))
    unresolved = sorted(set(ambiguous_paths) | {i.field_path for i in all_issues})

    overall_sem_status = "failed" if errors else ("passed_with_warnings" if warnings or any(st in ("AMBIGUOUS", "NEEDS_REVIEW") for st in field_states.values()) else "passed")

    semantic_report = {
        "status": overall_sem_status,
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "unresolved_fields": unresolved,
        "field_states": field_states,
    }

    return field_states, confidence_breakdown, semantic_report


def validate_resume(
    resume_data: Union[ResumeOutput, CanonicalResume, Dict[str, Any]],
    original_text: str = "",
    pages: Optional[List[Dict[str, Any]]] = None,
    section_confidences: Optional[Dict[str, Optional[float]]] = None,
) -> ValidationReport:
    """
    Executes all four validation layers (Structural -> Field -> Semantic -> Provenance)
    plus the 5-state Validation Status System and explainable confidence scoring.
    """
    t0 = time.perf_counter()
    legacy, canonical, struct_issues = validate_structural(resume_data)

    if legacy is None:
        err_dicts = [i.model_dump() for i in struct_issues]
        return ValidationReport(
            is_structurally_valid=False,
            is_valid=False,
            status="invalid",
            issues=struct_issues,
            unresolved_fields=[i.field_path for i in struct_issues],
            provenance=[],
            field_states={"root": "INVALID"},
            confidence_breakdown={"sections": {}, "fields": {}, "explanations": {"root": "structural failure"}},
            semantic_validation_report={
                "status": "failed",
                "checks": {},
                "errors": err_dicts,
                "warnings": [],
                "unresolved_fields": [i.field_path for i in struct_issues],
                "field_states": {"root": "INVALID"},
            },
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
        )

    field_issues = validate_fields(legacy, canonical)
    semantic_issues = validate_semantic(legacy, canonical)
    all_issues = struct_issues + field_issues + semantic_issues

    provenance = build_and_validate_provenance(
        legacy,
        original_text=original_text,
        issues=all_issues,
        pages=pages,
        section_confidences=section_confidences,
    )

    # Anti-hallucination safeguard: high confidence alone never proves correctness for AI-repaired fields
    existing_issue_paths = {iss.field_path for iss in all_issues}
    for prov in provenance:
        if prov.extraction_method == "ai_repair" and prov.validation_status == "needs_review" and prov.field_path not in existing_issue_paths:
            all_issues.append(
                ValidationIssue(
                    layer="provenance",
                    severity="warning",
                    field_path=prov.field_path,
                    message="AI-suggested field lacks exact source verification and requires manual review",
                    value=prov.value,
                )
            )

    field_states, confidence_breakdown, semantic_report = _build_field_states_and_confidence(
        legacy, canonical, all_issues, provenance
    )

    has_errors = any(i.severity == "error" for i in all_issues)
    has_warnings = any(i.severity == "warning" for i in all_issues)

    # Check unresolved OCR pages or unresolved blocks
    unresolved_blocks = getattr(legacy.metadata, "unresolved_blocks", None) or {}
    has_unresolved_ocr = bool(unresolved_blocks.get("ocr"))
    is_scanned_unrecovered = bool(getattr(legacy.metadata, "is_scanned_pdf", False)) and not getattr(legacy.metadata, "ocr_applied", False)

    if has_errors:
        status: Literal["validated", "needs_review", "invalid"] = "invalid"
    elif has_warnings or has_unresolved_ocr or is_scanned_unrecovered:
        status = "needs_review"
    else:
        status = "validated"

    unresolved_fields = sorted({i.field_path for i in all_issues})
    if has_unresolved_ocr:
        unresolved_fields.append("metadata.unresolved_ocr_pages")

    return ValidationReport(
        is_structurally_valid=not any(i.severity == "error" and i.layer == "structural" for i in struct_issues),
        is_valid=not has_errors,
        status=status,
        issues=all_issues,
        unresolved_fields=unresolved_fields,
        provenance=provenance,
        field_states=field_states,
        confidence_breakdown=confidence_breakdown,
        semantic_validation_report=semantic_report,
        latency_ms=round((time.perf_counter() - t0) * 1000, 3),
    )
