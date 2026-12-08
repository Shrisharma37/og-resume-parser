"""
src/ai/repair_planner.py
Identifies low-confidence, missing, placeholder, or contradictory resume fields
and constructs a bounded, audit-ready RepairRequest for targeted AI repair.

Flow Role:
    orchestrator.parse() [HYBRID_ACCURATE]
      -> RepairPlanner.plan_repairs(canonical, raw_full, unresolved_blocks)
      -> RepairRequest (bounded source_context + authorized target fields)
      -> OpenAIRepairClient.repair()
"""

from __future__ import annotations

import re
import uuid
from typing import Any, Dict, List, Literal, Optional, Set
from pydantic import BaseModel, ConfigDict, Field

from src.domain_models import CanonicalResume
from src.parsers.knowledge_base import load_knowledge_base
from src.parsers.skills_constants import CANONICAL_SKILL_MAP, SKILL_TAXONOMY

EntityType = Literal["profile", "education", "experience", "project", "skill"]
RepairReason = Literal[
    "missing",
    "placeholder",
    "low_confidence",
    "contradictory",
    "ambiguous",
    "validation_failed",
]

_PLACEHOLDER_NAMES = {"resume", "curriculum vitae", "cv", "candidate", "name"}
_PLACEHOLDER_COMPANIES = {
    "",
    "unknown company",
    "unknown",
    "n/a",
    "na",
    "not specified",
    "not available",
    "company",
}
_PLACEHOLDER_PROJECTS = {
    "",
    "untitled",
    "untitled project",
    "project",
    "projects",
    "key projects",
    "academic projects",
    "unknown project",
    "unknown role",
    "unknown title",
}

# =========================================================================
# SECTION 1: Location & Explicit Project Role Detection Guards
# Prevents technical skill lists ('PyTorch, Sc') or descriptive bullets from
# triggering spurious repair targets.
# =========================================================================
_KB = load_knowledge_base()
_LOC_KB = _KB.get("profile_rules", {}).get("location_patterns", {})
_US_STATE_CODES: Set[str] = set(_LOC_KB.get("us_state_codes", []))
_IN_STATE_OR_COUNTRY_CODES: Set[str] = {
    "UK", "US", "AE", "MP", "MH", "KA", "TN", "TS", "TG", "AP", "UP", "GJ", "RJ",
    "WB", "PB", "KL", "HR", "BR", "JH", "OD", "CG", "CH", "JK", "HP", "GA",
    "TR", "MZ", "MN", "NL", "SK", "AR", "PY", "LA",
}
_VALID_REGION_CODES: Set[str] = _US_STATE_CODES | _IN_STATE_OR_COUNTRY_CODES
_GLOBAL_PLACE_NAMES: Set[str] = {
    p.lower() for p in _LOC_KB.get("global_place_indicators", [])
    if p.lower() not in {"remote", "hybrid"}
} | {
    "usa", "uk", "uae", "us", "united states", "united kingdom",
    "san francisco", "new york", "seattle", "austin", "california", "texas",
    "madhya pradesh", "maharashtra", "karnataka", "tamil nadu", "telangana",
    "uttar pradesh", "gujarat", "rajasthan", "west bengal", "punjab", "kerala",
    "andhra pradesh",
}
_KNOWN_SKILL_TOKENS: Set[str] = (
    {k.lower() for k in CANONICAL_SKILL_MAP}
    | {v.lower() for v in CANONICAL_SKILL_MAP.values()}
    | {s.lower() for bucket in SKILL_TAXONOMY.values() for s in bucket}
    | {"sc", "dj", "fa", "tf", "np", "pd", "cv", "k8s", "ts", "js", "py", "ui", "ux"}
)
_SKILL_LINE_PREFIX_RE = re.compile(
    r"^(?:skills?|technical\s+skills?|core\s+competencies|languages?|frameworks?|tools?|tech\s+stack|technologies|backend|frontend|databases?|cloud)\s*:?",
    re.IGNORECASE,
)
_LOCATION_PREFIX_RE = re.compile(
    r"\b(?:location|based\s+in|located\s+in|address)\s*[:\-]\s*([A-Za-z][A-Za-z .,'\-]{1,60})",
    re.IGNORECASE,
)
_CITY_CODE_SEGMENT_RE = re.compile(
    r"^([A-Z][a-zA-Z.'-]+(?:\s+[A-Z][a-zA-Z.'-]+){0,2}),\s*([A-Z]{2})(?:\s*,\s*[A-Za-z ]+)?$"
)
_CITY_CODE_SEARCH_RE = re.compile(
    r"\b([A-Z][a-zA-Z.'-]+(?:\s+[A-Z][a-zA-Z.'-]+){0,2}),\s*([A-Z]{2})\b"
)
_CITY_PLACE_SEGMENT_RE = re.compile(
    r"^([A-Z][a-zA-Z.'-]+(?:\s+[A-Z][a-zA-Z.'-]+){0,2}),\s*([A-Za-z][A-Za-z .'-]{1,40})$"
)
_STANDALONE_WORK_MODE_SET: Set[str] = {"remote", "hybrid", "wfh", "work from home", "onsite", "on-site"}
_AMBIGUOUS_SINGLE_WORD_PLACES: Set[str] = {"us", "uk", "la", "go"}


def _is_skill_list_line(line: str) -> bool:
    """Return True if a header line represents a technical skills list rather than contact/location text."""
    stripped = line.strip()
    if not stripped:
        return False
    if _SKILL_LINE_PREFIX_RE.match(stripped):
        return True
    comma_parts = [p.strip() for p in stripped.split(",") if p.strip()]
    if len(comma_parts) >= 2:
        # Clean leading category prefix before colon on the first item
        first = re.sub(r"^[A-Za-z &/]+:\s*", "", comma_parts[0]).strip()
        items = [first] + comma_parts[1:]
        skill_hits = sum(1 for item in items if item.lower() in _KNOWN_SKILL_TOKENS)
        if skill_hits >= 2 or (len(items) == 2 and skill_hits >= 1 and items[1].lower() not in _GLOBAL_PLACE_NAMES):
            return True
    return False


def _has_location_signal(header_sample: str) -> bool:
    """
    Detect genuine location evidence in header text while rejecting skill lists,
    programming abbreviations, URLs, and arbitrary isolated comma phrases.
    """
    if not header_sample or not header_sample.strip():
        return False

    for raw_line in header_sample.splitlines()[:15]:
        line = raw_line.strip()
        if not line or _is_skill_list_line(line):
            continue

        if _LOCATION_PREFIX_RE.search(line):
            return True

        # Strip URLs/emails before inspecting contact segments
        sanitized_line = re.sub(r"https?://\S+|\S+@\S+|(?:linkedin|github)\.com/\S+", " ", line, flags=re.IGNORECASE)

        for seg in re.split(r"[|•·]", sanitized_line):
            seg_clean = seg.strip(" \t,;:-")
            if not seg_clean:
                continue
            seg_low = seg_clean.lower()

            if seg_low in _STANDALONE_WORK_MODE_SET:
                return True

            if seg_low in _GLOBAL_PLACE_NAMES and seg_low not in _AMBIGUOUS_SINGLE_WORD_PLACES:
                return True

            for m_code in _CITY_CODE_SEARCH_RE.finditer(seg_clean):
                city_part, region_code = m_code.group(1).strip(), m_code.group(2).strip()
                city_tokens = {w.lower() for w in city_part.split()}
                if (
                    region_code in _VALID_REGION_CODES
                    and city_part.lower() not in _KNOWN_SKILL_TOKENS
                    and not (city_tokens & {"python", "java", "pytorch", "tensorflow", "react", "docker", "fastapi", "django"})
                ):
                    return True

            m_place = _CITY_PLACE_SEGMENT_RE.match(seg_clean)
            if m_place:
                city_part, place_part = m_place.group(1).strip(), m_place.group(2).strip()
                place_low = place_part.lower()
                if (
                    (place_low in _GLOBAL_PLACE_NAMES or place_part in _VALID_REGION_CODES)
                    and city_part.lower() not in _KNOWN_SKILL_TOKENS
                ):
                    return True

            # Match known multi-letter global places appearing cleanly inside a multi-part contact segment
            for place in _GLOBAL_PLACE_NAMES:
                if len(place) <= 2 or place in _AMBIGUOUS_SINGLE_WORD_PLACES:
                    continue
                if re.search(r"\b" + re.escape(place) + r"\b", seg_low):
                    # Ensure surrounding segment is not dominated by technical skill tokens
                    if not _is_skill_list_line(seg_clean):
                        return True

    return False

_TECH_STACK_SIGNAL_RE = re.compile(
    r"\b(?:technologies|tech\s+stack|tools|stack|environment|built\s+with|using)\b",
    re.IGNORECASE,
)


class RepairTarget(BaseModel):
    model_config = ConfigDict(extra="ignore")

    entity_type: EntityType
    entity_index: Optional[int] = None
    fields: List[str]
    reason: RepairReason
    current_value: Optional[Any] = None
    heuristic_confidence: float = 0.0


class RepairRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    repair_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    targets: List[RepairTarget] = Field(default_factory=list)
    source_context: str
    original_text: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)


_ROLE_MARKER_RE = re.compile(
    r"(?:\b(?:my\s+role|role|position)(?:\s*:\s*|\s+[–—-]\s+)[A-Za-z]|\b(?:worked|served|acted)\s+as\s+(?:a\s+|an\s+|the\s+)?[A-Za-z])",
    re.IGNORECASE,
)
_ROLE_TITLE_PHRASE_RE = re.compile(
    r"\b(?:backend|frontend|front-end|full[\s-]*stack|ml|ai|machine\s+learning|data|software|systems|devops|cloud|mobile|android|ios|web|platform|embedded|security|qa|test|research|project|team|tech|technical|lead|sole|principal|senior|junior|student|associate)?\s*"
    r"(?:developer|engineer|lead|architect|scientist|designer|analyst|manager|intern|researcher|contributor|maintainer|creator|author|owner|coordinator|scrum\s+master)\b",
    re.IGNORECASE,
)
_DESC_BULLET_START_RE = re.compile(
    r"^(?:[•·\-\*▪\u2022]+\s*)?(?:built|developed|designed|implemented|created|engineered|architected|deployed|managed|configured|integrated|automated|wrote|optimized|improved|reduced|increased|analyzed|trained|evaluated|tested|using|used)\b",
    re.IGNORECASE,
)


def _has_explicit_project_role_signal_text(text: str) -> bool:
    """Return True only when project text contains explicit evidence of a distinct role/title."""
    if not text or not text.strip():
        return False
    if _ROLE_MARKER_RE.search(text):
        return True

    # Inspect structured header/delimiter segments or standalone parenthetical tags (never prose bullets)
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or _DESC_BULLET_START_RE.match(line):
            continue
        # Parenthetical role on header line e.g. "SmartBot (ML Engineer)"
        for paren in re.findall(r"\(([^()]{2,50})\)", line):
            if _ROLE_TITLE_PHRASE_RE.search(paren) and not _DESC_BULLET_START_RE.match(paren.strip()):
                return True
        # Delimited header segment e.g. "LedgerFlow | Backend Developer" or "App — Project Lead"
        parts = [p.strip() for p in re.split(r"[|—–]|(?:\s-\s)", line) if p.strip()]
        if len(parts) >= 2:
            for seg in parts[1:]:
                if len(seg.split()) <= 5 and _ROLE_TITLE_PHRASE_RE.search(seg) and not _DESC_BULLET_START_RE.match(seg):
                    return True
    return False


def _has_explicit_project_role_signal(proj: Any, raw_text: str = "") -> bool:
    """Checks project source_evidence (or header lines in raw_text) for an explicit role signal."""
    parts: List[str] = []
    if getattr(proj, "source_evidence", None):
        parts.append(str(proj.source_evidence))
    else:
        if getattr(proj, "title", None):
            parts.append(str(proj.title))
        if raw_text and getattr(proj, "title", None):
            title_low = str(proj.title).strip().lower()
            for idx, ln in enumerate(raw_text.splitlines()):
                if title_low and title_low in ln.lower():
                    parts.extend(raw_text.splitlines()[idx : idx + 4])
                    break
        if getattr(proj, "description", None):
            parts.append(str(proj.description))
    return _has_explicit_project_role_signal_text("\n".join(parts))


def _is_date_inverted(start_date: Optional[str], end_date: Optional[str]) -> bool:
    """Checks whether start_date is strictly greater than end_date chronologically."""
    if not start_date or not end_date:
        return False
    # Normalize common representations like "Present" or "Current"
    if end_date.lower() in ("present", "current", "now"):
        return False
    # Only compare if both are formatted as comparable dates (e.g. YYYY or YYYY-MM)
    s = start_date.strip()
    e = end_date.strip()
    if re.match(r"^\d{4}(?:-\d{2})?$", s) and re.match(r"^\d{4}(?:-\d{2})?$", e):
        return s > e
    return False


# =========================================================================
# SECTION 2: Bounded Context Assembly & Repair Request Planner
# Evaluates Profile -> Education -> Experience -> Projects -> Skills, returning
# None when deterministic extraction is already complete.
# =========================================================================
def _build_source_context(
    raw_text: str,
    relevant_snippets: List[str],
    max_chars: int = 2000,
) -> str:
    """
    Builds bounded context around the targets by collecting relevant text blocks,
    up to 10 surrounding lines, capped at max_chars.
    """
    if not raw_text or not raw_text.strip():
        return "\n".join(relevant_snippets)[:max_chars]

    if len(raw_text) <= max_chars:
        return raw_text

    raw_lines = raw_text.splitlines()
    selected_line_indices: Set[int] = set()

    for snippet in relevant_snippets:
        if not snippet:
            continue
        clean_snip = snippet.strip()[:60]
        for idx, line in enumerate(raw_lines):
            if clean_snip in line:
                # Add up to 5 lines before and 5 lines after (10 surrounding lines)
                start_i = max(0, idx - 5)
                end_i = min(len(raw_lines), idx + 6)
                selected_line_indices.update(range(start_i, end_i))

    if not selected_line_indices:
        # Default to first 30 lines (header, profile, initial experience)
        selected_line_indices = set(range(min(len(raw_lines), 30)))

    ordered_lines = [raw_lines[i] for i in sorted(selected_line_indices)]
    assembled = "\n".join(ordered_lines)

    if len(assembled) > max_chars:
        return assembled[:max_chars]
    return assembled


class RepairPlanner:
    """
    Analyzes a CanonicalResume, unresolved blocks, and source text to produce a targeted RepairRequest.
    """

    @classmethod
    def plan_repairs(
        cls,
        canonical_resume: CanonicalResume,
        raw_text: str = "",
        unresolved_blocks: Optional[Dict[str, Any]] = None,
    ) -> Optional[RepairRequest]:
        """
        Detects damaged, missing, or contradictory fields.
        Returns a RepairRequest if repairs are needed, or None if the resume is already complete.
        """
        targets: List[RepairTarget] = []
        context_snippets: List[str] = []
        unresolved_blocks = unresolved_blocks or {}

        # ---------------------------------------------------------
        # 1. Profile Evaluation
        # ---------------------------------------------------------
        profile = canonical_resume.profile
        contact = profile.contact

        # Rule 1a: Full name missing or rejected
        full_name = (profile.full_name or "").strip()
        if not full_name or full_name.lower() in _PLACEHOLDER_NAMES:
            targets.append(
                RepairTarget(
                    entity_type="profile",
                    fields=["full_name"],
                    reason="missing" if not full_name else "placeholder",
                    current_value=profile.full_name,
                    heuristic_confidence=0.0,
                )
            )

        # Rule 1b: Location missing while genuine location signal exists in header text
        header_sample = "\n".join(raw_text.splitlines()[:15]) if raw_text else ""
        if not contact.location and _has_location_signal(header_sample):
            context_snippets.append(header_sample)
            targets.append(
                RepairTarget(
                    entity_type="profile",
                    fields=["location"],
                    reason="missing",
                    current_value=None,
                    heuristic_confidence=0.0,
                )
            )

        # Rule 1c: Summary missing or under 30 characters
        summary = (profile.summary or "").strip()
        if not summary or len(summary) < 30:
            targets.append(
                RepairTarget(
                    entity_type="profile",
                    fields=["summary"],
                    reason="missing" if not summary else "low_confidence",
                    current_value=profile.summary,
                    heuristic_confidence=0.3 if summary else 0.0,
                )
            )

        # ---------------------------------------------------------
        # 2. Education Evaluation
        # ---------------------------------------------------------
        for idx, edu in enumerate(canonical_resume.education):
            # Rule 2a: Degree present but institution missing
            if edu.degree and not edu.institution:
                context_snippets.append(edu.degree)
                targets.append(
                    RepairTarget(
                        entity_type="education",
                        entity_index=idx,
                        fields=["institution"],
                        reason="missing",
                        current_value=None,
                        heuristic_confidence=0.3,
                    )
                )

            # Rule 2b: Grade unclassified or raw unparsed
            if edu.grade and edu.grade.raw and edu.grade.value is None:
                context_snippets.append(edu.grade.raw)
                targets.append(
                    RepairTarget(
                        entity_type="education",
                        entity_index=idx,
                        fields=["grade"],
                        reason="ambiguous",
                        current_value=edu.grade.raw,
                        heuristic_confidence=0.4,
                    )
                )

        # ---------------------------------------------------------
        # 3. Experience Evaluation
        # ---------------------------------------------------------
        for idx, exp in enumerate(canonical_resume.experience):
            missing_fields: List[str] = []
            comp = (exp.company or "").strip()
            role = (exp.role or "").strip()

            if not comp or comp.lower() in _PLACEHOLDER_COMPANIES:
                missing_fields.append("company")
            if not role:
                missing_fields.append("role")
            if not exp.start_date and not exp.end_date:
                missing_fields.append("dates")
            if not exp.description or len(exp.description.strip()) < 20:
                missing_fields.append("description")

            # Check chronology contradiction
            if _is_date_inverted(exp.start_date, exp.end_date):
                targets.append(
                    RepairTarget(
                        entity_type="experience",
                        entity_index=idx,
                        fields=["start_date", "end_date"],
                        reason="contradictory",
                        current_value={"start_date": exp.start_date, "end_date": exp.end_date},
                        heuristic_confidence=0.4,
                    )
                )

            # Tech stack signal check
            exp_text = f"{role} {comp} {exp.description or ''}"
            if not exp.technologies and _TECH_STACK_SIGNAL_RE.search(exp_text):
                missing_fields.append("technologies")

            if missing_fields:
                context_snippets.append(exp_text)
                targets.append(
                    RepairTarget(
                        entity_type="experience",
                        entity_index=idx,
                        fields=missing_fields,
                        reason="missing" if any(f in ("company", "role") for f in missing_fields) else "low_confidence",
                        current_value={"company": exp.company, "role": exp.role},
                        heuristic_confidence=exp.confidence or 0.35,
                    )
                )

        # Unresolved experience blocks from deterministic parsing
        unresolved_exps = unresolved_blocks.get("experience", [])
        for u_idx, u_exp in enumerate(unresolved_exps):
            raw_lines = u_exp.get("raw_lines", [])
            snippet = "\n".join(raw_lines)
            context_snippets.append(snippet)
            targets.append(
                RepairTarget(
                    entity_type="experience",
                    entity_index=len(canonical_resume.experience) + u_idx,
                    fields=["company", "role", "description", "start_date", "end_date"],
                    reason="validation_failed",
                    current_value=snippet,
                    heuristic_confidence=u_exp.get("confidence", 0.2),
                )
            )

        # ---------------------------------------------------------
        # 4. Project Evaluation
        # ---------------------------------------------------------
        for idx, proj in enumerate(canonical_resume.projects):
            missing_fields: List[str] = []
            title = (proj.title or "").strip()

            if not title or title.lower() in _PLACEHOLDER_PROJECTS:
                missing_fields.append("title")
            if not proj.role and _has_explicit_project_role_signal(proj, raw_text):
                missing_fields.append("role")
            if not proj.description or len(proj.description.strip()) < 15:
                missing_fields.append("description")

            proj_text = f"{title} {proj.description or ''}"
            if not proj.technologies and _TECH_STACK_SIGNAL_RE.search(proj_text):
                missing_fields.append("technologies")

            if missing_fields:
                context_snippets.append(proj_text)
                targets.append(
                    RepairTarget(
                        entity_type="project",
                        entity_index=idx,
                        fields=missing_fields,
                        reason="missing" if "title" in missing_fields else "low_confidence",
                        current_value={
                            "title": proj.title,
                            "role": proj.role,
                            "existing_description": proj.description,
                        },
                        heuristic_confidence=proj.confidence or 0.35,
                    )
                )

        # Unresolved project blocks
        unresolved_projs = unresolved_blocks.get("projects", [])
        for u_idx, u_proj in enumerate(unresolved_projs):
            raw_lines = u_proj.get("raw_lines", [])
            snippet = "\n".join(raw_lines)
            context_snippets.append(snippet)
            unresolved_fields = ["title", "description", "technologies"]
            if _has_explicit_project_role_signal_text(snippet):
                unresolved_fields.insert(1, "role")
            targets.append(
                RepairTarget(
                    entity_type="project",
                    entity_index=len(canonical_resume.projects) + u_idx,
                    fields=unresolved_fields,
                    reason="validation_failed",
                    current_value=snippet,
                    heuristic_confidence=u_proj.get("confidence", 0.2),
                )
            )

        # ---------------------------------------------------------
        # 5. Low-Confidence Skills Evaluation
        # ---------------------------------------------------------
        low_conf_skills = unresolved_blocks.get("skills", [])
        for sk_dict in low_conf_skills:
            c_name = sk_dict.get("canonical_name", "")
            ev_list = sk_dict.get("evidence", [])
            ev_text = ev_list[0].get("text", "") if ev_list else c_name
            context_snippets.append(ev_text)
            targets.append(
                RepairTarget(
                    entity_type="skill",
                    fields=["canonical_name", "confidence"],
                    reason="low_confidence",
                    current_value=c_name,
                    heuristic_confidence=sk_dict.get("confidence", 0.2),
                )
            )

        # ---------------------------------------------------------
        # 6. Negative rule: Do NOT trigger repair solely on empty collections
        # ---------------------------------------------------------
        if not targets:
            return None

        # Build bounded source context
        bounded_context = _build_source_context(
            raw_text=raw_text,
            relevant_snippets=context_snippets,
            max_chars=2000,
        )

        return RepairRequest(
            targets=targets,
            source_context=bounded_context,
            original_text=raw_text or bounded_context,
            metadata={
                "target_count": len(targets),
                "unresolved_experience_count": len(unresolved_exps),
                "unresolved_project_count": len(unresolved_projs),
                "low_confidence_skill_count": len(low_conf_skills),
            },
        )
