"""
src/parsers/experience_parser.py
High-performance deterministic parser for work experience sections.
Supports anchor-based segmentation, bullet continuation merging, precedence-based
experience_type classification, per-experience technology extraction, and deduplication.
Eliminates 'Unknown Company' placeholder fallbacks in favor of auditable candidates.

Flow Role:
    orchestrator.parse() [Step 3] -> parse_experience_candidates(exp_text / vol_text)
      -> 1. Segment roles, companies, date spans & bullet highlights
      -> 2. Run extract_skills_with_evidence(source_section="experience") per block
      -> 3. Split into (accepted WorkExperience items, unresolved_blocks for RepairPlanner)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
from pydantic import BaseModel, Field

from src.parsers.date_parser import extract_date_range, normalize_iso_date
from src.parsers.knowledge_base import load_knowledge_base
from src.parsers.skills_parser import (
    ASPIRATIONAL_PATTERNS,
    NEGATIVE_PATTERNS,
    extract_skills_with_evidence,
)

# =========================================================================
# SECTION 1: Knowledge Base Role/Org Rules & Precedence Config
# =========================================================================
_KB = load_knowledge_base()
_EXP_KB = _KB.get("experience_rules", {})

COMMON_ROLE_KEYWORDS: Set[str] = {k.lower() for k in _EXP_KB.get("role_keywords", [])} | {
    "insider", "ambassador", "fellow", "evangelist", "advocate", "contributor", "mentor",
}
ORG_INDICATORS: Set[str] = {k.lower() for k in _EXP_KB.get("org_indicators", [])}
_EXP_TYPE_RULES: Dict[str, List[str]] = _EXP_KB.get("experience_type_keywords", {})

BULLET_RE = re.compile(r"^\s*([•·\-\*▪\u2022\u2013\u2014]|\(cid:\d+\)|\d+[\.\)])\s*")
_TECH_LINE_RE = re.compile(
    r"^(?:tech(?:nologies)?(?:\s+used)?|tech\s+stack|tools(?:\s+used)?|stack|environment)\s*[:\-–|]\s*(.+)$",
    re.IGNORECASE,
)

# Classification precedence per knowledge base specification
_EXP_TYPE_PRECEDENCE = [
    "virtual_internship",
    "internship",
    "volunteer",
    "freelance",
    "contract",
    "part_time",
    "full_time",
]

_GENERIC_COMPANY_NAMES = {
    "unknown company",
    "unknown",
    "company",
    "work experience",
    "experience",
    "professional experience",
    "employment",
    "achievements",
    "accomplishments",
    "awards",
    "projects",
    "education",
    "certifications",
    "skills",
}


@dataclass
class ExperienceCandidate:
    """Internal candidate representation holding source spans and unresolved fragments."""
    raw_lines: List[str] = field(default_factory=list)
    title: Optional[str] = None
    company: Optional[str] = None
    location: Optional[str] = None
    experience_type: str = "full_time"
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    is_current: bool = False
    highlights: List[str] = field(default_factory=list)
    technologies: List[str] = field(default_factory=list)
    confidence: float = 0.0
    source_spans: List[Tuple[int, int]] = field(default_factory=list)


class WorkExperience(BaseModel):
    title: Optional[str] = None
    company: Optional[str] = None
    organization: Optional[str] = None
    location: Optional[str] = None
    experience_type: str = "full_time"
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    is_current: bool = False
    highlights: List[str] = Field(default_factory=list)
    responsibilities: List[str] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)
    technologies: List[str] = Field(default_factory=list)
    confidence: float = 0.0
    raw_lines: List[str] = Field(default_factory=list)
    technology_evidence: Dict[str, List[Dict[str, Any]]] = Field(default_factory=dict)
    low_confidence_technologies: List[Dict[str, Any]] = Field(default_factory=list)


def _clean_token(text: str) -> str:
    return text.strip().strip(",|-/:")


def _is_probable_role(candidate: str) -> bool:
    tokens = set(re.findall(r"\b[a-zA-Z]+\b", candidate.lower()))
    return bool(tokens & COMMON_ROLE_KEYWORDS)


def _is_probable_company(candidate: str) -> bool:
    tokens = set(re.findall(r"\b[a-zA-Z]+\b", candidate.lower()))
    return bool(tokens & ORG_INDICATORS)


def _split_compound_header(line: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Disambiguates single-line headers like 'Senior Engineer | Google | Mountain View, CA'."""
    delimiters = [" | ", " - ", " – ", " — ", " // ", " at "]
    parts = None
    split_on_comma = False

    for d in delimiters:
        if d in line:
            parts = [p.strip() for p in line.split(d) if p.strip()]
            break

    if not parts:
        parts = [p.strip() for p in line.split(",") if p.strip()]
        split_on_comma = len(parts) > 1

    if not parts:
        return None, None, None

    role, company, loc = None, None, None

    if len(parts) == 1:
        text = parts[0]
        if _is_probable_role(text):
            role = text
        elif len(text.split()) <= 5 and not text.endswith("."):
            company = text
    elif len(parts) == 2:
        p0, p1 = parts[0], parts[1]
        p1_is_org_loc = bool(re.search(r",\s*(?:India|USA|US|UK|Canada|Germany|Singapore|Remote)\b", p1, re.IGNORECASE))
        if split_on_comma and not _is_probable_role(p0) and not _is_probable_role(p1):
            # Organization name with comma (e.g., "Acmegrade × Mood Indigo, IIT Bombay")
            if len(line.split()) <= 7 and not line.endswith("."):
                company = line.strip()
        elif (_is_probable_role(p0) or p1_is_org_loc) and not _is_probable_role(p1):
            role, company = p0, p1
        elif _is_probable_company(p0) or not _is_probable_role(p0):
            company, role = p0, p1
        else:
            role, company = p0, p1
    else:
        p0, p1, p2 = parts[0], parts[1], parts[2]
        if _is_probable_role(p0):
            role = p0
            company = p1
        else:
            company = p0
            role = p1
        loc = p2

    return role, company, loc


def _classify_experience_type(
    section_hint: Optional[str],
    title: Optional[str],
    company: Optional[str],
    highlights: List[str],
) -> str:
    """Classify experience_type using section hint, role title, and text signals."""
    candidates = [
        section_hint or "",
        title or "",
        company or "",
        " ".join(highlights[:2]),
    ]
    combined = " ".join(candidates).lower()

    for exp_type in _EXP_TYPE_PRECEDENCE:
        for kw in _EXP_TYPE_RULES.get(exp_type, ()):
            if re.search(rf"\b{re.escape(kw.lower())}\b", combined):
                return exp_type

    return "full_time"


_EXP_NON_TOOL_CONCEPTS: Set[str] = {
    "user experience",
    "ui/ux",
    "artificial intelligence",
    "machine learning",
    "deep learning",
    "natural language processing",
    "computer vision",
    "retrieval-augmented generation",
    "generative ai",
    "prompt engineering",
    "reinforcement learning",
    "scalability",
    "problem solving",
    "security",
    "performance",
}


def _is_blocked_exp_skill(text: str) -> bool:
    return bool(
        any(p.search(text) for p in NEGATIVE_PATTERNS)
        or any(p.search(text) for p in ASPIRATIONAL_PATTERNS)
    )


def _extract_experience_technologies(rec: WorkExperience) -> List[str]:
    """
    Extract canonical technologies and grounded semantic capabilities scoped strictly
    to this work experience record using extract_skills_with_evidence(source_section='experience').
    Applies the same negative/aspirational and non-tool guards as project extraction.
    """
    raw_text = "\n".join(rec.raw_lines) if rec.raw_lines else "\n".join(rec.highlights)
    found: List[str] = []
    seen: Set[str] = set()
    ev_map: Dict[str, List[Dict[str, Any]]] = {}
    low_conf_list: List[Dict[str, Any]] = []
    low_seen: Set[str] = set()

    for t in rec.technologies:
        clean = t.strip()
        low = clean.lower()
        if not clean or low in seen:
            continue
        if low in _EXP_NON_TOOL_CONCEPTS or _is_blocked_exp_skill(clean):
            if low not in low_seen:
                low_seen.add(low)
                low_conf_list.append({
                    "canonical_name": clean,
                    "confidence": 0.20,
                    "match_type": "unsupported",
                    "reason": "non_tool_or_negative_explicit_entry",
                    "evidence": [{"text": clean, "source_section": "experience", "match_type": "unsupported"}],
                })
            continue
        ev_line = next((hl.strip() for hl in rec.highlights if low in hl.lower()), None)
        if not ev_line:
            non_title = rec.raw_lines[1:] if len(rec.raw_lines) > 1 else [ln for ln in rec.raw_lines if _TECH_LINE_RE.search(ln)]
            ev_line = next((ln.strip() for ln in non_title if low in ln.lower()), clean)
        if _is_blocked_exp_skill(ev_line):
            if low not in low_seen:
                low_seen.add(low)
                low_conf_list.append({
                    "canonical_name": clean,
                    "confidence": 0.20,
                    "match_type": "unsupported",
                    "reason": "negative_or_aspirational_context",
                    "evidence": [{"text": ev_line, "source_section": "experience", "match_type": "unsupported"}],
                })
            continue
        seen.add(low)
        found.append(clean)
        ev_map.setdefault(clean, []).append({
            "text": ev_line,
            "source_section": "experience",
            "match_type": "explicit",
            "confidence": 0.85,
        })

    body_text = "\n".join(h for h in rec.highlights if h and h.strip())
    if body_text.strip():
        accepted, low_conf = extract_skills_with_evidence(
            body_text,
            source_section="experience",
            raw_full_text=raw_text or body_text,
            enable_semantic=True,
        )
        for sk in accepted:
            c_name = sk.canonical_name
            low_name = c_name.lower()
            if low_name in _EXP_NON_TOOL_CONCEPTS:
                continue
            ev_dicts = [
                {
                    "text": e.text,
                    "source_section": e.source_section or "experience",
                    "match_type": e.match_type,
                    "confidence": sk.confidence,
                    "start": e.start,
                    "end": e.end,
                }
                for e in sk.evidence
            ]
            if low_name not in seen:
                seen.add(low_name)
                found.append(c_name)
                ev_map[c_name] = ev_dicts
            else:
                existing_key = next((k for k in ev_map if k.lower() == low_name), c_name)
                existing_evs = ev_map.setdefault(existing_key, [])
                for ed in ev_dicts:
                    if not any(
                        x.get("text") == ed["text"] and x.get("match_type") == ed["match_type"]
                        for x in existing_evs
                    ):
                        existing_evs.append(ed)

        for low_sk in low_conf:
            lk = low_sk.canonical_name.lower()
            if lk not in seen and lk not in low_seen:
                low_seen.add(lk)
                low_conf_list.append({
                    "canonical_name": low_sk.canonical_name,
                    "confidence": low_sk.confidence,
                    "match_type": "unsupported",
                    "reason": "aspirational_negative_or_low_confidence",
                    "evidence": [e.model_dump() for e in low_sk.evidence],
                })

    rec.technology_evidence = ev_map
    rec.low_confidence_technologies = low_conf_list
    return found


def _compute_experience_confidence(
    title: Optional[str],
    company: Optional[str],
    start_date: Optional[str],
    end_date: Optional[str],
    highlights: List[str],
) -> float:
    """
    Computes confidence score for an extracted experience candidate:
    - 0.35 for valid title/role
    - 0.35 for valid company
    - 0.20 for dates
    - 0.10 for highlights/description
    Clamped between 0.0 and 1.0.
    """
    score = 0.0
    if title and len(title.strip()) >= 2:
        score += 0.35
    if company and company.strip().lower() not in _GENERIC_COMPANY_NAMES:
        score += 0.35
    if start_date or end_date:
        score += 0.20
    if highlights:
        score += 0.10
    return max(0.0, min(1.0, round(score, 2)))


def _is_bullet_continuation(
    line: str,
    last_was_bullet: bool,
    has_highlights: bool,
) -> bool:
    """Detects whether an unbulleted line is a wrapped continuation of the preceding bullet."""
    if not (last_was_bullet and has_highlights):
        return False
    # If line contains an explicit date range, it starts a new entry, not a continuation
    if extract_date_range(line):
        return False
    # If line is a probable role or compound header, it is a new entry
    r, c, _ = _split_compound_header(line)
    if r and _is_probable_role(r):
        return False
    # Continuation triggers:
    # 1. Starts with lowercase letter
    if line[0].islower():
        return True
    # 2. Starts with continuation punctuation
    if line[0] in {",", ";", ")", "]", "}", "-", "—", "–", "/"}:
        return True
    # 3. Short line or continuation fragment without role/company indicators
    if len(line.split()) <= 8 and not _is_probable_role(line) and not _is_probable_company(line):
        return True
    return False


def _deduplicate_records(records: List[WorkExperience]) -> List[WorkExperience]:
    """Deduplicate identical or near-duplicate experience entries."""
    unique: List[WorkExperience] = []
    seen_keys: Dict[Tuple[str, str, str, str], int] = {}

    for rec in records:
        key = (
            (rec.company or "").strip().lower(),
            (rec.title or "").strip().lower(),
            (rec.start_date or "").strip().lower(),
            (rec.end_date or "").strip().lower(),
        )
        if any(key[:2]) and key in seen_keys:
            existing = unique[seen_keys[key]]
            existing_set = set(existing.highlights)
            for h in rec.highlights:
                if h not in existing_set:
                    existing.highlights.append(h)
                    existing_set.add(h)
            existing_techs = {t.lower() for t in existing.technologies}
            for t in rec.technologies:
                if t.lower() not in existing_techs:
                    existing.technologies.append(t)
                    existing_techs.add(t.lower())
        else:
            seen_keys[key] = len(unique)
            unique.append(rec)

    return unique


# =========================================================================
# SECTION 2: Anchor-Based Segmentation & Candidate Resolution Entrypoint
# Next -> Returns (accepted_experiences, unresolved_blocks) to orchestrator Step 3/4.
# =========================================================================
def parse_experience_candidates(
    raw_text: str, section_hint: Optional[str] = None
) -> Tuple[List[WorkExperience], List[Dict[str, Any]]]:
    """
    Parses experience text into accepted structured records and unresolved candidate blocks.
    Returns:
        (accepted_experiences, unresolved_blocks)
    """
    if not raw_text or not raw_text.strip():
        return [], []

    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    raw_candidates: List[ExperienceCandidate] = []
    current_candidate: Optional[ExperienceCandidate] = None
    last_was_bullet = False

    i = 0
    while i < len(lines):
        line = lines[i]
        is_bullet = bool(BULLET_RE.match(line))
        clean_text = BULLET_RE.sub("", line).strip()
        date_range = None if is_bullet else extract_date_range(line)

        if date_range:
            start_value = normalize_iso_date(date_range.get("start_date"))
            end_value = normalize_iso_date(date_range.get("end_date"))
            is_current = bool(date_range.get("is_current", False))

            if current_candidate and (current_candidate.title or current_candidate.company or current_candidate.highlights):
                if current_candidate.start_date is None and (current_candidate.title is not None or current_candidate.company is not None) and not current_candidate.highlights:
                    current_candidate.start_date = start_value
                    current_candidate.end_date = end_value
                    current_candidate.is_current = is_current
                    current_candidate.raw_lines.append(line)
                else:
                    raw_candidates.append(current_candidate)
                    current_candidate = ExperienceCandidate(
                        raw_lines=[line],
                        start_date=start_value,
                        end_date=end_value,
                        is_current=is_current,
                    )
            else:
                if current_candidate is None:
                    current_candidate = ExperienceCandidate()
                current_candidate.raw_lines.append(line)
                current_candidate.start_date = start_value
                current_candidate.end_date = end_value
                current_candidate.is_current = is_current

            raw_match = date_range.get("raw_match", "")
            clean_anchor = re.sub(re.escape(raw_match), "", line, flags=re.IGNORECASE).strip() if raw_match else line
            clean_anchor = re.sub(r"\(\s*\)|\[\s*\]", "", clean_anchor).strip()
            clean_anchor = _clean_token(clean_anchor)
            if clean_anchor:
                r, c, loc = _split_compound_header(clean_anchor)
                if r and not current_candidate.title:
                    current_candidate.title = r
                if c and not current_candidate.company and c.lower() not in _GENERIC_COMPANY_NAMES:
                    current_candidate.company = c
                if loc and not current_candidate.location:
                    current_candidate.location = loc

            last_was_bullet = False
            i += 1
            continue

        # Explicit Tech Stack / Technologies Used line inside an experience block
        tech_line_match = _TECH_LINE_RE.match(clean_text)
        if tech_line_match and current_candidate:
            raw_techs = tech_line_match.group(1)
            for t in re.split(r"[,|/•]", raw_techs):
                t_clean = t.strip()
                if t_clean and t_clean.lower() not in {x.lower() for x in current_candidate.technologies}:
                    current_candidate.technologies.append(t_clean)
            current_candidate.raw_lines.append(line)
            last_was_bullet = False
            i += 1
            continue

        if is_bullet:
            if not current_candidate:
                current_candidate = ExperienceCandidate()
            current_candidate.raw_lines.append(line)
            current_candidate.highlights.append(clean_text)
            last_was_bullet = True
            i += 1
            continue

        # Lookahead: Check if this line starts a new candidate entry
        has_compound_delim = any(d in line for d in [" | ", " - ", " – ", " — ", " // ", " at "])
        is_new_header_after_bullets = (
            current_candidate is not None
            and bool(current_candidate.highlights)
            and not _is_bullet_continuation(line, last_was_bullet, bool(current_candidate.highlights))
            and (
                (has_compound_delim and len(line.split()) <= 12)
                or (
                    not line.endswith(".")
                    and len(line.split()) <= 6
                    and (_is_probable_role(line) or _is_probable_company(line) or line.istitle())
                )
            )
        )
        if (
            current_candidate
            and (
                (
                    current_candidate.title
                    and (current_candidate.company or current_candidate.start_date or current_candidate.highlights)
                    and _is_probable_role(line)
                    and len(line.split()) <= 8
                )
                or is_new_header_after_bullets
            )
        ):
            raw_candidates.append(current_candidate)
            current_candidate = None
            last_was_bullet = False

        if not current_candidate:
            current_candidate = ExperienceCandidate()

        current_candidate.raw_lines.append(line)

        if not current_candidate.title or not current_candidate.company:
            has_delimiter = any(d in line for d in [" | ", " - ", " – ", " — ", " // ", " at "])
            if (has_delimiter and len(line.split()) <= 15) or (len(line.split()) <= 8 and not line.endswith(".")):
                r, c, loc = _split_compound_header(line)
                if r and not current_candidate.title:
                    current_candidate.title = r
                if c and not current_candidate.company and c.lower() not in _GENERIC_COMPANY_NAMES:
                    current_candidate.company = c
                if loc and not current_candidate.location:
                    current_candidate.location = loc
                last_was_bullet = False
            else:
                current_candidate.highlights.append(line)
                last_was_bullet = True
        else:
            # Check for wrapped bullet continuation
            if _is_bullet_continuation(line, last_was_bullet, bool(current_candidate.highlights)):
                current_candidate.highlights[-1] = f"{current_candidate.highlights[-1]} {line}"
            else:
                current_candidate.highlights.append(line)
                last_was_bullet = True

        i += 1

    if current_candidate and (current_candidate.title or current_candidate.company or current_candidate.highlights):
        raw_candidates.append(current_candidate)

    accepted: List[WorkExperience] = []
    unresolved: List[Dict[str, Any]] = []

    for cand in raw_candidates:
        cand.confidence = _compute_experience_confidence(
            title=cand.title,
            company=cand.company,
            start_date=cand.start_date,
            end_date=cand.end_date,
            highlights=cand.highlights,
        )

        # Discard or unresolve entries lacking both title and company, or below confidence threshold
        if (not cand.title and not cand.company) or cand.confidence < 0.35:
            unresolved.append({
                "raw_lines": cand.raw_lines,
                "confidence": cand.confidence,
                "reason": "insufficient_role_or_company",
                "extracted": {
                    "title": cand.title,
                    "company": cand.company,
                    "dates": (cand.start_date, cand.end_date),
                    "highlights_count": len(cand.highlights),
                },
            })
            continue

        clean_company = cand.company if (cand.company and cand.company.lower() not in _GENERIC_COMPANY_NAMES) else None
        exp_achievements = [
            h for h in cand.highlights
            if re.search(
                r"(?:\b(?:award|recognition|gold|runner[\-\s]?up|winner|top\s+\d+|shortlisted|percentile|rank(?:ed)?)\b|"
                r"\b(?:reduced|improved|increased|boosted|saved|completed)\b[^.]*?\d+(?:\.\d+)?\s*(?:%|x|\+))",
                h,
                re.IGNORECASE,
            )
        ]
        work_rec = WorkExperience(
            title=cand.title,
            company=clean_company,
            organization=clean_company,
            location=cand.location,
            start_date=cand.start_date,
            end_date=cand.end_date,
            is_current=cand.is_current,
            highlights=cand.highlights,
            responsibilities=list(cand.highlights),
            achievements=exp_achievements,
            technologies=cand.technologies,
            confidence=cand.confidence,
            raw_lines=cand.raw_lines,
        )
        work_rec.experience_type = _classify_experience_type(
            section_hint, work_rec.title, work_rec.company, work_rec.highlights
        )
        work_rec.technologies = _extract_experience_technologies(work_rec)
        accepted.append(work_rec)

    deduped = _deduplicate_records(accepted)
    return deduped, unresolved


def parse_experience(
    raw_text: str, section_hint: Optional[str] = None
) -> List[WorkExperience]:
    """
    Public backward-compatible interface: returns list of accepted WorkExperience records.
    """
    accepted, _ = parse_experience_candidates(raw_text, section_hint=section_hint)
    return accepted
