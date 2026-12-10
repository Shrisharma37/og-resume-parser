"""
src/parsers/projects_parser.py
High-performance deterministic parser for technical projects.
Supports wrapped description merging, role & demo/repo link extraction,
rejection of generic placeholder titles ('Untitled Project', 'Projects', etc.),
and per-project technology extraction without polluting global skills.

Flow Role:
    orchestrator.parse() [Step 3] -> parse_projects_candidates(proj_text)
      -> 1. Group project headers, links, Tech Stack prefixes & wrapped bullets
      -> 2. Enrich per-project technologies via _enrich_project_technologies()
      -> 3. Emit (accepted Project items, unresolved_blocks for RepairPlanner)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.parsers.date_parser import extract_date_range, normalize_iso_date
from src.parsers.knowledge_base import load_knowledge_base
from src.parsers.section_mapper import _match_section_header
from src.parsers.skills_parser import (
    ASPIRATIONAL_PATTERNS,
    NEGATIVE_PATTERNS,
    extract_skills,
    extract_skills_with_evidence,
)

# =========================================================================
# SECTION 1: Project Knowledge Base Rules, Generic Title Guards & Models
# =========================================================================
_KB = load_knowledge_base()
_PROJ_KB = _KB.get("project_rules", {})
_PROFILE_EXCLUDED_URLS = [
    re.compile(pat, re.IGNORECASE)
    for pat in _KB.get("profile_rules", {}).get("social_and_portfolio_rules", {}).get("excluded_url_patterns", [])
]

_TECH_PREFIXES = sorted(_PROJ_KB.get("tech_stack_prefixes", []), key=len, reverse=True)
TECH_DELIM_RE = re.compile(
    r"(?:" + "|".join(re.escape(p) for p in _TECH_PREFIXES) + r")\s*[:\-–|]\s*(.+)",
    re.IGNORECASE,
)

_ROLE_LINE_RE = re.compile(r"^(?:my\s+role|role)\s*[:\-]\s*(.+)$", re.IGNORECASE)
_ROLE_KEYWORDS: List[str] = sorted(_PROJ_KB.get("project_role_keywords", []), key=len, reverse=True)
_ROLE_KEYWORD_RE = (
    re.compile(r"\b(" + "|".join(re.escape(k) for k in _ROLE_KEYWORDS) + r")\b", re.IGNORECASE)
    if _ROLE_KEYWORDS
    else None
)

_LINK_DOMAINS = tuple(d.lower() for d in _PROJ_KB.get("project_link_domains", []))
_URL_RE = re.compile(r"https?://[^\s,;)\]>\"']+", re.IGNORECASE)

BULLET_RE = re.compile(r"^\s*([•·\-\*▪\u2022\u2013\u2014]|\(cid:\d+\)|\d+[\.\)])\s*")

_GENERIC_TITLES: Set[str] = {
    "untitled project",
    "untitled",
    "project",
    "projects",
    "key projects",
    "key initiatives",
    "academic projects",
    "personal projects",
    "selected projects",
    "course projects",
    "major project",
    "minor project",
    "github",
    "live demo",
    "repo",
    "repository",
    "url",
    "link",
}


@dataclass
class ProjectCandidate:
    """Internal candidate representation holding source spans and unresolved fragments."""
    raw_lines: List[str] = field(default_factory=list)
    name: Optional[str] = None
    subtitle: Optional[str] = None
    role: Optional[str] = None
    description: Optional[str] = None
    technologies: List[str] = field(default_factory=list)
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    highlights: List[str] = field(default_factory=list)
    link: Optional[str] = None
    confidence: float = 0.0
    source_spans: List[Tuple[int, int]] = field(default_factory=list)


class Project(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: Optional[str] = None
    title: Optional[str] = None
    subtitle: Optional[str] = None
    role: Optional[str] = None
    description: Optional[str] = None
    problem_statement: Optional[str] = None
    technologies: List[str] = Field(default_factory=list)
    features: List[str] = Field(default_factory=list)
    implementation_details: List[str] = Field(default_factory=list)
    contributions: List[str] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    highlights: List[str] = Field(default_factory=list)
    link: Optional[str] = None
    confidence: float = 0.0
    raw_lines: List[str] = Field(default_factory=list)
    technology_evidence: Dict[str, List[Dict[str, Any]]] = Field(default_factory=dict)
    low_confidence_technologies: List[Dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def sync_name_and_title(cls, data: Any) -> Any:
        if isinstance(data, dict):
            val = data.get("name") or data.get("title")
            if val and val.strip().lower() in _GENERIC_TITLES:
                val = None
            data["name"] = val
            data["title"] = val
        return data


def _is_valid_project_url(url: str) -> bool:
    return not any(pat.search(url) for pat in _PROFILE_EXCLUDED_URLS)


def _extract_project_link(text: str) -> Optional[str]:
    urls = _URL_RE.findall(text or "")
    for url in urls:
        clean = url.rstrip(".,;:!?)>\"'")
        if not _is_valid_project_url(clean):
            continue
        lower = clean.lower()
        if any(dom in lower for dom in _LINK_DOMAINS):
            return clean
    for url in urls:
        clean = url.rstrip(".,;:!?)>\"'")
        if _is_valid_project_url(clean):
            return clean
    return None


_NON_TOOL_CONCEPTS: Set[str] = {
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


def _is_blocked_skill_phrase(text: str) -> bool:
    """Checks whether an explicit skill token actually contains negative or aspirational framing."""
    return bool(
        any(p.search(text) for p in NEGATIVE_PATTERNS)
        or any(p.search(text) for p in ASPIRATIONAL_PATTERNS)
    )


def _find_line_evidence(token: str, raw_lines: List[str], highlights: List[str], fallback: str) -> str:
    """Finds supporting line evidence from body/highlight/tech lines rather than the project title alone."""
    tok_low = token.strip().lower()
    for hl in highlights:
        if tok_low and tok_low in hl.lower():
            return hl.strip()
    non_title_lines = raw_lines[1:] if len(raw_lines) > 1 else [
        ln for ln in raw_lines if "|" in ln or TECH_DELIM_RE.search(ln)
    ]
    for ln in non_title_lines:
        if tok_low and tok_low in ln.lower():
            return ln.strip()
    return fallback


# =========================================================================
# SECTION 2: Per-Project Evidence-Grounded Technology Enrichment
# Runs extract_skills_with_evidence(source_section="projects") scoped strictly
# to this project (never leaks into global technical_skills).
# =========================================================================
def _enrich_project_technologies(proj: Project) -> List[str]:
    """
    Extracts and validates project-scoped skills using extract_skills_with_evidence(source_section='projects').
    - Preserves per-skill SkillEvidence (explicit, alias, semantic) and confidence.
    - Deduplicates project skills while retaining multiple supporting evidence references.
    - Rejects negative/aspirational skills and enforces a title-only guard so skills mentioned
      solely in the project title without body or explicit list support go to low-confidence review.
    """
    ordered: List[str] = []
    seen: Set[str] = set()
    ev_map: Dict[str, List[Dict[str, Any]]] = {}
    low_conf_list: List[Dict[str, Any]] = []
    low_seen: Set[str] = set()

    raw_text = "\n".join(proj.raw_lines) if proj.raw_lines else "\n".join(
        p for p in [proj.name or proj.title or "", proj.description or ""] if p
    )

    # 1. Explicit technologies parsed from 'Tech Stack:' / pipe-list lines
    for t in proj.technologies:
        clean = t.strip()
        low = clean.lower()
        if not clean or low in seen:
            continue
        if low in _NON_TOOL_CONCEPTS or _is_blocked_skill_phrase(clean):
            if low not in low_seen:
                low_seen.add(low)
                low_conf_list.append({
                    "canonical_name": clean,
                    "confidence": 0.20,
                    "match_type": "unsupported",
                    "reason": "non_tool_or_negative_explicit_entry",
                    "evidence": [{"text": clean, "source_section": "projects", "match_type": "unsupported"}],
                })
            continue
        ev_line = _find_line_evidence(clean, proj.raw_lines, proj.highlights, clean)
        if _is_blocked_skill_phrase(ev_line):
            if low not in low_seen:
                low_seen.add(low)
                low_conf_list.append({
                    "canonical_name": clean,
                    "confidence": 0.20,
                    "match_type": "unsupported",
                    "reason": "negative_or_aspirational_context",
                    "evidence": [{"text": ev_line, "source_section": "projects", "match_type": "unsupported"}],
                })
            continue
        seen.add(low)
        ordered.append(clean)
        ev_map.setdefault(clean, []).append({
            "text": ev_line,
            "source_section": "projects",
            "match_type": "explicit",
            "confidence": 0.85,
        })

    # 2. Body-text extraction (highlights + description, excluding title-only guessing)
    body_parts = list(proj.highlights)
    if proj.description and proj.description.strip() not in "\n".join(proj.highlights):
        body_parts.append(proj.description.strip())
    body_text = "\n".join(p for p in body_parts if p and p.strip())

    if body_text.strip():
        accepted_body, low_body = extract_skills_with_evidence(
            body_text,
            source_section="projects",
            raw_full_text=raw_text or body_text,
            enable_semantic=True,
        )
        for sk in accepted_body:
            c_name = sk.canonical_name
            low_name = c_name.lower()
            if low_name in _NON_TOOL_CONCEPTS:
                continue
            ev_dicts = [
                {
                    "text": e.text,
                    "source_section": e.source_section or "projects",
                    "match_type": e.match_type,
                    "confidence": sk.confidence,
                    "start": e.start,
                    "end": e.end,
                }
                for e in sk.evidence
            ]
            if low_name not in seen:
                seen.add(low_name)
                ordered.append(c_name)
                ev_map[c_name] = ev_dicts
            else:
                # Merge additional evidence snippets for existing skill without duplicating technology name
                existing_key = next((k for k in ev_map if k.lower() == low_name), c_name)
                existing_evs = ev_map.setdefault(existing_key, [])
                for ed in ev_dicts:
                    if not any(
                        x.get("text") == ed["text"] and x.get("match_type") == ed["match_type"]
                        for x in existing_evs
                    ):
                        existing_evs.append(ed)

        for low_sk in low_body:
            low_key = low_sk.canonical_name.lower()
            if low_key not in seen and low_key not in low_seen:
                low_seen.add(low_key)
                low_conf_list.append({
                    "canonical_name": low_sk.canonical_name,
                    "confidence": low_sk.confidence,
                    "match_type": "unsupported",
                    "reason": "aspirational_negative_or_low_confidence",
                    "evidence": [e.model_dump() for e in low_sk.evidence],
                })

    # 3. Title-Only Guard: skills appearing ONLY in title without body/explicit list support go to review
    title_text = (proj.name or proj.title or "").strip()
    if title_text:
        title_accepted, _ = extract_skills_with_evidence(
            title_text,
            source_section="projects",
            raw_full_text=raw_text or title_text,
            enable_semantic=False,
        )
        for sk in title_accepted:
            low_name = sk.canonical_name.lower()
            if low_name not in seen and low_name not in _NON_TOOL_CONCEPTS and low_name not in low_seen:
                low_seen.add(low_name)
                low_conf_list.append({
                    "canonical_name": sk.canonical_name,
                    "confidence": min(0.30, sk.confidence),
                    "match_type": "unsupported",
                    "reason": "title_only_without_body_evidence",
                    "evidence": [e.model_dump() for e in sk.evidence],
                })

    proj.technology_evidence = ev_map
    proj.low_confidence_technologies = low_conf_list
    return ordered


_PROJECT_SENTENCE_VERB_RE = re.compile(
    r"^(?:Built|Created|Developed|Designed|Implemented|Engineered|Architected|Worked|Integrated|Planning|Automated|Deployed|Maintained|Used)\s+",
    re.IGNORECASE,
)


def _looks_like_project_sentence(line: str) -> bool:
    """Returns True when a line reads like a descriptive sentence rather than a project title."""
    s = line.strip()
    if not s:
        return False
    has_header_sep = any(sep in s for sep in (" | ", " – ", " — ", " · "))
    if has_header_sep and len(s) <= 90:
        return False
    words = s.split()
    if not s.endswith(".") and 1 <= len(words) <= 6 and all(w[0].isupper() for w in words if w and w[0].isalpha()):
        return False
    if s.endswith(".") or len(words) > 8 or _PROJECT_SENTENCE_VERB_RE.match(s):
        return True
    return False


def _looks_like_project_header(line: str) -> bool:
    if line.endswith(".") or len(line.split()) > 8:
        return False
    if any(sep in line for sep in (" | ", " – ", " — ", " · ")) and len(line) <= 90:
        return True
    if " - " in line and len(line.split()) <= 8:
        return True
    return False


def _compute_project_confidence(
    name: Optional[str],
    role: Optional[str],
    highlights: List[str],
    technologies: List[str],
    link: Optional[str],
) -> float:
    """Computes transparent confidence score for an extracted project candidate."""
    score = 0.0
    if name and name.strip().lower() not in _GENERIC_TITLES:
        score += 0.40
    if highlights:
        score += 0.25
    if technologies:
        score += 0.20
    if link:
        score += 0.10
    if role:
        score += 0.05
    return max(0.0, min(1.0, round(score, 2)))


def _is_standalone_project_title(
    line: str,
    current_candidate: Optional[ProjectCandidate],
    saw_blank_line: bool,
    prev_was_meta: bool = False,
) -> bool:
    """
    Detects standalone un-delimited project headings (e.g. 'Project B', 'CodeLint',
    'Automated Ticketing System') following an already-populated project block so the prior
    project's bullet description does not absorb the next project's title.
    """
    if current_candidate is None or not current_candidate.name:
        return False
    if not (
        current_candidate.highlights
        or current_candidate.role
        or current_candidate.technologies
        or current_candidate.link
    ):
        return False

    s = line.strip()
    if not s or s.endswith(".") or s[0].islower() or s[0] in {",", ";", ")", "]", "}", "-", "—", "–", "/"}:
        return False
    if _match_section_header(s) is not None:
        return False
    if _looks_like_project_sentence(s):
        return False
    if _URL_RE.fullmatch(s) or _ROLE_LINE_RE.match(s) or TECH_DELIM_RE.search(s):
        return False

    words = s.split()
    if not (1 <= len(words) <= 8) or len(s) > 80:
        return False

    # Never treat a pure comma-separated tech keyword list as a project title
    if "," in s:
        skill_hits = sum(1 for bucket in extract_skills(s).values() for _ in bucket)
        if skill_hits >= 2:
            return False

    prev_finished = bool(
        (current_candidate.highlights and current_candidate.highlights[-1].rstrip().endswith((".", "!", "?")))
        or current_candidate.technologies
        or current_candidate.link
    )
    return saw_blank_line or prev_finished or prev_was_meta


def _is_project_bullet_continuation(
    line: str,
    last_was_bullet: bool,
    has_highlights: bool,
    prev_highlight: str = "",
) -> bool:
    """Detects whether an unbulleted line is a wrapped continuation of preceding project bullet."""
    if not (last_was_bullet and has_highlights):
        return False
    if extract_date_range(line):
        return False
    if _looks_like_project_header(line):
        return False
    if line[0].islower():
        return True
    if line[0] in {",", ";", ")", "]", "}", "-", "—", "–", "/"}:
        return True
    if prev_highlight and prev_highlight.rstrip().endswith((".", "!", "?")):
        return False
    if len(line.split()) <= 8 and not any(sep in line for sep in (" | ", " - ", " – ")):
        return True
    return False


# =========================================================================
# SECTION 3: Project Block Segmentation & Public Parser Entrypoint
# Next -> Returns (accepted_projects, unresolved_project_blocks) to orchestrator.
# =========================================================================
def parse_projects_candidates(
    raw_text: str,
) -> Tuple[List[Project], List[Dict[str, Any]]]:
    """
    Parses project listings and extracts names, roles, links, tech stacks, and highlights.
    Returns:
        (accepted_projects, unresolved_project_blocks)
    """
    if not raw_text or not raw_text.strip():
        return [], []

    raw_lines_all = raw_text.splitlines()
    raw_candidates: List[ProjectCandidate] = []
    current_candidate: Optional[ProjectCandidate] = None
    last_was_bullet = False
    saw_blank_line = False
    prev_was_meta = False

    for raw_ln in raw_lines_all:
        line = raw_ln.strip()
        if not line:
            saw_blank_line = True
            continue
        was_blank_before = saw_blank_line
        saw_blank_line = False
        date_range = extract_date_range(line)
        is_bullet = bool(BULLET_RE.match(line))
        clean_text = BULLET_RE.sub("", line).strip()
        if not is_bullet and _match_section_header(clean_text) is not None:
            last_was_bullet = False
            continue
        line_link = _extract_project_link(clean_text)

        role_match = _ROLE_LINE_RE.match(clean_text)
        if role_match and current_candidate:
            current_candidate.role = role_match.group(1).strip()
            current_candidate.raw_lines.append(line)
            last_was_bullet = False
            prev_was_meta = True
            continue

        tech_match = TECH_DELIM_RE.search(clean_text)
        if tech_match and current_candidate:
            raw_techs = tech_match.group(1)
            parsed_techs = [t.strip() for t in re.split(r"[,|/•]", raw_techs) if t.strip()]
            current_candidate.technologies.extend(parsed_techs)
            if line_link and not current_candidate.link:
                current_candidate.link = line_link
            current_candidate.raw_lines.append(line)
            last_was_bullet = False
            prev_was_meta = True
            continue

        if is_bullet:
            if not current_candidate:
                current_candidate = ProjectCandidate()
            current_candidate.raw_lines.append(line)
            if line_link and _URL_RE.fullmatch(clean_text):
                if not current_candidate.link:
                    current_candidate.link = line_link
                last_was_bullet = False
                prev_was_meta = True
                continue
            current_candidate.highlights.append(clean_text)
            if line_link and not current_candidate.link:
                current_candidate.link = line_link
            last_was_bullet = True
            prev_was_meta = False
            continue

        if date_range:
            start_value = normalize_iso_date(date_range.get("start_date"))
            end_value = normalize_iso_date(date_range.get("end_date"))
            if current_candidate and (current_candidate.name or current_candidate.highlights) and current_candidate.start_date is None and not current_candidate.highlights:
                current_candidate.start_date = start_value
                current_candidate.end_date = end_value
                if line_link and not current_candidate.link:
                    current_candidate.link = line_link
                current_candidate.raw_lines.append(line)
                last_was_bullet = False
                prev_was_meta = True
                continue

            if current_candidate and (current_candidate.name or current_candidate.highlights):
                raw_candidates.append(current_candidate)

            raw_match = date_range.get("raw_match", "")
            proj_title = re.sub(re.escape(raw_match), "", line, flags=re.IGNORECASE) if raw_match else line
            proj_title = re.sub(r"\(\s*\)|\[\s*\]", "", proj_title).strip().strip(",|-/:")
            if proj_title.lower() in _GENERIC_TITLES:
                proj_title = None

            current_candidate = ProjectCandidate(
                raw_lines=[line],
                name=proj_title,
                start_date=start_value,
                end_date=end_value,
                link=line_link,
            )
            last_was_bullet = False
            prev_was_meta = False
            continue

        # Pure or labeled URL line (e.g. "https://..." or "GitHub: https://...") belongs to current project
        stripped_url_line = re.sub(
            r"^(?:github|repo(?:sitory)?|live(?:\s+demo)?|demo|url|link|source|website|project\s+link|deployed)\s*[:\-]\s*",
            "",
            clean_text.strip(),
            flags=re.IGNORECASE,
        ).strip()
        if line_link and _URL_RE.fullmatch(stripped_url_line):
            if current_candidate:
                if not current_candidate.link:
                    current_candidate.link = line_link
                current_candidate.raw_lines.append(line)
            last_was_bullet = False
            prev_was_meta = True
            continue

        # Check if line is a standalone role for current project (only if it doesn't look like a new project header)
        if (
            current_candidate
            and not current_candidate.role
            and not (was_blank_before and (current_candidate.highlights or current_candidate.technologies))
            and not _looks_like_project_header(line)
            and _ROLE_KEYWORD_RE
            and _ROLE_KEYWORD_RE.search(clean_text)
            and len(clean_text.split()) <= 4
        ):
            current_candidate.role = clean_text
            current_candidate.raw_lines.append(line)
            last_was_bullet = False
            prev_was_meta = True
            continue

        starts_new_project = False
        if not current_candidate:
            if _looks_like_project_sentence(line):
                current_candidate = ProjectCandidate(
                    raw_lines=[line],
                    name=None,
                    highlights=[clean_text],
                    link=line_link,
                )
                last_was_bullet = True
                prev_was_meta = False
                continue
            starts_new_project = True
        elif current_candidate.name and (current_candidate.highlights or current_candidate.role or current_candidate.technologies) and _looks_like_project_header(line):
            starts_new_project = True
        elif _is_standalone_project_title(line, current_candidate, was_blank_before, prev_was_meta=prev_was_meta):
            starts_new_project = True
        prev_was_meta = False

        if starts_new_project:
            if current_candidate:
                raw_candidates.append(current_candidate)

            parts = [p.strip() for p in re.split(r" \| | - | – | — | · ", line) if p.strip()]
            proj_name = parts[0]
            if line_link:
                proj_name = _URL_RE.sub("", proj_name).strip(" ,|-/:") or parts[0]

            if proj_name.lower() in _GENERIC_TITLES:
                proj_name = None

            current_candidate = ProjectCandidate(raw_lines=[line], name=proj_name, link=line_link)

            if len(parts) > 1:
                part1 = parts[1]
                if _ROLE_KEYWORD_RE and _ROLE_KEYWORD_RE.fullmatch(part1):
                    current_candidate.role = part1
                else:
                    part_skills = extract_skills(part1)
                    has_skills = any(bool(b) for b in part_skills.values())
                    is_tech_list = ("," in part1 or "/" in part1) and has_skills
                    if is_tech_list:
                        techs = [t.strip() for t in re.split(r"[,/]", part1) if t.strip()]
                        current_candidate.technologies.extend(techs)
                    else:
                        current_candidate.name = f"{parts[0]} — {part1}"
                        current_candidate.subtitle = part1
            last_was_bullet = False
        else:
            current_candidate.raw_lines.append(line)
            prev_h = current_candidate.highlights[-1] if current_candidate.highlights else ""
            if _is_project_bullet_continuation(line, last_was_bullet, bool(current_candidate.highlights), prev_h):
                current_candidate.highlights[-1] = f"{current_candidate.highlights[-1]} {line}"
            else:
                current_candidate.highlights.append(line)
                last_was_bullet = True
            if line_link and not current_candidate.link:
                current_candidate.link = line_link

    if current_candidate and (current_candidate.name or current_candidate.highlights):
        raw_candidates.append(current_candidate)

    accepted: List[Project] = []
    unresolved: List[Dict[str, Any]] = []

    for cand in raw_candidates:
        # Promote first highlight if title was generic or absent and candidate highlight looks like a title
        if (not cand.name or cand.name.lower() in _GENERIC_TITLES) and cand.highlights:
            first_h = cand.highlights[0].strip()
            if (
                len(first_h) <= 80
                and not _URL_RE.fullmatch(first_h)
                and first_h.lower() not in _GENERIC_TITLES
                and not _looks_like_project_sentence(first_h)
            ):
                cand.name = first_h
                cand.highlights = cand.highlights[1:]

        if not cand.role and _ROLE_KEYWORD_RE is not None and cand.highlights:
            role_search = _ROLE_KEYWORD_RE.search(" ".join(cand.highlights[:1]))
            if role_search and "solo project" in role_search.group(1).lower():
                cand.role = role_search.group(1)

        cand.confidence = _compute_project_confidence(
            name=cand.name,
            role=cand.role,
            highlights=cand.highlights,
            technologies=cand.technologies,
            link=cand.link,
        )

        # Reject if generic title and no content, or insufficient confidence
        if (not cand.name or cand.name.lower() in _GENERIC_TITLES) and not cand.highlights and not cand.role and not cand.technologies:
            continue

        if cand.confidence < 0.35 and not cand.highlights:
            unresolved.append({
                "raw_lines": cand.raw_lines,
                "confidence": cand.confidence,
                "reason": "insufficient_project_metadata",
                "extracted": {
                    "name": cand.name,
                    "role": cand.role,
                    "highlights_count": len(cand.highlights),
                    "technologies": cand.technologies,
                },
            })
            continue

        final_title = cand.name if (cand.name and cand.name.lower() not in _GENERIC_TITLES) else None
        sem = _extract_project_semantics(cand.highlights)
        proj_obj = Project(
            name=final_title,
            title=final_title,
            subtitle=cand.subtitle,
            role=cand.role,
            description="\n".join(cand.highlights) if cand.highlights else None,
            problem_statement=sem["problem_statement"],
            technologies=cand.technologies,
            features=sem["features"],
            implementation_details=sem["implementation_details"],
            contributions=sem["contributions"],
            achievements=sem["achievements"],
            start_date=cand.start_date,
            end_date=cand.end_date,
            highlights=cand.highlights,
            link=cand.link,
            confidence=cand.confidence,
            raw_lines=cand.raw_lines,
        )
        proj_obj.technologies = _enrich_project_technologies(proj_obj)
        accepted.append(proj_obj)

    return accepted, unresolved


_PROBLEM_RE = re.compile(
    r"^(?:problem(?:\s+statement)?|challenge|motivation)\s*[:\-–]\s*(.+)$",
    re.IGNORECASE,
)
_FEATURE_PREFIX_RE = re.compile(
    r"^(?:key\s+)?(?:features|capabilities|highlights|functionality)\s*[:\-–]\s*(.+)$",
    re.IGNORECASE,
)
_COORD_HEAD_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9\-/]+),\s+([A-Za-z][A-Za-z0-9\-/]+),?\s+and\s+([A-Za-z][A-Za-z0-9\-/]+)\s+"
    r"(analysis|detection|monitoring|scoring|review|tracking|extraction|indexing|search|reporting|generation|support)\b",
    re.IGNORECASE,
)
_IMPL_VERB_RE = re.compile(
    r"\b(?:built|implemented|integrated|architected|engineered|developed|deployed|using|via|pipeline|rag|ast|api|database|workflow)\b",
    re.IGNORECASE,
)
_CONTRIB_VERB_RE = re.compile(
    r"\b(?:designed|developed|built|led|created|implemented|architected|engineered|authored|spearheaded|owned)\b",
    re.IGNORECASE,
)
_PROJ_ACHIEVEMENT_RE = re.compile(
    r"(?:\b(?:won|winner|runner[\-\s]?up|finalist|rank(?:ed)?|award(?:ed)?|gold|shortlisted|top\s+\d+)\b|"
    r"\b(?:reduced|improved|increased|boosted|accelerated|achieved|handled|processed)\b[^.]*?\d+(?:\.\d+)?\s*(?:%|x|ms|s|k\+?|\+))",
    re.IGNORECASE,
)


def _extract_project_semantics(highlights: List[str]) -> Dict[str, Any]:
    """Deterministically decomposes project highlights into structured semantic fields without inventing content."""
    problem_statement: Optional[str] = None
    features: List[str] = []
    implementation_details: List[str] = []
    contributions: List[str] = []
    achievements: List[str] = []

    seen_feat: Set[str] = set()
    seen_impl: Set[str] = set()
    seen_contrib: Set[str] = set()
    seen_ach: Set[str] = set()

    def _add_unique(target: List[str], seen: Set[str], item: str) -> None:
        val = item.strip().strip("•·-* ")
        if not val or len(val) < 3:
            return
        key = val.lower()
        if key not in seen:
            seen.add(key)
            target.append(val)

    for line in highlights or []:
        clean = (line or "").strip()
        if not clean:
            continue
        # Strip inline URLs from feature/impl extraction
        text_no_url = _URL_RE.sub("", clean).strip(" ,|-:")
        if not text_no_url:
            continue

        pm = _PROBLEM_RE.match(text_no_url)
        if pm and not problem_statement:
            problem_statement = pm.group(1).strip()
            continue

        fm = _FEATURE_PREFIX_RE.match(text_no_url)
        if fm:
            for part in re.split(r"[;,|]+|\s+—\s+", fm.group(1)):
                _add_unique(features, seen_feat, part)
            continue

        # Expand coordinated modifier-head phrases e.g. "security, performance, and maintainability analysis"
        for cm in _COORD_HEAD_RE.finditer(text_no_url):
            head = cm.group(4)
            for mod in (cm.group(1), cm.group(2), cm.group(3)):
                phrase = f"{mod[0].upper() + mod[1:] if mod else mod} {head.lower()}"
                _add_unique(features, seen_feat, phrase)

        # Extract semicolon or dash-delimited capability clauses when explicitly present
        if any(sep in text_no_url for sep in ("; ", " — ")):
            for seg in re.split(r"\s*;\s*|\s+—\s+", text_no_url):
                if 2 <= len(seg.split()) <= 12:
                    _add_unique(features, seen_feat, seg)
        elif not text_no_url.lower().startswith(("built ", "developed ", "designed ", "implemented ", "architected ")) and len(text_no_url.split()) <= 10:
            _add_unique(features, seen_feat, text_no_url)

        if _IMPL_VERB_RE.search(text_no_url):
            _add_unique(implementation_details, seen_impl, text_no_url)

        if _CONTRIB_VERB_RE.search(text_no_url):
            _add_unique(contributions, seen_contrib, text_no_url)

        if _PROJ_ACHIEVEMENT_RE.search(text_no_url):
            _add_unique(achievements, seen_ach, text_no_url)

    return {
        "problem_statement": problem_statement,
        "features": features,
        "implementation_details": implementation_details,
        "contributions": contributions,
        "achievements": achievements,
    }


def parse_projects(raw_text: str) -> List[Project]:
    """
    Public backward-compatible interface: returns list of accepted Project records.
    """
    accepted, _ = parse_projects_candidates(raw_text)
    return accepted
