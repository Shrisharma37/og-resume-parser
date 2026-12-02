"""
src/parsers/projects_parser.py
High-performance deterministic parser for technical projects.
Supports wrapped description merging, role & demo/repo link extraction,
rejection of generic placeholder titles ('Untitled Project', 'Projects', etc.),
and per-project technology extraction without polluting global skills.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.parsers.date_parser import extract_date_range, normalize_iso_date
from src.parsers.knowledge_base import load_knowledge_base
from src.parsers.skills_parser import extract_skills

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
    "academic projects",
    "personal projects",
    "selected projects",
    "course projects",
    "major project",
    "minor project",
}


@dataclass
class ProjectCandidate:
    """Internal candidate representation holding source spans and unresolved fragments."""
    raw_lines: List[str] = field(default_factory=list)
    name: Optional[str] = None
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
    role: Optional[str] = None
    description: Optional[str] = None
    technologies: List[str] = Field(default_factory=list)
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    highlights: List[str] = Field(default_factory=list)
    link: Optional[str] = None
    confidence: float = 0.0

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


def _enrich_project_technologies(proj: Project) -> List[str]:
    """Merge explicit stack technologies with named tools detected in title and description."""
    ordered: List[str] = []
    seen = set()

    for t in proj.technologies:
        clean = t.strip()
        if clean and clean.lower() not in seen and clean.lower() not in _NON_TOOL_CONCEPTS:
            seen.add(clean.lower())
            ordered.append(clean)

    search_parts = [proj.name or proj.title or ""] + proj.highlights
    if proj.description:
        search_parts.append(proj.description)
    search_text = "\n".join(search_parts)
    if search_text.strip():
        skills_map = extract_skills(search_text)
        for bucket in skills_map.values():
            for skill in bucket:
                if skill.lower() not in seen and skill.lower() not in _NON_TOOL_CONCEPTS:
                    seen.add(skill.lower())
                    ordered.append(skill)

    return ordered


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


def _is_project_bullet_continuation(
    line: str,
    last_was_bullet: bool,
    has_highlights: bool,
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
    if len(line.split()) <= 8 and not any(sep in line for sep in (" | ", " - ", " – ")):
        return True
    return False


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

    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    raw_candidates: List[ProjectCandidate] = []
    current_candidate: Optional[ProjectCandidate] = None
    last_was_bullet = False

    for line in lines:
        date_range = extract_date_range(line)
        is_bullet = bool(BULLET_RE.match(line))
        clean_text = BULLET_RE.sub("", line).strip()
        line_link = _extract_project_link(clean_text)

        role_match = _ROLE_LINE_RE.match(clean_text)
        if role_match and current_candidate:
            current_candidate.role = role_match.group(1).strip()
            current_candidate.raw_lines.append(line)
            last_was_bullet = False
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
            continue

        if is_bullet:
            if not current_candidate:
                current_candidate = ProjectCandidate()
            current_candidate.raw_lines.append(line)
            if line_link and _URL_RE.fullmatch(clean_text):
                if not current_candidate.link:
                    current_candidate.link = line_link
                last_was_bullet = False
                continue
            current_candidate.highlights.append(clean_text)
            if line_link and not current_candidate.link:
                current_candidate.link = line_link
            last_was_bullet = True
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
                continue

            if current_candidate and (current_candidate.name or current_candidate.highlights):
                raw_candidates.append(current_candidate)

            raw_match = date_range.get("raw_match", "")
            proj_title = re.sub(re.escape(raw_match), "", line, flags=re.IGNORECASE) if raw_match else line
            proj_title = proj_title.strip().strip(",|-/:")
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
            continue

        # Pure URL line belongs to current project
        if line_link and _URL_RE.fullmatch(clean_text.strip()):
            if current_candidate:
                if not current_candidate.link:
                    current_candidate.link = line_link
                current_candidate.raw_lines.append(line)
            last_was_bullet = False
            continue

        # Check if line is a standalone role for current project
        if current_candidate and not current_candidate.role and _ROLE_KEYWORD_RE and _ROLE_KEYWORD_RE.search(clean_text) and len(clean_text.split()) <= 4:
            current_candidate.role = clean_text
            current_candidate.raw_lines.append(line)
            last_was_bullet = False
            continue

        starts_new_project = False
        if not current_candidate:
            starts_new_project = True
        elif current_candidate.name and (current_candidate.highlights or current_candidate.role) and _looks_like_project_header(line):
            starts_new_project = True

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
                        for b in part_skills.values():
                            current_candidate.technologies.extend(b)
            last_was_bullet = False
        else:
            current_candidate.raw_lines.append(line)
            if _is_project_bullet_continuation(line, last_was_bullet, bool(current_candidate.highlights)):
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
            if len(first_h) <= 80 and not _URL_RE.fullmatch(first_h) and first_h.lower() not in _GENERIC_TITLES:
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
        proj_obj = Project(
            name=final_title,
            title=final_title,
            role=cand.role,
            description="\n".join(cand.highlights) if cand.highlights else None,
            technologies=cand.technologies,
            start_date=cand.start_date,
            end_date=cand.end_date,
            highlights=cand.highlights,
            link=cand.link,
            confidence=cand.confidence,
        )
        proj_obj.technologies = _enrich_project_technologies(proj_obj)
        accepted.append(proj_obj)

    return accepted, unresolved


def parse_projects(raw_text: str) -> List[Project]:
    """
    Public backward-compatible interface: returns list of accepted Project records.
    """
    accepted, _ = parse_projects_candidates(raw_text)
    return accepted
