"""
src/parsers/section_mapper.py
Robust section boundary detection and text segmentation.
Maps raw resume text into canonical sections using the knowledge base lexicon
with parent-section sub-header protection.

Flow Role:
    text_normalizer.normalize_resume_text() -> split_into_sections(normalized_text)
      -> Matches headers via exact lookup + _COMBINED_SECTION_PATTERNS
      -> Preserves inner sub-headers ('Tech Stack:', 'Languages:') inside active section
      -> Returns Dict[section_name, section_text] for Step 3 heuristic parsers.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Pattern, Set

from src.parsers.knowledge_base import load_knowledge_base

# =========================================================================
# SECTION 1: Knowledge Base Headers & Compiled Alternation Lookup Tables
# =========================================================================
CONJUNCTION = r"(?:\s+(?:and|&)\s+|\s*[/&]\s*)"

_KB = load_knowledge_base()
_KB_HEADERS: Dict[str, Dict[str, List[str]]] = _KB.get("section_headers", {})

# Core regex patterns preserved alongside knowledge base phrases/regexes
_BASE_CANONICAL_SECTIONS: Dict[str, List[str]] = {
    "summary": [
        r"summary",
        r"(?:professional|career|executive|personal|candidate|profile)\s+summary",
        r"(?:career|professional)\s+objective",
        r"objective",
        r"about\s+me",
    ],
    "education": [
        r"education(?:al)?(?:\s+background|\s+qualifications|\s+details|\s+credentials|\s+history)?",
        r"academic(?:s|\s+background|\s+credentials|\s+qualifications|\s+profile|\s+history|\s+details)",
        r"qualifications",
        r"degrees?",
    ],
    "experience": [
        r"(?:work|professional|career|relevant|industry|internship|research|teaching|leadership)\s+experience",
        r"work\s+history",
        r"employment(?:\s+history)?",
        r"experience",
        r"internships?",
        r"professional\s+background",
        r"positions?\s+of\s+responsibility",
    ],
    "projects": [
        r"(?:key|academic|personal|technical|recent|featured|major|mini|selected|open\s+source|capstone|course)\s*projects?",
        r"(?:key|technical|engineering|selected|major|notable|capstone)\s+initiatives?",
        r"project\s+(?:work|experience|initiatives?)",
        r"open\s+source(?:\s+(?:work|projects?|contributions?))?",
    ],
    "skills": [
        r"(?:technical|core|key|professional|relevant|functional|domain|software|computer|it|digital)?\s*skills?",
        r"technical\s+competencies",
        r"technologies(?:\s+and\s+tools|\s*&\s*tools)?",
        rf"skills{CONJUNCTION}competencies",
        rf"skills{CONJUNCTION}abilities",
        rf"tools{CONJUNCTION}technologies",
        r"areas?\s+of\s+expertise",
    ],
    "certifications": [
        rf"(?:professional|technical|online|relevant|industry)?\s*certifications?(?:{CONJUNCTION}(?:licenses|courses|trainings?|credentials|badges))?",
        rf"licenses?(?:{CONJUNCTION}certifications?(?:{CONJUNCTION}courses)?)?",
        r"(?:online\s+)?certificates?",
        rf"courses?(?:{CONJUNCTION}(?:trainings?|certifications?|certificates?))?",
        rf"trainings?(?:{CONJUNCTION}(?:certifications?|courses))?",
    ],
    "achievements": [
        rf"achievements?(?:{CONJUNCTION}(?:awards|leadership|honors?|honours?|activities))?",
        rf"leadership(?:{CONJUNCTION}(?:achievements?|awards|activities|involvement))?",
        rf"awards?(?:{CONJUNCTION}(?:honors?|honours?|achievements?|leadership))?",
        rf"honors?(?:{CONJUNCTION}(?:awards|achievements?|leadership))?",
        rf"honours?(?:{CONJUNCTION}(?:awards|achievements?|leadership))?",
        r"extracurricular(?:\s+activities)?",
        r"co-curricular(?:\s+activities)?",
        r"accomplishments?",
        r"competitive\s+programming",
        r"coding\s+profiles?",
        r"notable\s+achievements?",
        rf"leadership{CONJUNCTION}(?:activities|achievements|extracurriculars?)",
    ],
    "publications": [
        r"publications?",
        r"(?:research|conference|journal)\s+papers?",
        r"conferences?(?:\s+presentations)?",
    ],
    "languages": [
        r"languages?(?:\s+proficiency|\s+known)?",
    ],
    "volunteering": [
        r"volunteering",
        r"volunteer(?:ing)?\s+(?:experience|work|initiatives?)",
        r"(?:community|social)\s+(?:service|involvement|work|initiatives?)",
        r"ngo\s+experience",
    ],
}

# Build combined compiled patterns anchored to full line match (^...$)
COMPILED_SECTIONS: Dict[str, List[Pattern[str]]] = {}
_COMBINED_SECTION_PATTERNS: Dict[str, Pattern[str]] = {}
_EXACT_PHRASE_TO_SECTION: Dict[str, str] = {}
_SUB_HEADERS_BY_PARENT: Dict[str, Set[str]] = {}

# Order matters slightly when phrases overlap (achievements claims extracurriculars before volunteering)
_SECTION_ORDER = [
    "education",
    "experience",
    "projects",
    "skills",
    "certifications",
    "achievements",
    "publications",
    "languages",
    "summary",
    "volunteering",
]

for sec_name in _SECTION_ORDER:
    kb_entry = _KB_HEADERS.get(sec_name, {})
    patterns: List[str] = list(_BASE_CANONICAL_SECTIONS.get(sec_name, []))
    patterns.extend(kb_entry.get("regex_patterns", []))
    COMPILED_SECTIONS[sec_name] = [
        re.compile(rf"^(?:{pat})$", re.IGNORECASE) for pat in patterns
    ]
    _COMBINED_SECTION_PATTERNS[sec_name] = re.compile(
        r"^(?:" + "|".join(f"(?:{pat})" for pat in patterns) + r")$",
        re.IGNORECASE,
    )
    for phrase in kb_entry.get("phrases", []):
        norm_p = re.sub(r"\s+", " ", phrase.strip().lower())
        if norm_p and norm_p not in _EXACT_PHRASE_TO_SECTION:
            # Keep extracurricular activities under achievements for backward compatibility
            if sec_name == "volunteering" and "extracurricular" in norm_p:
                continue
            _EXACT_PHRASE_TO_SECTION[norm_p] = sec_name

    _SUB_HEADERS_BY_PARENT[sec_name] = {
        re.sub(r"\s+", " ", sh.strip().lower())
        for sh in kb_entry.get("sub_headers_not_breaking_parent", [])
        if sh.strip()
    }

# Regex to strip common bullet styles, numbering, Roman numerals, and formatting symbols
_PREFIX_STRIP_RE = re.compile(
    r"^(?:[\d]+(?:\.[\d]+)*[\.\)]|[IVXLCDM]+[\.\)]|[\-•\*#\>▪▫◦–—])\s*",
    re.IGNORECASE,
)
_SUFFIX_STRIP_RE = re.compile(r"[:\-\|\~—–]+$")
_EMBEDDED_LINKS_RE = re.compile(r"\s*embedded\s+links\s*:\s*", re.IGNORECASE)


# =========================================================================
# SECTION 2: Header Matching & Line-by-Line Section Segmentation
# Next -> orchestrator.parse() routes each resulting section slice to its parser.
# =========================================================================
def _normalize_header_candidate(line: str) -> Optional[str]:
    clean = line.strip()
    if not clean or len(clean) > 55 or clean.endswith((".", ";")):
        return None

    normalized = _PREFIX_STRIP_RE.sub("", clean).strip()
    normalized = _SUFFIX_STRIP_RE.sub("", normalized).strip()
    normalized = " ".join(normalized.split())
    return normalized or None


def _match_section_header(line: str, current_section: Optional[str] = None) -> Optional[str]:
    """
    Checks if a stripped line functions as a section header.
    Respects parent sub-headers so inner labels like 'Tech Stack:' or 'Languages:'
    do not prematurely terminate the active section.
    """
    normalized = _normalize_header_candidate(line)
    if not normalized:
        return None

    norm_lower = normalized.lower()

    # Keep known sub-headers inside their active parent section unless it's a standalone
    # primary canonical section header (e.g. standalone "ACHIEVEMENTS" vs inline "Achievements:")
    if current_section and norm_lower in _SUB_HEADERS_BY_PARENT.get(current_section, ()):
        if norm_lower in COMPILED_SECTIONS and (line.strip().isupper() or not line.strip().endswith(":")):
            for section_name in _SECTION_ORDER:
                if _COMBINED_SECTION_PATTERNS[section_name].fullmatch(normalized):
                    return section_name
        return None

    if norm_lower in _EXACT_PHRASE_TO_SECTION:
        return _EXACT_PHRASE_TO_SECTION[norm_lower]

    for section_name in _SECTION_ORDER:
        if _COMBINED_SECTION_PATTERNS[section_name].fullmatch(normalized):
            return section_name

    return None


def split_into_sections(raw_text: str) -> Dict[str, str]:
    """
    Segments raw resume text into canonical section chunks.
    Text before the first recognized section heading is assigned to 'profile'.
    """
    if not raw_text or not raw_text.strip():
        return {}

    lines = raw_text.splitlines()
    sections: Dict[str, List[str]] = {"profile": []}
    current_section = "profile"

    for line in lines:
        if _EMBEDDED_LINKS_RE.fullmatch(line):
            current_section = "embedded_links"
            sections.setdefault(current_section, [])
            continue
        header_key = _match_section_header(line, current_section=current_section)
        if header_key:
            current_section = header_key
            if current_section not in sections:
                sections[current_section] = []
        else:
            sections[current_section].append(line)

    result: Dict[str, str] = {}
    for sec, sec_lines in sections.items():
        joined = "\n".join(sec_lines).strip()
        if joined:
            result[sec] = joined

    # Bidirectional alias so consumers checking either 'skills' or 'technical_skills' always succeed
    if "skills" in result and "technical_skills" not in result:
        result["technical_skills"] = result["skills"]
    elif "technical_skills" in result and "skills" not in result:
        result["skills"] = result["technical_skills"]

    return result


# Orchestrator and legacy compatibility alias
segment_resume_sections = split_into_sections
