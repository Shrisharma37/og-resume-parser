"""
src/parsers/skills_parser.py
Deterministic technical skills extractor and categorizer with evidence tracking,
strict-case handling, transparent confidence scoring, and false-positive suppression.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple

from src.domain_models import Skill, SkillCategory, SkillEvidence
from src.parsers.skills_constants import (
    AMBIGUOUS_PHRASES,
    CANONICAL_SKILL_MAP,
    SKILL_TAXONOMY,
    STRICT_CASE_TOKENS as KB_STRICT_CASE,
)

# Strict token delimiter supporting C++, C#, .NET, Node.js while stripping punctuation
TOKEN_CLEAN_RE = re.compile(r"[^\w+#.]+")
DELIMITER_RE = re.compile(r"[\n,;|•·/–—()\[\]]+")
TOKEN_FIND_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#.]*")

# Mandatory strict-case short / ambiguous tokens per Phase 3 specifications
ALLOWED_STRICT_CASES: Dict[str, Set[str]] = {
    "c": {"C"},
    "r": {"R"},
    "go": {"Go", "GO"},
    "ai": {"AI"},
    "ml": {"ML"},
    "cv": {"CV"},
    "nlp": {"NLP"},
    "sql": {"SQL", "sql"},
    "aws": {"AWS", "aws"},
    "gcp": {"GCP", "gcp"},
    "k8s": {"K8s", "k8s", "K8S"},
    "tf": {"TF", "tf"},
    "drf": {"DRF", "drf"},
    "rag": {"RAG", "rag"},
    "llm": {"LLM", "llm"},
}

STRICT_IN_PROSE_ONLY: Set[str] = {"sql", "aws", "gcp", "tf", "drf", "rag", "llm"}
ALWAYS_STRICT_TOKENS: Set[str] = {"c", "r", "go", "ai", "ml", "cv", "nlp"}

# Aspirational / learning phrases where mentioned technologies are NOT acquired skills
ASPIRATIONAL_PATTERNS = [
    re.compile(
        r"(?<!machine\s)(?<!deep\s)(?<!reinforcement\s)(?<!transfer\s)(?<!statistical\s)(?<!federated\s)"
        r"\b(?:interested\s+in\s+(?:learning|exploring|working\s+with)|"
        r"currently\s+learning|eager\s+to\s+learn|(?:started|still)\s+learning|"
        r"aiming\s+to\s+learn|plans?\s+to\s+learn|planning\s+to\s+learn|"
        r"want\s+to\s+learn|aspire\s+to\s+learn|looking\s+forward\s+to\s+learn|"
        r"beginner\s+(?:in|exploring)|enthusiastic\s+to\s+learn|"
        r"learning\s+(?:about\s+|how\s+to\s+|[a-z0-9+#.]+))\b[^.;\n]*",
        re.IGNORECASE,
    ),
]

# Company names or titles that contain ambiguous tech keywords (e.g. "Go Corp", "Go Inc")
AMBIGUOUS_COMPANY_RE = re.compile(
    r"\b(?:Go|Docker|Git|Rust|Ruby|Spring)\s+(?:Corp(?:oration)?|Inc(?:\.|\b)|LLC|Ltd|Company|Technologies|Solutions|Group|Labs|Enterprises)\b",
    re.IGNORECASE,
)

# Ordinary English verb / preposition usage for "go"
AMBIGUOUS_GO_VERB_RE = re.compile(
    r"\b(?:go\s+(?:to|for|with|into|through|live|ahead|beyond)|to\s+go|on\s+the\s+go|make\s+go|let'?s\s+go)\b",
    re.IGNORECASE,
)

# Tech-stack header / prefix indicators on the line
TECH_PREFIX_RE = re.compile(
    r"^(?:languages|programming\s+languages|frameworks|libraries|tools|technologies|"
    r"tech\s+stack|environment|databases|cloud|devops|machine\s+learning|ai\s*/\s*ml|"
    r"deep\s+learning|data\s+science|frontend|backend|platforms|core\s+competencies)\s*[:\-–|]",
    re.IGNORECASE,
)

# Knowledge-base company/prose phrases compiled into a single fast regex
_KB_AMBIGUOUS_RE = (
    re.compile(
        r"\b(?:" + "|".join(re.escape(p) for p in sorted(AMBIGUOUS_PHRASES, key=len, reverse=True)) + r")\b",
        re.IGNORECASE,
    )
    if AMBIGUOUS_PHRASES
    else None
)


def _clean_text_for_skills(text: str) -> str:
    """
    Masks aspirational learning clauses, company entities, and ordinary English idioms
    so they are not mistakenly extracted as verified candidate skills.
    """
    if not text:
        return ""

    cleaned = AMBIGUOUS_COMPANY_RE.sub(" [COMPANY] ", text)
    cleaned = AMBIGUOUS_GO_VERB_RE.sub(" [VERB] ", cleaned)
    if _KB_AMBIGUOUS_RE is not None:
        cleaned = _KB_AMBIGUOUS_RE.sub(" [PROSE] ", cleaned)

    for pat in ASPIRATIONAL_PATTERNS:
        cleaned = pat.sub(" [ASPIRATIONAL] ", cleaned)

    return cleaned


# Precomputed O(1) canonical name to category mapping
SKILL_CATEGORY_MAP: Dict[str, SkillCategory] = {}
for _cat, _skill_set in SKILL_TAXONOMY.items():
    if _cat in (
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
    ):
        for _sk in _skill_set:
            if _sk not in SKILL_CATEGORY_MAP:
                SKILL_CATEGORY_MAP[_sk] = _cat  # type: ignore[assignment]
            if _sk.lower() not in SKILL_CATEGORY_MAP:
                SKILL_CATEGORY_MAP[_sk.lower()] = _cat  # type: ignore[assignment]


def _categorize_skill(skill_name: str) -> SkillCategory:
    """O(1) matches a canonical skill name to a standard SkillCategory."""
    return SKILL_CATEGORY_MAP.get(
        skill_name, SKILL_CATEGORY_MAP.get(skill_name.lower(), "other")
    )


def _compute_confidence(
    canonical_name: str,
    raw_token: str,
    source_section: str,
    line_has_prefix: bool,
    is_prose: bool,
    is_negative_context: bool,
    is_exact_alias: bool,
) -> float:
    """
    Computes a transparent confidence score for an extracted skill:
    - 0.55 base score for dictionary/canonical match
    - +0.20 for appearance in explicit skills section
    - +0.10 for tech-stack/tools/technologies prefix
    - +0.10 for appearance in experience or project text
    - +0.05 for exact canonical alias match
    - -0.30 for negative-context masking
    - -0.20 for ambiguous case or prose context
    Clamped strictly between 0.0 and 1.0.
    """
    score = 0.55

    sec = (source_section or "").lower()
    if sec in ("skills", "technical_skills", "technologies", "core_skills", "key_skills"):
        score += 0.20
    elif sec in ("experience", "projects", "work_history"):
        score += 0.10

    if line_has_prefix:
        score += 0.10

    if is_exact_alias:
        score += 0.05

    if is_negative_context:
        score -= 0.30

    if is_prose:
        score -= 0.20

    return max(0.0, min(1.0, round(score, 2)))


def extract_skills_with_evidence(
    text: str,
    source_section: str = "skills",
    raw_full_text: str = "",
    page: Optional[int] = None,
) -> Tuple[List[Skill], List[Skill]]:
    """
    Extracts skills along with textual evidence and confidence scoring.
    Returns:
        (accepted_skills, low_confidence_candidates)
        where accepted_skills have confidence >= 0.45.
    """
    if not text or not text.strip():
        return [], []

    # Check for aspirational/negative context in raw text prior to cleaning
    has_negative_global = bool(any(pat.search(text) for pat in ASPIRATIONAL_PATTERNS))

    sanitized_text = _clean_text_for_skills(text)
    sanitized_lines = sanitized_text.splitlines()

    # Intermediate candidate records keyed by canonical_name
    candidate_records: Dict[str, dict] = {}
    low_confidence_records: Dict[str, dict] = {}

    lines = text.splitlines()

    for line_idx, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue

        clean_line = sanitized_lines[line_idx] if line_idx < len(sanitized_lines) else ""
        line_has_prefix = bool(TECH_PREFIX_RE.search(line))
        line_is_prose = line.count(" ") > 10 and not any(d in line for d in (",", "|", "•", "·", ";"))

        # Capture aspirational / learning skills into low-confidence candidate pool
        if has_negative_global:
            for pat in ASPIRATIONAL_PATTERNS:
                for asp_m in pat.finditer(line):
                    asp_text = asp_m.group(0)
                    for asp_tm in TOKEN_FIND_RE.finditer(asp_text):
                        tok = asp_tm.group(0).rstrip(".")
                        tok_lower = tok.lower()
                        if tok_lower in CANONICAL_SKILL_MAP:
                            c_name = CANONICAL_SKILL_MAP[tok_lower]
                            ev = SkillEvidence(
                                text=line,
                                source_section=source_section,
                                page=page,
                                start=asp_m.start() + asp_tm.start(),
                                end=asp_m.start() + asp_tm.end(),
                            )
                            if c_name not in low_confidence_records:
                                low_confidence_records[c_name] = {
                                    "canonical_name": c_name,
                                    "category": _categorize_skill(c_name),
                                    "confidence": 0.25,
                                    "evidence": [ev],
                                }

        # Tokenize sanitized line without false positives from companies/verbs
        line_tokens: List[Tuple[str, int, int]] = []
        for match in TOKEN_FIND_RE.finditer(clean_line):
            raw_t = match.group(0).rstrip(".")
            if raw_t:
                line_tokens.append((raw_t, match.start(), match.end()))

        n = len(line_tokens)
        consumed: Set[int] = set()

        def _record_match(c_name: str, raw_tok: str, s_start: int, s_end: int, is_alias: bool):
            conf = _compute_confidence(
                canonical_name=c_name,
                raw_token=raw_tok,
                source_section=source_section,
                line_has_prefix=line_has_prefix,
                is_prose=line_is_prose,
                is_negative_context=False,
                is_exact_alias=is_alias,
            )
            ev = SkillEvidence(
                text=line,
                source_section=source_section,
                page=page,
                start=s_start,
                end=s_end,
            )
            if c_name not in candidate_records:
                candidate_records[c_name] = {
                    "canonical_name": c_name,
                    "category": _categorize_skill(c_name),
                    "confidence": conf,
                    "evidence": [ev],
                }
            else:
                rec = candidate_records[c_name]
                if conf > rec["confidence"]:
                    rec["confidence"] = conf
                if len(rec["evidence"]) < 5:
                    rec["evidence"].append(ev)

        # Step 1: Trigrams
        for i in range(n - 2):
            t0, s_start, _ = line_tokens[i]
            t1, _, _ = line_tokens[i + 1]
            t2, _, s_end = line_tokens[i + 2]
            phrase = f"{t0} {t1} {t2}".lower()
            if phrase in CANONICAL_SKILL_MAP:
                c_name = CANONICAL_SKILL_MAP[phrase]
                _record_match(c_name, phrase, s_start, s_end, is_alias=True)
                consumed.update({i, i + 1, i + 2})

        # Step 2: Bigrams (space-separated and hyphenated compound tools e.g. 'Tree-sitter', 'Scikit-Learn')
        for i in range(n - 1):
            if i in consumed or (i + 1) in consumed:
                continue
            t0, s_start, _ = line_tokens[i]
            t1, _, s_end = line_tokens[i + 1]
            phrase_space = f"{t0} {t1}".lower()
            phrase_hyphen = f"{t0}-{t1}".lower()
            matched_phrase = (
                phrase_space if phrase_space in CANONICAL_SKILL_MAP
                else (phrase_hyphen if phrase_hyphen in CANONICAL_SKILL_MAP else None)
            )
            if matched_phrase:
                c_name = CANONICAL_SKILL_MAP[matched_phrase]
                _record_match(c_name, matched_phrase, s_start, s_end, is_alias=True)
                consumed.update({i, i + 1})

        # Step 3: Unigrams
        for i in range(n):
            if i in consumed:
                continue
            token, s_start, s_end = line_tokens[i]
            token_lower = token.lower()

            # Strict-case checks (C, R, Go, AI, ML, CV, NLP, SQL, AWS, GCP, K8s, TF, DRF, RAG, LLM)
            if token_lower in ALLOWED_STRICT_CASES:
                if token_lower in ALWAYS_STRICT_TOKENS:
                    if token not in ALLOWED_STRICT_CASES[token_lower]:
                        continue
                elif token_lower in STRICT_IN_PROSE_ONLY:
                    if line_is_prose and not line_has_prefix and source_section not in ("skills", "technical_skills"):
                        if token != token.upper():
                            continue
                else:
                    if token not in ALLOWED_STRICT_CASES[token_lower]:
                        continue
            elif token_lower in KB_STRICT_CASE:
                if token != KB_STRICT_CASE[token_lower]:
                    continue

            if token_lower in CANONICAL_SKILL_MAP:
                c_name = CANONICAL_SKILL_MAP[token_lower]
                is_alias_match = token.lower() != c_name.lower()
                _record_match(c_name, token, s_start, s_end, is_alias=is_alias_match)

    accepted_list: List[Skill] = []
    low_conf_list: List[Skill] = []

    for c_name, rec in candidate_records.items():
        sk = Skill(
            canonical_name=rec["canonical_name"],
            category=rec["category"],
            confidence=rec["confidence"],
            evidence=rec["evidence"],
        )
        if rec["confidence"] >= 0.45:
            accepted_list.append(sk)
        else:
            low_conf_list.append(sk)

    accepted_names = {s.canonical_name for s in accepted_list}
    for c_name, rec in low_confidence_records.items():
        if c_name not in accepted_names and c_name not in {s.canonical_name for s in low_conf_list}:
            sk = Skill(
                canonical_name=rec["canonical_name"],
                category=rec["category"],
                confidence=rec["confidence"],
                evidence=rec["evidence"],
            )
            low_conf_list.append(sk)

    accepted_list.sort(key=lambda s: s.canonical_name)
    low_conf_list.sort(key=lambda s: s.canonical_name)
    return accepted_list, low_conf_list


def extract_skills(text: str) -> Dict[str, List[str]]:
    """
    Public backward-compatible interface: returns dictionary of categorized skill names.
    Uses extract_skills_with_evidence internally with confidence >= 0.45 filtering.
    """
    if not text:
        return {cat: [] for cat in list(SKILL_TAXONOMY.keys()) + ["other"]}

    accepted_skills, _ = extract_skills_with_evidence(text, source_section="skills")

    categorized: Dict[str, List[str]] = {cat: [] for cat in SKILL_TAXONOMY.keys()}
    categorized["other"] = []

    for sk in accepted_skills:
        cat = sk.category
        if cat in categorized:
            categorized[cat].append(sk.canonical_name)
        else:
            categorized["other"].append(sk.canonical_name)

    for cat in categorized:
        categorized[cat].sort()

    return categorized
