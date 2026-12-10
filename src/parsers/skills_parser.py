"""
src/parsers/skills_parser.py
Deterministic technical skills extractor and categorizer with evidence tracking,
strict-case handling, transparent confidence scoring, and false-positive suppression.

Flow Role:
    Called from orchestrator (global SKILLS section), experience_parser, and projects_parser.
    1. Mask negative/aspirational/ambiguous/company contexts while logging low-confidence traps
    2. Match trigrams -> bigrams -> strict-case unigrams -> semantic capability phrases
    3. Ground snippets in O(N) pre-normalized raw_full_text corpus
    4. Return (accepted_skills, low_confidence_candidates)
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

# =========================================================================
# SECTION 1: Strict-Case Guards, Negative/Aspirational Filters & Semantic Rules
# =========================================================================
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
    "excel": {"Excel", "EXCEL"},
}

STRICT_IN_PROSE_ONLY: Set[str] = {"sql", "aws", "gcp", "tf", "drf", "rag", "llm", "excel"}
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

# Negative / exclusion clauses where mentioned technologies are explicitly NOT used
NEGATIVE_PATTERNS = [
    re.compile(
        r"\b(?:without\s+(?:using|any|relying\s+on|having)|"
        r"no\s+(?:prior\s+|practical\s+|hands[- ]on\s+)?experience\s+(?:with|in|of)|"
        r"not\s+using|never\s+used|did\s+not\s+use|didn'?t\s+use|"
        r"avoided|excluding|instead\s+of|rather\s+than|"
        r"lack(?:ing)?\s+(?:experience|knowledge)\s+(?:with|in|of))\b[^.;\n]*",
        re.IGNORECASE,
    ),
]

# Weak / ambiguous phrasing (e.g. 'authentication-related features', 'familiar with database-related concepts')
AMBIGUOUS_SKILL_PATTERNS = [
    re.compile(
        r"\b[a-z0-9+#.]+\s*-\s*(?:related|adjacent|like|esque)\b[^.;\n]*",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:familiar(?:ity)?\s+with\s+(?:[a-z]+\s+){0,2}(?:concepts|basics|fundamentals|theory)|"
        r"worked\s+(?:with|on)\s+[a-z0-9+#.-]+(?:\s+|-related\s+)(?:features|functionality|modules|concepts))\b[^.;\n]*",
        re.IGNORECASE,
    ),
]

# Non-skill alphabetic labels such as 'Project C', 'Section C', 'Grade C', 'Option A'
_NON_SKILL_LABEL_RE = re.compile(
    r"\b(?:project|section|grade|part|option|class|track|group|module|phase|appendix|tier|block|step|level|category|type)\s+[A-Za-z]\b",
    re.IGNORECASE,
)

# Controlled capability-level semantic extraction rules (never infer specific vendor tools)
SEMANTIC_CAPABILITY_RULES: List[Tuple[str, str, List[re.Pattern[str]]]] = [
    (
        "API Development",
        "frameworks_libraries",
        [
            re.compile(
                r"\b(?:created|built|developed|implemented|designed|exposed|wrote|architected)\s+"
                r"(?:[a-z]+\s+){0,3}(?:(?:rest(?:ful)?|http|web|backend|api)\s+)?endpoints?\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:created|built|developed|implemented|designed|exposed|architected)\s+"
                r"(?:a\s+|an\s+|the\s+)?(?:rest(?:ful)?\s+apis?|http\s+apis?|web\s+apis?|backend\s+apis?)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:backed\s+by|powered\s+by|served\s+(?:by|via)|exposing)\s+"
                r"(?:[a-z0-9.+#-]+\s+){1,2}(?:(?:rest(?:ful)?|http|web|backend)\s+)?apis?\b",
                re.IGNORECASE,
            ),
            re.compile(r"\b(?:rest(?:ful)?\s+api\s+endpoints?|api\s+endpoints?)\b", re.IGNORECASE),
        ],
    ),
    (
        "Authentication",
        "security",
        [
            re.compile(r"\buser\s+authentication\b", re.IGNORECASE),
            re.compile(
                r"\bauthentication\s+(?:and\s+authorization|system|flow|service|middleware|endpoints?)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:implemented|built|created|developed|added|designed|integrated|engineered|architected)\s+"
                r"(?:[a-z]+\s+){0,3}(?:authentication|auth\s+flow|role[- ]based\s+access\s+control|login\s+(?:and\s+)?(?:signup|registration|flows?)|session\s+management)\b",
                re.IGNORECASE,
            ),
            re.compile(r"\brole[- ]based\s+access\s+control\b", re.IGNORECASE),
        ],
    ),
    (
        "CI/CD",
        "cloud_devops",
        [
            re.compile(r"\bcontinuous\s+(?:integration|deployment|delivery)\b", re.IGNORECASE),
            re.compile(r"\bautomated\s+(?:build|deployment|release)\s+pipelines?\b", re.IGNORECASE),
        ],
    ),
    (
        "Unit Testing",
        "testing_qa",
        [
            re.compile(
                r"\b(?:wrote|built|implemented|added|created|automated|maintained)\b[^.;\n]{0,65}\bunit\s+tests?\b",
                re.IGNORECASE,
            ),
        ],
    ),
    (
        "Integration Testing",
        "testing_qa",
        [
            re.compile(
                r"\b(?:wrote|built|implemented|added|created)\s+(?:[a-z]+\s+){0,2}integration\s+tests?\b",
                re.IGNORECASE,
            ),
        ],
    ),
    (
        "QR Code Integration",
        "domain_specific",
        [
            re.compile(r"\b(?:using|via|with|based)\s+qr\s+codes?\b|\bqr[- ]based\b|\bqr\s+code\s+(?:scanning|generation|integration|attendance|check[- ]?in)\b", re.IGNORECASE),
        ],
    ),
    (
        "Database Management",
        "databases",
        [
            re.compile(r"\b(?:stores?|storing|persists?|persisting|manages?|managing|retriev(?:e|ing))\s+(?:[a-z]+\s+){0,3}(?:records?|data|entries)\s+(?:in|with|using)\b", re.IGNORECASE),
            re.compile(r"\b(?:database|db)\s+(?:schema|design|management|administration|migrations?)\b", re.IGNORECASE),
        ],
    ),
    (
        "Attendance Management Systems",
        "domain_specific",
        [
            re.compile(r"\battendance\s+management\b|\b(?:mark|track|record)\s+attendance\b", re.IGNORECASE),
        ],
    ),
    (
        "Dashboard Development",
        "frameworks_libraries",
        [
            re.compile(r"\b(?:admin|analytics|monitoring|management|interactive|reporting)\s+dashboard\b", re.IGNORECASE),
        ],
    ),
    (
        "Team Leadership",
        "soft_skills",
        [
            re.compile(r"\b(?:led|managed|headed|spearheaded|mentored|supervised)\s+(?:a\s+)?(?:team\s+of\s+\d+|(?:\d+\+?\s+)?(?:developers|engineers|members|interns|students))\b", re.IGNORECASE),
        ],
    ),
    (
        "Cross-Functional Collaboration",
        "soft_skills",
        [
            re.compile(r"\bcollaborat(?:ed|ing)\s+(?:closely\s+)?with\s+cross[- ]functional\s+teams?\b", re.IGNORECASE),
        ],
    ),
]

# Company names or titles that contain ambiguous tech keywords (e.g. "Go Corp", "Go Inc")
AMBIGUOUS_COMPANY_RE = re.compile(
    r"\b(?:Go|Docker|Git|Rust|Ruby|Spring|Excel)\s+(?:Corp(?:oration)?|Inc(?:\.|\b)|LLC|Ltd|Company|Technologies|Solutions|Group|Labs|Enterprises)\b",
    re.IGNORECASE,
)

# Ordinary English verb / preposition usage for "go" and "excel"
AMBIGUOUS_GO_VERB_RE = re.compile(
    r"\b(?:go\s+(?:to|for|with|into|through|live|ahead|beyond)|to\s+go|on\s+the\s+go|make\s+go|let'?s\s+go|"
    r"(?:to|will|can|should|must)\s+excel|excel\s+(?:at|in|as|beyond|with))\b",
    re.IGNORECASE,
)

# Tech-stack header / prefix indicators on the line
TECH_PREFIX_RE = re.compile(
    r"^(?:languages|programming\s+languages|frameworks|libraries|tools|technologies|"
    r"tech\s+stack|environment|databases|cloud|devops|machine\s+learning|ai\s*/\s*ml|"
    r"deep\s+learning|data\s+science|frontend|backend|platforms|core\s+competencies|technical)\s*[:\-–|]",
    re.IGNORECASE,
)

# Explicit non-technical / interpersonal subsection prefixes inside a SKILLS block
_NON_TECH_SKILL_PREFIX_RE = re.compile(
    r"^(?:soft|interpersonal|behavioral|behavioural|non[- ]?technical|"
    r"leadership(?:\s*(?:&|and)\s*soft)?|communication|personal)\s+"
    r"(?:skills?|competencies|traits|strengths)\s*[:\-–|]",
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


_WS_COLLAPSE_RE = re.compile(r"\s+")
_COMPILED_SEMANTIC_RULES: List[Tuple[str, str, re.Pattern[str]]] = [
    (
        sk,
        cat,
        re.compile("|".join(f"(?:{p.pattern})" for p in pats), re.IGNORECASE),
    )
    for sk, cat, pats in SEMANTIC_CAPABILITY_RULES
    if pats
]
_COMBINED_ASPIRATIONAL_RE = (
    re.compile("|".join(f"(?:{p.pattern})" for p in ASPIRATIONAL_PATTERNS), re.IGNORECASE)
    if ASPIRATIONAL_PATTERNS
    else None
)
_COMBINED_NEGATIVE_RE = (
    re.compile("|".join(f"(?:{p.pattern})" for p in NEGATIVE_PATTERNS), re.IGNORECASE)
    if NEGATIVE_PATTERNS
    else None
)
_COMBINED_AMBIGUOUS_SKILL_RE = (
    re.compile("|".join(f"(?:{p.pattern})" for p in AMBIGUOUS_SKILL_PATTERNS), re.IGNORECASE)
    if AMBIGUOUS_SKILL_PATTERNS
    else None
)


def _clean_text_for_skills(
    text: str,
    *,
    apply_negative: bool = True,
    apply_aspirational: bool = True,
    apply_ambiguous: bool = True,
) -> str:
    """
    Masks aspirational learning clauses, negative/exclusion clauses, ambiguous qualifiers,
    non-skill letter labels ('Project C', 'Grade C'), company entities, and ordinary English idioms.
    """
    if not text:
        return ""

    cleaned = AMBIGUOUS_COMPANY_RE.sub(" [COMPANY] ", text)
    cleaned = AMBIGUOUS_GO_VERB_RE.sub(" [VERB] ", cleaned)
    cleaned = _NON_SKILL_LABEL_RE.sub(" [LABEL] ", cleaned)
    if _KB_AMBIGUOUS_RE is not None:
        cleaned = _KB_AMBIGUOUS_RE.sub(" [PROSE] ", cleaned)

    if apply_negative:
        if _COMBINED_NEGATIVE_RE is not None and len(NEGATIVE_PATTERNS) == 1:
            cleaned = NEGATIVE_PATTERNS[0].sub(" [NEGATIVE] ", cleaned)
        else:
            for pat in NEGATIVE_PATTERNS:
                cleaned = pat.sub(" [NEGATIVE] ", cleaned)

    if apply_aspirational:
        if _COMBINED_ASPIRATIONAL_RE is not None and len(ASPIRATIONAL_PATTERNS) == 1:
            cleaned = ASPIRATIONAL_PATTERNS[0].sub(" [ASPIRATIONAL] ", cleaned)
        else:
            for pat in ASPIRATIONAL_PATTERNS:
                cleaned = pat.sub(" [ASPIRATIONAL] ", cleaned)

    if apply_ambiguous:
        if _COMBINED_AMBIGUOUS_SKILL_RE is not None:
            cleaned = _COMBINED_AMBIGUOUS_SKILL_RE.sub(" [AMBIGUOUS] ", cleaned)
        else:
            for pat in AMBIGUOUS_SKILL_PATTERNS:
                cleaned = pat.sub(" [AMBIGUOUS] ", cleaned)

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

for _sem_name, _sem_cat, _ in SEMANTIC_CAPABILITY_RULES:
    SKILL_CATEGORY_MAP.setdefault(_sem_name, _sem_cat)  # type: ignore[arg-type]
    SKILL_CATEGORY_MAP.setdefault(_sem_name.lower(), _sem_cat)  # type: ignore[arg-type]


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
    is_semantic: bool = False,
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
    - Semantic capability match defaults to contextual weight (capped <= 0.75)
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

    if is_semantic:
        # Semantic activity capabilities require context grounding and stay below explicit-list confidence
        score = min(0.75, max(0.55, score + 0.05))
    elif is_prose:
        score -= 0.20

    return max(0.0, min(1.0, round(score, 2)))


# =========================================================================
# SECTION 2: Corpus Grounding & Evidence-Tracked Extraction Pipeline
# Pipeline per line: trigrams -> bigrams -> unigrams -> semantic rules -> confidence split
# Next -> Accepted skills become technical_skills; low-confidence candidates route to unresolved_blocks.
# =========================================================================
def _is_grounded_in_corpus(evidence_text: str, raw_full_text: str, corpus_norm: Optional[str] = None) -> bool:
    """Validates that supporting snippet exists in the original document text when supplied."""
    if corpus_norm is None:
        if not raw_full_text or not raw_full_text.strip():
            return True
        corpus_norm = _WS_COLLAPSE_RE.sub(" ", raw_full_text.strip().lower())
    elif not corpus_norm:
        return True
    ev_norm = _WS_COLLAPSE_RE.sub(" ", evidence_text.strip().lower())
    return bool(ev_norm and ev_norm in corpus_norm)


def extract_skills_with_evidence(
    text: str,
    source_section: str = "skills",
    raw_full_text: str = "",
    page: Optional[int] = None,
    enable_semantic: Optional[bool] = None,
) -> Tuple[List[Skill], List[Skill]]:
    """
    Extracts skills along with textual evidence, match_type, and confidence scoring.
    Supports explicit, alias, semantic (capability-level), and unsupported classifications.
    Returns:
        (accepted_skills, low_confidence_candidates)
        where accepted_skills have confidence >= 0.45 and valid non-negative evidence.
    """
    if not text or not text.strip():
        return [], []

    sec_lower = (source_section or "").lower()
    use_semantic = (
        enable_semantic
        if enable_semantic is not None
        else (sec_lower in ("projects", "experience", "work_history"))
    )

    # Pre-normalize full corpus once per call (O(N) instead of O(K * N))
    corpus_norm = (
        _WS_COLLAPSE_RE.sub(" ", raw_full_text.strip().lower())
        if (raw_full_text and raw_full_text.strip())
        else ""
    )

    # Check for aspirational, negative, or ambiguous contexts prior to cleaning using combined regexes
    has_aspirational_global = bool(_COMBINED_ASPIRATIONAL_RE and _COMBINED_ASPIRATIONAL_RE.search(text))
    has_negative_global = bool(_COMBINED_NEGATIVE_RE and _COMBINED_NEGATIVE_RE.search(text))
    has_ambiguous_global = bool(_COMBINED_AMBIGUOUS_SKILL_RE and _COMBINED_AMBIGUOUS_SKILL_RE.search(text))

    sanitized_text = _clean_text_for_skills(
        text,
        apply_negative=has_negative_global,
        apply_aspirational=has_aspirational_global,
        apply_ambiguous=has_ambiguous_global,
    )
    sanitized_lines = sanitized_text.splitlines()

    # Intermediate candidate records keyed by canonical_name
    candidate_records: Dict[str, dict] = {}
    low_confidence_records: Dict[str, dict] = {}

    lines = text.splitlines()

    for line_idx, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue
        if sec_lower in ("skills", "technical_skills") and _NON_TECH_SKILL_PREFIX_RE.match(line):
            continue

        clean_line = sanitized_lines[line_idx] if line_idx < len(sanitized_lines) else ""
        line_has_prefix = bool(TECH_PREFIX_RE.search(line))
        line_is_prose = line.count(" ") > 10 and not any(d in line for d in (",", "|", "•", "·", ";"))
        line_lower_cache: Optional[str] = None
        line_grounded_cache: Optional[bool] = None

        # Capture aspirational / negative / ambiguous skills into low-confidence unsupported pool
        for flag, pats in (
            (has_negative_global, NEGATIVE_PATTERNS),
            (has_aspirational_global, ASPIRATIONAL_PATTERNS),
            (has_ambiguous_global, AMBIGUOUS_SKILL_PATTERNS),
        ):
            if not flag:
                continue
            for pat in pats:
                for neg_m in pat.finditer(line):
                    neg_text = neg_m.group(0)
                    for neg_tm in TOKEN_FIND_RE.finditer(neg_text):
                        tok = neg_tm.group(0).rstrip(".")
                        tok_lower = tok.lower()
                        if tok_lower in CANONICAL_SKILL_MAP:
                            c_name = CANONICAL_SKILL_MAP[tok_lower]
                            if c_name not in low_confidence_records:
                                ev = SkillEvidence(
                                    text=line,
                                    source_section=source_section,
                                    match_type="unsupported",
                                    page=page,
                                    start=neg_m.start() + neg_tm.start(),
                                    end=neg_m.start() + neg_tm.end(),
                                )
                                conf_val = (
                                    0.20 if pats is NEGATIVE_PATTERNS
                                    else (0.25 if pats is ASPIRATIONAL_PATTERNS else 0.35)
                                )
                                low_confidence_records[c_name] = {
                                    "canonical_name": c_name,
                                    "category": _categorize_skill(c_name),
                                    "confidence": conf_val,
                                    "evidence": [ev],
                                }

        # Tokenize sanitized line without false positives from negative/aspirational/company/verb masks
        line_tokens: List[Tuple[str, int, int]] = []
        for match in TOKEN_FIND_RE.finditer(clean_line):
            raw_t = match.group(0).rstrip(".")
            if raw_t:
                line_tokens.append((raw_t, match.start(), match.end()))

        n = len(line_tokens)
        consumed: Set[int] = set()

        def _record_match(
            c_name: str,
            raw_tok: str,
            s_start: int,
            s_end: int,
            is_alias: bool,
            match_type: str = "explicit",
        ):
            nonlocal line_lower_cache, line_grounded_cache
            conf = _compute_confidence(
                canonical_name=c_name,
                raw_token=raw_tok,
                source_section=source_section,
                line_has_prefix=line_has_prefix,
                is_prose=line_is_prose,
                is_negative_context=False,
                is_exact_alias=is_alias,
                is_semantic=(match_type == "semantic"),
            )

            # Align offsets back onto raw `line` when possible (lazy cached line.lower())
            if line_lower_cache is None:
                line_lower_cache = line.lower()
            real_start = line_lower_cache.find(raw_tok.lower())
            if real_start != -1:
                ev_start, ev_end = real_start, real_start + len(raw_tok)
            else:
                ev_start, ev_end = s_start, s_end

            if line_grounded_cache is None:
                line_grounded_cache = _is_grounded_in_corpus(line, raw_full_text, corpus_norm=corpus_norm)
            grounded = line_grounded_cache
            final_match_type = match_type if grounded else "unsupported"
            if not grounded:
                if c_name not in low_confidence_records:
                    ev = SkillEvidence(
                        text=line,
                        source_section=source_section,
                        match_type="unsupported",
                        page=page,
                        start=ev_start,
                        end=ev_end,
                    )
                    low_confidence_records[c_name] = {
                        "canonical_name": c_name,
                        "category": _categorize_skill(c_name),
                        "confidence": 0.25,
                        "evidence": [ev],
                    }
                return

            ev = SkillEvidence(
                text=line,
                source_section=source_section,
                match_type=final_match_type,  # type: ignore[arg-type]
                page=page,
                start=ev_start,
                end=ev_end,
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
                    # Avoid identical duplicate evidence entries on same span
                    if not any(
                        e.text == ev.text and e.start == ev.start and e.match_type == ev.match_type
                        for e in rec["evidence"]
                    ):
                        rec["evidence"].append(ev)

        # Step 1: Trigrams
        for i in range(n - 2):
            t0, s_start, _ = line_tokens[i]
            t1, _, _ = line_tokens[i + 1]
            t2, _, s_end = line_tokens[i + 2]
            phrase = f"{t0} {t1} {t2}".lower()
            if phrase in CANONICAL_SKILL_MAP:
                c_name = CANONICAL_SKILL_MAP[phrase]
                m_type = "alias" if phrase != c_name.lower() else "explicit"
                _record_match(c_name, phrase, s_start, s_end, is_alias=True, match_type=m_type)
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
                m_type = "alias" if matched_phrase != c_name.lower() else "explicit"
                _record_match(c_name, matched_phrase, s_start, s_end, is_alias=True, match_type=m_type)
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
                m_type = "alias" if is_alias_match else "explicit"
                _record_match(c_name, token, s_start, s_end, is_alias=is_alias_match, match_type=m_type)

        # Step 4: Controlled Semantic Capability Extraction on sanitized prose (single combined regex per skill)
        if use_semantic and clean_line.strip():
            for sem_skill, _sem_cat, combined_pat in _COMPILED_SEMANTIC_RULES:
                sem_m = combined_pat.search(clean_line)
                if sem_m:
                    matched_span_text = sem_m.group(0)
                    _record_match(
                        sem_skill,
                        matched_span_text,
                        sem_m.start(),
                        sem_m.end(),
                        is_alias=False,
                        match_type="semantic",
                    )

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


def aggregate_candidate_skills(
    *,
    skills_text: str = "",
    projects: Optional[List[Any]] = None,
    experience: Optional[List[Any]] = None,
    certifications: Optional[List[str]] = None,
    raw_full_text: str = "",
) -> Tuple[List[Skill], List[Skill]]:
    """
    Centralized multi-source skill aggregation across technical_skills, projects,
    experience, and certifications. Deduplicates by canonical name, merges all
    supporting SkillEvidence records, and tags extraction_type ('explicit' vs 'inferred').
    """
    merged: Dict[str, Skill] = {}
    low_conf_merged: Dict[str, Skill] = {}

    def _absorb(
        skills: List[Skill],
        low_skills: List[Skill],
        source_label: str,
        source_name: Optional[str] = None,
    ) -> None:
        for sk in skills:
            key = sk.canonical_name.lower()
            tagged_evs: List[SkillEvidence] = []
            for ev in sk.evidence:
                ext_type = "inferred" if ev.match_type == "semantic" else "explicit"
                tagged_evs.append(
                    SkillEvidence(
                        text=ev.text,
                        source_section=ev.source_section or source_label,
                        source_name=ev.source_name or source_name,
                        match_type=ev.match_type,
                        extraction_type=ext_type,  # type: ignore[arg-type]
                        page=ev.page,
                        start=ev.start,
                        end=ev.end,
                    )
                )
            if key not in merged:
                merged[key] = Skill(
                    canonical_name=sk.canonical_name,
                    category=sk.category,
                    confidence=sk.confidence,
                    evidence=tagged_evs,
                    proficiency="unknown",
                )
            else:
                existing = merged[key]
                existing.confidence = max(existing.confidence, sk.confidence)
                for tev in tagged_evs:
                    if not any(
                        e.text == tev.text and e.source_section == tev.source_section and e.source_name == tev.source_name
                        for e in existing.evidence
                    ):
                        existing.evidence.append(tev)

        for lsk in low_skills:
            lkey = lsk.canonical_name.lower()
            if lkey not in merged and lkey not in low_conf_merged:
                low_conf_merged[lkey] = lsk

    # 1. Explicit Technical Skills section
    if skills_text and skills_text.strip():
        acc, low = extract_skills_with_evidence(
            skills_text,
            source_section="technical_skills",
            raw_full_text=raw_full_text or skills_text,
            enable_semantic=False,
        )
        _absorb(acc, low, "technical_skills")

    # 2. Projects (explicit technologies + body bullets/features, never title-only guessing)
    for proj in projects or []:
        p_name = getattr(proj, "name", None) or getattr(proj, "title", None)
        body_parts: List[str] = []
        for field_name in ("features", "implementation_details", "contributions", "achievements"):
            vals = getattr(proj, field_name, None) or []
            body_parts.extend(str(v) for v in vals if v)
        if getattr(proj, "description", None):
            body_parts.append(str(proj.description))
        body_text = "\n".join(body_parts)
        if body_text.strip():
            acc, low = extract_skills_with_evidence(
                body_text,
                source_section="project",
                raw_full_text=raw_full_text or body_text,
                enable_semantic=True,
            )
            _absorb(acc, low, "project", source_name=p_name)

        # Also absorb explicitly validated project.technologies
        proj_techs = getattr(proj, "technologies", None) or []
        if proj_techs:
            tech_blob = ", ".join(str(t) for t in proj_techs if t)
            acc_t, low_t = extract_skills_with_evidence(
                tech_blob,
                source_section="project",
                raw_full_text=raw_full_text or tech_blob,
                enable_semantic=False,
            )
            _absorb(acc_t, low_t, "project", source_name=p_name)

    # 3. Experience (responsibilities + achievements + explicit technologies)
    for exp in experience or []:
        comp_name = getattr(exp, "company", None) or getattr(exp, "organization", None)
        exp_parts: List[str] = []
        for field_name in ("responsibilities", "achievements"):
            vals = getattr(exp, field_name, None) or []
            exp_parts.extend(str(v) for v in vals if v)
        if getattr(exp, "description", None):
            exp_parts.append(str(exp.description))
        exp_body = "\n".join(exp_parts)
        if exp_body.strip():
            acc, low = extract_skills_with_evidence(
                exp_body,
                source_section="experience",
                raw_full_text=raw_full_text or exp_body,
                enable_semantic=True,
            )
            _absorb(acc, low, "experience", source_name=comp_name)

        exp_techs = getattr(exp, "technologies", None) or []
        if exp_techs:
            tech_blob = ", ".join(str(t) for t in exp_techs if t)
            acc_t, low_t = extract_skills_with_evidence(
                tech_blob,
                source_section="experience",
                raw_full_text=raw_full_text or tech_blob,
                enable_semantic=False,
            )
            _absorb(acc_t, low_t, "experience", source_name=comp_name)

    # 4. Certifications
    if certifications:
        cert_blob = "\n".join(str(c) for c in certifications if c)
        if cert_blob.strip():
            acc, low = extract_skills_with_evidence(
                cert_blob,
                source_section="certification",
                raw_full_text=raw_full_text or cert_blob,
                enable_semantic=False,
            )
            _absorb(acc, low, "certification")

    accepted = sorted(merged.values(), key=lambda s: s.canonical_name)
    low_list = sorted(low_conf_merged.values(), key=lambda s: s.canonical_name)
    return accepted, low_list
