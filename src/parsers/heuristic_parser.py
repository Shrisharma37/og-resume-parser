"""
Consolidated heuristic parser routing canonical sections to domain extractors,
plus knowledge-base-backed profile, name, location, summary, and social-URL extraction.

Flow Role:
    orchestrator.parse() [Step 3]
      -> extract_profile() (name, phone, location, email, LinkedIn/GitHub/portfolio URLs)
      -> clean_summary_text(), extract_education(), extract_list_items() (certs/achievements)
    Outputs assemble into ResumeOutput before validation & optional AI repair.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from src.parsers.education_parser import parse_education_section
from src.parsers.experience_parser import parse_experience as _parse_experience
from src.parsers.knowledge_base import load_knowledge_base
from src.parsers.projects_parser import parse_projects as _parse_projects
from src.parsers.skills_parser import extract_skills
from src.schemas import EducationItem, Experience, Profile, Project
from src.validation.profile_validator import (
    normalize_whitespace_name,
    validate_full_name,
    validate_github_url,
    validate_linkedin_url,
)

# =========================================================================
# SECTION 1: Profile Knowledge Base Rules, Phone & Identity Regexes
# =========================================================================
_KB = load_knowledge_base()
_PROFILE_KB = _KB.get("profile_rules", {})
_LOC_KB = _PROFILE_KB.get("location_patterns", {})
_SOCIAL_KB = _PROFILE_KB.get("social_and_portfolio_rules", {})

PHONE_PATTERNS = [
    re.compile(r"(?:\+?91[-.\s]?)?[6-9]\d{4}[-.\s]?\d{5}(?=\D|$)"),
    re.compile(r"(?:\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}(?=\D|$)"),
    # International +country_code format (e.g. +1-555-0141, +34 612345678, +44 20 7946 0958, +61 4 1234 5678)
    re.compile(r"(?<![A-Za-z0-9./+])\+\d{1,3}[-.\s]+(?:\(?\d{1,5}\)?[-.\s]*){1,4}\d{3,6}(?=\D|$)"),
    re.compile(r"(?<!\d)[6-9]\d{9}(?=\D|$)"),
    re.compile(r"(?<!\d)\d{3}[-.\s]\d{3}[-.\s]\d{4}(?=\D|$)"),
]

YEAR_RANGE_RE = re.compile(r"\b(?:19|20)\d{2}\s*[-–—/]\s*(?:19|20|\d{2})\d{2}\b")
GRADE_CONTEXT_WORDS = (
    "cgpa", "gpa", "batch", "score", "%", "class xii", "class x", "grade", "percentage"
)
HEADER_TITLE_WORDS = tuple(_PROFILE_KB.get("non_name_lines_keywords", [
    "resume", "curriculum vitae", "cv", "bio-data", "profile", "portfolio"
]))
_NON_NAME_SET = {w.lower() for w in HEADER_TITLE_WORDS}

_INSTITUTION_NAME_KEYWORDS = {
    "college", "university", "institute", "institution", "school", "academy",
    "polytechnic", "technology", "engineering", "campus", "department", "faculty",
    "vidyalaya", "vidyapith", "kendra", "trust", "society",
}

_ROLE_OR_DEGREE_KEYWORDS = {
    "student", "candidate", "fresher", "developer", "engineer", "intern",
    "b.tech", "m.tech", "btech", "mtech", "bca", "mca", "b.sc", "m.sc", "bsc", "msc",
    "b.e", "m.e", "b.a", "m.a", "ph.d", "phd", "graduate", "undergraduate",
}

_LOC_REGEXES = [re.compile(pat) for pat in _LOC_KB.get("regexes", [])]
_US_STATE_CODES = set(_LOC_KB.get("us_state_codes", []))
_GLOBAL_PLACE_SET = {p.lower() for p in _LOC_KB.get("global_place_indicators", [])}
_LOC_NEGATIVE_CONTEXTS = tuple(w.lower() for w in _LOC_KB.get("negative_contexts", []))

_EXCLUDED_URL_RES = [
    re.compile(pat, re.IGNORECASE) for pat in _SOCIAL_KB.get("excluded_url_patterns", [])
]
_BARE_HANDLE_RULES = [
    (re.compile(rule["pattern"]), rule["output"])
    for rule in _SOCIAL_KB.get("bare_handle_normalizers", [])
]


def _clean_url(url: Optional[str]) -> Optional[str]:
    """Strips trailing punctuation commonly attached to URLs in plain text."""
    if not url:
        return None
    return re.sub(r"[.,;:!?)>\"'\s]+$", "", url.strip())


def _is_excluded_url(url: str) -> bool:
    return any(pat.search(url) for pat in _EXCLUDED_URL_RES)


# =========================================================================
# SECTION 2: Phone, Location & Social URL Deterministic Extractors
# =========================================================================
def _extract_phone(text: str) -> Optional[str]:
    """
    Extracts a valid telephone number while strictly rejecting date ranges
    (e.g., '2022 - 2026') and academic grades/batches (e.g., '2019-2023 (8.2/10)').
    """
    if not text:
        return None

    for line in text.splitlines():
        line_clean = line.strip()
        if not line_clean:
            continue

        for pat in PHONE_PATTERNS:
            for match in pat.finditer(line_clean):
                candidate = match.group(0).strip()
                if YEAR_RANGE_RE.search(candidate):
                    continue
                # Reject IPv4/dotted version sequences and slash-delimited dates
                if re.fullmatch(r"\+?\d+\.\d+\.\d+(?:\.\d+)?", candidate):
                    continue
                if re.fullmatch(r"\+?(?:19|20)\d{2}[-.\s]\d{1,2}[-.\s]\d{1,2}", candidate):
                    continue
                end_idx = match.end()
                start_idx = match.start()
                if start_idx > 0 and line_clean[start_idx - 1] in ("/", "."):
                    continue
                if end_idx < len(line_clean) and line_clean[end_idx] in ("/", "%"):
                    continue
                digits = re.sub(r"\D", "", candidate)
                # Discard 8-digit strings that look like year spans e.g. 20192023
                if len(digits) == 8 and (digits.startswith("19") or digits.startswith("20")):
                    continue
                min_digits = 8 if candidate.startswith("+") else 10
                if min_digits <= len(digits) <= 15:
                    return candidate
    return None


_SECTION_HEADER_WORDS = {
    "summary", "objective", "career objective", "professional summary",
    "education", "academics", "academic background", "qualifications",
    "experience", "work experience", "professional experience", "employment",
    "projects", "key projects", "academic projects", "personal projects", "key initiatives",
    "skills", "technical skills", "core competencies", "technologies",
    "certifications", "certificates", "achievements", "awards", "honors",
    "publications", "languages", "volunteering", "interests", "hobbies",
}


def _is_non_name_line(line: str) -> bool:
    lower = line.lower().strip().rstrip(":")
    if lower in _NON_NAME_SET or lower in _SECTION_HEADER_WORDS:
        return True
    tokens = set(re.findall(r"\b[a-zA-Z.]+\b", lower))
    if tokens & _INSTITUTION_NAME_KEYWORDS:
        return True
    if tokens & _ROLE_OR_DEGREE_KEYWORDS:
        return True
    # Reject headline phrases like "Senior Software Engineer | Python" or "Open to Work"
    parts = [p.strip().lower() for p in re.split(r"[|,•/]", line) if p.strip()]
    if parts and all(p in _NON_NAME_SET or p in _SECTION_HEADER_WORDS for p in parts):
        return True
    for kw in ("curriculum vitae", "open to work", "seeking ", "email:", "phone:", "location:", "address:"):
        if kw in lower:
            return True
    return False


def _clean_email(email: Optional[str]) -> Optional[str]:
    if not email:
        return None
    cleaned = email.strip().strip("<>()[]\"',;")
    # Strip glued degree/trailing keywords after known email providers
    # e.g. candidate.demo@gmail.comb.tech -> candidate.demo@gmail.com
    match = re.search(
        r"^([A-Za-z0-9._%+-]+@(?:gmail|yahoo|outlook|hotmail|icloud|protonmail)\.com)(?:[a-zA-Z0-9._-]*)$",
        cleaned,
        re.IGNORECASE,
    )
    if match:
        return match.group(1).lower()

    tld_match = re.search(
        r"^([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(?:com|org|net|edu|gov|io|ai|in|co\.in|ac\.in|edu\.in))([a-zA-Z.]+)?$",
        cleaned,
        re.IGNORECASE,
    )
    if tld_match:
        return tld_match.group(1).lower()

    return cleaned.lower()


def _normalize_person_name_case(name: str) -> str:
    """Converts ALL-CAPS or messy-spaced person names into clean Title Case while preserving mixed case."""
    cleaned = re.sub(r"\s+", " ", name.strip())
    if cleaned.isupper():
        return " ".join(w.capitalize() for w in cleaned.split())
    return cleaned


def _trim_non_letter_edges(text: str) -> str:
    """Trims leading/trailing non-letter characters while preserving all Unicode letters and combining marks."""
    s = unicodedata.normalize("NFC", text.strip())
    start = 0
    end = len(s)
    while start < end and not unicodedata.category(s[start]).startswith(("L", "M")):
        start += 1
    while end > start and not unicodedata.category(s[end - 1]).startswith(("L", "M")):
        end -= 1
    return s[start:end]


_SOCIAL_URL_STRIP_RE = re.compile(
    r"(?:https?://)?(?:www\.|[a-z]{2,3}\.)?(?:linkedin|github)\.com/\S+|https?://\S+|www\.\S+",
    re.IGNORECASE,
)


def _extract_name_from_mixed_line(line: str) -> Optional[str]:
    """
    Recovers a candidate name when PDF layout glues phone numbers, icons (#), emails,
    or social profile URLs (with or without https://) onto the name line.
    Never guesses or salvages malformed single-token names like 'User@123' or 'Dev123'.
    """
    lower = line.lower()
    has_glued_contact = bool(
        "@" in line
        or "http" in lower
        or "www." in lower
        or "linkedin.com/" in lower
        or "github.com/" in lower
        or re.search(r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3,5}\)?[-.\s]?\d{3,5}[-.\s]?\d{4,6}", line)
    )
    if not has_glued_contact:
        return None

    stripped = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\S*", " ", line)
    stripped = _SOCIAL_URL_STRIP_RE.sub(" ", stripped)
    stripped = re.sub(r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{2,5}\)?[-.\s]?\d{3,5}[-.\s]?\d{4,6}", " ", stripped)
    for seg in re.split(r"[#|•·/]", stripped):
        cand = normalize_whitespace_name(_trim_non_letter_edges(seg))
        if not cand or len(cand) < 3 or len(cand) > 60:
            continue
        words = cand.split()
        if not (2 <= len(words) <= 5):
            continue
        if _is_non_name_line(cand):
            continue
        if validate_full_name(cand).is_valid:
            return _normalize_person_name_case(cand)
    return None


_HEADLINE_ROLE_TOKENS = _ROLE_OR_DEGREE_KEYWORDS | {
    "senior", "junior", "lead", "principal", "staff", "associate", "analyst",
    "scientist", "architect", "manager", "consultant", "specialist", "coordinator",
    "researcher", "fellow", "ml", "ai", "nlp", "backend", "frontend", "fullstack",
    "full-stack", "devops", "cloud", "software", "data", "product", "ui", "ux",
}


def _extract_name_with_role_delimiter(line: str) -> Optional[str]:
    """
    Extracts a leading candidate name from header taglines like 'Ananya Nair | ML & NLP Engineer'
    or 'Alex Mercer — Senior Backend Engineer', while rejecting role-only or school headers.
    """
    segments = [s.strip() for s in re.split(r"\s*(?:\||•|·|—|–|\s-\s)\s*", line) if s.strip()]
    if len(segments) < 2:
        return None

    head = segments[0]
    if any(ch in head for ch in ("@", "/", "\\", ",")) or any(ch.isdigit() for ch in head):
        return None
    if _is_non_name_line(head):
        return None
    head_tokens = set(re.findall(r"\b[a-zA-Z]+\b", head.lower()))
    if head_tokens & {"corp", "corporation", "inc", "llc", "ltd", "labs", "solutions", "services", "enterprises", "group", "systems"}:
        return None

    head_cleaned = normalize_whitespace_name(head)
    words = head_cleaned.split()
    if not (2 <= len(words) <= 4):
        return None
    if not validate_full_name(head_cleaned).is_valid:
        return None

    # Trailing segments must look like a role/headline tagline or contact metadata
    trailing = " ".join(segments[1:]).lower()
    trailing_tokens = set(re.findall(r"[a-zA-Z.-]+", trailing))
    has_headline_or_contact = bool(
        (trailing_tokens & _HEADLINE_ROLE_TOKENS)
        or "@" in trailing
        or "linkedin.com/" in trailing
        or "github.com/" in trailing
        or re.search(r"\d{3,}", trailing)
    )
    if not has_headline_or_contact:
        return None

    # Guard against two-part section or skill lists (e.g. 'Skills | Python')
    head_skills = extract_skills(head_cleaned)
    if any(bool(v) for v in head_skills.values()):
        return None

    return _normalize_person_name_case(head_cleaned)


def _extract_name(header: str) -> Optional[str]:
    """
    Extracts candidate name from header lines by avoiding section titles, institutions,
    and contact lines, validating extracted candidates against strict Unicode name rules.
    Returns None rather than guessing if no valid name candidate is present.
    """
    lines = [line.strip() for line in header.splitlines() if line.strip()]
    for line in lines:
        lower = line.lower()
        if lower.rstrip(":") in _SECTION_HEADER_WORDS:
            break  # Do not scan past top profile header into section bodies
        delimited_name = _extract_name_with_role_delimiter(line)
        if delimited_name:
            return delimited_name
        if _is_non_name_line(line) and "@" not in line and not any(ch.isdigit() for ch in line):
            continue
        if (
            "@" in line
            or "http" in lower
            or "www." in lower
            or "linkedin.com/" in lower
            or "github.com/" in lower
            or "linkedin" in lower
            or "github" in lower
            or len(re.findall(r"\d", line)) >= 5
        ):
            recovered = _extract_name_from_mixed_line(line)
            if recovered:
                return recovered
            continue
        if _is_non_name_line(line):
            continue
        cleaned_line = normalize_whitespace_name(line)
        if not cleaned_line or len(cleaned_line.split()) > 5:
            continue
        if validate_full_name(cleaned_line).is_valid:
            return _normalize_person_name_case(cleaned_line)

    # Secondary pass across initial lines without hard section-word stop
    for line in lines[:8]:
        if line.lower().rstrip(":") in _SECTION_HEADER_WORDS:
            break
        if _is_non_name_line(line) and "@" not in line and not any(ch.isdigit() for ch in line):
            continue
        recovered = _extract_name_from_mixed_line(line)
        if recovered:
            return recovered

    return None


def _extract_location(header: str) -> Optional[str]:
    """Extracts candidate location from top contact lines while rejecting school/company lines."""
    if not header:
        return None

    top_lines = [ln.strip() for ln in header.splitlines() if ln.strip()][:12]
    for line in top_lines:
        lower = line.lower()
        if any(neg in lower for neg in _LOC_NEGATIVE_CONTEXTS):
            continue

        # Check explicit Location: / Based in: label and structured City, State/Country regexes
        for pat in _LOC_REGEXES:
            m = pat.search(line)
            if m:
                val = m.group(0) if pat.pattern.startswith("(?i)\\b(remote") else (
                    m.group(0) if m.lastindex and m.lastindex >= 2 else m.group(1)
                )
                val = re.sub(r"^(?:location|based\s+in|located\s+in|address)\s*[:\-]\s*", "", val, flags=re.I)
                val = val.strip(" ,|•")
                if val and "@" not in val and "http" not in val.lower():
                    return val

        # Check segments separated by pipes or bullets (e.g. "john@x.com | Bhopal, India | +91...")
        for seg in re.split(r"[|•·]", line):
            seg_clean = seg.strip()
            if not seg_clean or "@" in seg_clean or "http" in seg_clean.lower():
                continue
            if re.search(r"\d{5,}", seg_clean):
                continue
            seg_lower = seg_clean.lower()
            # City, ST (US) or City, Known Place
            if re.match(r"^[A-Z][A-Za-z .'-]+,\s*[A-Z]{2}$", seg_clean):
                state = seg_clean.split(",")[-1].strip()
                if state in _US_STATE_CODES:
                    return seg_clean
            if "," in seg_clean and any(place in seg_lower for place in _GLOBAL_PLACE_SET):
                return seg_clean
            if seg_lower in _GLOBAL_PLACE_SET:
                return seg_clean

    return None


def _classify_urls(raw_text: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Extracts and classifies LinkedIn, GitHub personal profile, and portfolio URLs cleanly.
    Supports URLs with or without https:// and ignores repository links or prose mentions.
    """
    if not raw_text:
        return None, None, None

    http_urls = [_clean_url(u) for u in re.findall(r"https?://[^\s,;)\]>\"']+", raw_text, re.I)]
    bare_social_urls = [
        _clean_url(u)
        for u in re.findall(
            r"(?<![A-Za-z0-9.@/])(?:(?:www|[a-z]{2,3})\.)?(?:linkedin|github)\.com/[^\s,;)\]>\"']+",
            raw_text,
            re.I,
        )
    ]

    candidates: List[str] = []
    seen_cands = set()
    for u in http_urls + bare_social_urls:
        if u and not _is_excluded_url(u) and u not in seen_cands:
            seen_cands.add(u)
            candidates.append(u)

    linkedin_url: Optional[str] = None
    github_url: Optional[str] = None
    portfolio_url: Optional[str] = None

    for u in candidates:
        li_res = validate_linkedin_url(u)
        if li_res.is_valid and li_res.normalized_value:
            if not linkedin_url:
                linkedin_url = li_res.normalized_value
            continue

        gh_res = validate_github_url(u)
        if gh_res.is_valid and gh_res.normalized_value:
            if not github_url:
                github_url = gh_res.normalized_value
            continue

        low = u.lower()
        if "linkedin.com" not in low and "github.com" not in low and low.startswith(("http://", "https://")) and not portfolio_url:
            portfolio_url = u

    # Normalize explicit bare handles e.g. "LinkedIn: john-doe" if full URL wasn't present
    if not linkedin_url or not github_url:
        for pat, template in _BARE_HANDLE_RULES:
            m = pat.search(raw_text)
            if m:
                handle = m.group(1).strip().strip("/")
                formatted = template.format(handle=handle)
                if "linkedin" in template and not linkedin_url:
                    li_res = validate_linkedin_url(formatted)
                    if li_res.is_valid:
                        linkedin_url = li_res.normalized_value
                elif "github" in template and not github_url:
                    gh_res = validate_github_url(formatted)
                    if gh_res.is_valid:
                        github_url = gh_res.normalized_value

    return linkedin_url, github_url, portfolio_url


# =========================================================================
# SECTION 3: Public Section & Profile Assembly Helpers
# Next -> Orchestrator merges these with experience/project/skill extractors.
# =========================================================================
def clean_summary_text(summary_text: Optional[str]) -> Optional[str]:
    """Cleans a segmented summary/objective section into a concise bio string."""
    if not summary_text or not summary_text.strip():
        return None
    lines = []
    for ln in summary_text.splitlines():
        clean = re.sub(r"^([•\-\*▪\u2022\u2013\u2014]|\(cid:\d+\))\s*", "", ln).strip()
        if clean and not re.fullmatch(r"https?://\S+", clean, re.I):
            lines.append(clean)
    joined = " ".join(lines).strip()
    return joined if len(joined) >= 15 else None


def extract_education(text: str) -> List[EducationItem]:
    """Compatible education extraction interface for the orchestrator."""
    return parse_education_section(text or "")


def extract_profile(raw_text: str, header_text: Optional[str] = None) -> Profile:
    """Best-effort profile extraction from top-of-resume text."""
    header = (header_text or raw_text or "").strip()
    full_name = _extract_name(header)
    location = _extract_location(header)

    email_match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", raw_text or "")
    email_raw = email_match.group(0) if email_match else None
    email_clean = _clean_email(email_raw)
    phone = _extract_phone(raw_text or "")
    linkedin_url, github_url, portfolio_url = _classify_urls(raw_text or "")

    return Profile(
        full_name=full_name,
        email=email_clean,
        phone=phone,
        location=location,
        linkedin_url=linkedin_url,
        github_url=github_url,
        portfolio_url=portfolio_url,
    )


def extract_list_items(text: str) -> List[str]:
    """
    Extracts list-based items such as certifications or achievements,
    filtering out embedded hyperlinks, mailto addresses, and link headers.
    """
    if not text:
        return []
    items = []
    for line in text.splitlines():
        clean = re.sub(r"^([•·\-\*▪\u2022\u2013\u2014]|\(cid:\d+\)|[\d\.)\s])+", "", line).strip()
        if not clean:
            continue
        low = clean.lower()
        if low.startswith(("embedded links", "links:", "http://", "https://", "mailto:", "www.")):
            continue
        if re.fullmatch(r"(?:https?://|mailto:|www\.)\S+", clean, re.IGNORECASE):
            continue
        items.append(clean)
    return items


_CERT_BULLET_RE = re.compile(
    r"^\s*(?:[•·\-\*▪◦►▶✔✓\u2022\u2013\u2014]|\(cid:\d+\)|\d{1,2}[\.\)])\s*"
)
_CERT_META_CONT_RE = re.compile(
    r"^(?:issued?(?:\s+(?:by|on|in))?|issuer|issuing\s+org(?:anization)?|credential\s*(?:id|url)?|"
    r"cert(?:ificate)?\s*(?:id|url)|valid\s+(?:until|till|from|thru)|expir(?:es|ation)|"
    r"verify(?:\s+at)?|score|grade|by\s+[A-Z]|from\s+[A-Z]|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+(?:19|20)\d{2}|"
    r"(?:19|20)\d{2}(?:\s*[-–—]\s*(?:19|20)\d{2})?)\b",
    re.IGNORECASE,
)
_CERT_ONLY_ISSUER_RE = re.compile(
    r"^(?:nasscom(?:\s+futureskills(?:\s+prime)?)?|coursera|udemy|edx|nptel|cisco(?:\s+networking\s+academy)?|"
    r"servicenow|aws|amazon\s+web\s+services|google(?:\s+cloud)?|microsoft|ibm|meta|oracle|hackerrank|"
    r"freecodecamp|great\s+learning|simplilearn|linkedin\s+learning|postman|mongodb|databricks|snowflake|"
    r"infosys(?:\s+springboard)?|tcs(?:\s+ion)?|deeplearning\.ai|kaggle|pluralsight|comptia|red\s+hat|nvidia)"
    r"(?:\s*[·|\-–—,(].*)?$",
    re.IGNORECASE,
)


def extract_certification_items(text: str) -> List[str]:
    """
    Extracts certification records cleanly, merging wrapped multi-line PDF descriptions,
    credential IDs, dates, standalone issuer lines, and verification URLs into single items
    without dropping valid certifications or creating fake split fragments.
    """
    if not text:
        return []

    items: List[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue

        has_bullet = bool(_CERT_BULLET_RE.match(stripped))
        clean = _CERT_BULLET_RE.sub("", stripped).strip()
        if not clean:
            continue

        low = clean.lower()
        if low.startswith(("embedded links", "links:", "mailto:")):
            continue

        # Attach credential / verification URLs to the previous certification instead of discarding
        if re.fullmatch(r"(?:credential\s*url\s*[:\-]?\s*)?(?:https?://|www\.)\S+", clean, re.IGNORECASE):
            if items and "linkedin.com" not in low and "github.com" not in low:
                items[-1] = f"{items[-1]} | {clean}"
            continue

        # If this line is NOT a new bullet item and clearly continues the previous cert
        if items and not has_bullet:
            prev_low = items[-1].lower()
            is_meta_cont = bool(_CERT_META_CONT_RE.match(clean)) or clean.startswith("(")
            is_short_issuer_only = (
                bool(_CERT_ONLY_ISSUER_RE.fullmatch(clean))
                and not any(sep in clean for sep in (" — ", " – ", " - "))
                and not any(tok in prev_low for tok in ("coursera", "udemy", "nptel", "cisco", "aws", "servicenow", "nasscom", "google", "microsoft", "ibm", "meta", "oracle", "hackerrank", "postman", "mongodb"))
            )
            if is_meta_cont or is_short_issuer_only:
                items[-1] = f"{items[-1]} | {clean}"
                continue

        items.append(clean)

    return items


def extract_experience_fallback(
    text: str, section_hint: Optional[str] = None
) -> List[Experience]:
    """Fallback experience extraction using the deterministic experience parser."""
    records = _parse_experience(text or "", section_hint=section_hint)
    parsed: List[Experience] = []
    for rec in records:
        company_or_org = rec.organization or rec.company
        parsed.append(
            Experience(
                company=rec.company,
                organization=company_or_org,
                role=rec.title,
                experience_type=rec.experience_type or "full_time",
                employment_type=rec.experience_type or "full_time",
                start_date=rec.start_date,
                end_date=rec.end_date,
                description="\n".join(rec.highlights) if rec.highlights else None,
                responsibilities=list(rec.responsibilities or rec.highlights or []),
                achievements=list(rec.achievements or []),
                technologies=rec.technologies or [],
            )
        )
    return parsed


def extract_projects_fallback(text: str) -> List[Project]:
    """Fallback project extraction using the deterministic project parser."""
    records = _parse_projects(text or "")
    parsed: List[Project] = []
    for rec in records:
        desc = rec.description
        if not desc and rec.highlights:
            desc = "\n".join(rec.highlights)
        parsed.append(
            Project(
                title=rec.name or rec.title,
                name=rec.name or rec.title,
                subtitle=rec.subtitle,
                role=rec.role,
                description=desc,
                problem_statement=rec.problem_statement,
                technologies=rec.technologies or [],
                features=list(rec.features or []),
                implementation_details=list(rec.implementation_details or []),
                contributions=list(rec.contributions or []),
                achievements=list(rec.achievements or []),
                link=rec.link,
                url=rec.link,
            )
        )
    return parsed


_EMBEDDED_ACHIEVEMENT_RE = re.compile(
    r"(?:\bgate\b[^.;\n]{0,60}(?:qualif|score|rank|20\d{2})|"
    r"qualified\s+gate(?:\s*\d{4})?|"
    r"\b(?:runner[\-\s]?up|1st|2nd|3rd|first|second|third)\s*(?:place|prize|position)?\b|"
    r"\b(?:won|winner|finalist|gold\s+category)\b|"
    r"\b\d{2,4}\+?\s*(?:dsa|leetcode|coding)\s*problems?\b|"
    r"\b(?:scored?\s*\d{2,3}(?:\.\d+)?%|\d{2,3}(?:\.\d+)?%\s*score)\b|"
    r"\ball\s+india\s+rank\b|\bair\s*\d+\b)",
    re.IGNORECASE,
)


_SUMMARY_BIO_PREFIX_RE = re.compile(
    r"^(?:results[\-\s]?driven|passionate|motivated|experienced|dedicated|aspiring|final[\-\s]?year|"
    r"(?:undergraduate|graduate|b\.?tech|computer\s+science|software)\s+(?:student|engineer|developer))\b",
    re.IGNORECASE,
)


def extract_embedded_achievements(
    sections: Dict[str, str],
    projects: Optional[List[Project]] = None,
    experience: Optional[List[Experience]] = None,
    certifications: Optional[List[str]] = None,
    existing_achievements: Optional[List[str]] = None,
) -> List[str]:
    """Extracts explicit achievement clauses embedded in certs, experience, or projects without promoting summary bios."""
    results: List[str] = list(existing_achievements or [])
    seen: set = {re.sub(r"\s+", " ", item.strip().lower()) for item in results if item and item.strip()}

    def _consider(text: str, from_summary: bool = False) -> None:
        if not text:
            return
        for chunk in re.split(r"(?:\r?\n|(?<=[.!?])\s+)", text):
            clean = chunk.strip().strip("•·-* ")
            if not clean or len(clean) < 6:
                continue
            if from_summary and (_SUMMARY_BIO_PREFIX_RE.match(clean) or len(clean.split()) > 20):
                continue
            if not _EMBEDDED_ACHIEVEMENT_RE.search(clean):
                continue
            key = re.sub(r"\s+", " ", clean.lower())
            # Avoid duplicates or strict substrings of an already captured achievement
            if key in seen or any(key in s or s in key for s in seen if len(s) > 10 and len(key) > 10):
                continue
            seen.add(key)
            results.append(clean)

    summary_joined = clean_summary_text(sections.get("summary", ""))
    if summary_joined:
        _consider(summary_joined, from_summary=True)
    _consider(sections.get("profile", ""), from_summary=True)
    for cert in certifications or []:
        _consider(cert)
    for exp in experience or []:
        for ach in getattr(exp, "achievements", []) or []:
            _consider(ach)
        _consider(exp.description or "")
    for proj in projects or []:
        for ach in getattr(proj, "achievements", []) or []:
            _consider(ach)

    return results


def parse_canonical_sections(sections: Dict[str, str], raw_text: str = "") -> Dict[str, Any]:
    """Transforms raw section text into structured schema entities."""
    structured_output: Dict[str, Any] = {}

    edu_text = sections.get("education", "")
    structured_output["education"] = [e.model_dump() for e in parse_education_section(edu_text)]

    exp_text = sections.get("experience", "")
    structured_output["experience"] = [w.model_dump() for w in _parse_experience(exp_text)]

    proj_text = sections.get("projects", "")
    structured_output["projects"] = [p.model_dump() for p in _parse_projects(proj_text)]

    skills_text = sections.get("skills", "") or raw_text
    structured_output["skills"] = extract_skills(skills_text)

    return structured_output
