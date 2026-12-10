"""
src/normalization/data_normalizer.py
Structured data normalization layer transforming raw/parsed ResumeOutput into
consistent, traceable Niyukti candidate data without inventing missing fields.

Flow Role:
    orchestrator.parse() [Step 6, after heuristic/AI extraction & validation]
      -> normalize_resume_data(ResumeOutput, original_text)
      -> Normalizes Profile, Education, Skills, Projects, Experience, Certs & Achievements
      -> Returns (normalized_resume, normalization_report) inside metrics["structured_response"]
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse, urlunparse

from src.adapters.legacy_resume_adapter import _parse_grade
from src.parsers.date_parser import validate_date_value
from src.parsers.skills_parser import _categorize_skill, extract_skills
from src.schemas import ResumeOutput
from src.validation.profile_validator import (
    normalize_whitespace_name,
    validate_full_name,
    validate_github_url,
    validate_linkedin_url,
)

# =========================================================================
# SECTION 1: Standardization Maps & Field-Level Normalization Helpers
# (Names, Phones, Social URLs, Degrees, Skills, Certifications, Achievements)
# =========================================================================
_DEGREE_EXPANSIONS: Dict[str, str] = {
    "b.tech": "Bachelor of Technology",
    "btech": "Bachelor of Technology",
    "b.e": "Bachelor of Engineering",
    "b.e.": "Bachelor of Engineering",
    "be": "Bachelor of Engineering",
    "b.s": "Bachelor of Science",
    "b.s.": "Bachelor of Science",
    "bs": "Bachelor of Science",
    "b.sc": "Bachelor of Science",
    "b.sc.": "Bachelor of Science",
    "bsc": "Bachelor of Science",
    "bca": "Bachelor of Computer Applications",
    "bba": "Bachelor of Business Administration",
    "b.a": "Bachelor of Arts",
    "b.com": "Bachelor of Commerce",
    "m.tech": "Master of Technology",
    "mtech": "Master of Technology",
    "m.e": "Master of Engineering",
    "m.e.": "Master of Engineering",
    "m.s": "Master of Science",
    "m.s.": "Master of Science",
    "ms": "Master of Science",
    "m.sc": "Master of Science",
    "msc": "Master of Science",
    "mca": "Master of Computer Applications",
    "mba": "Master of Business Administration",
    "phd": "Doctor of Philosophy",
    "ph.d": "Doctor of Philosophy",
    "ph.d.": "Doctor of Philosophy",
}

_SPEC_EXPANSIONS: Dict[str, str] = {
    "cse": "Computer Science and Engineering",
    "cs": "Computer Science",
    "it": "Information Technology",
    "ece": "Electronics and Communication Engineering",
    "eee": "Electrical and Electronics Engineering",
    "ai & ml": "Artificial Intelligence and Machine Learning",
    "ai/ml": "Artificial Intelligence and Machine Learning",
}

_EXPERIENCE_TYPE_DISPLAY: Dict[str, str] = {
    "virtual_internship": "Virtual Internship",
    "internship": "Internship",
    "full_time": "Full-time",
    "part_time": "Part-time",
    "freelance": "Freelance",
    "contract": "Contract",
    "volunteer": "Volunteer",
}

_BACKEND_TOOLS: Set[str] = {
    "fastapi", "express.js", "node.js", "django", "flask", "spring boot",
    "rest api", "api development", "graphql", "grpc", "celery", "rabbitmq", "kafka", "nest.js",
}
_FRONTEND_TOOLS: Set[str] = {
    "react", "next.js", "angular", "vue.js", "tailwind css", "shadcn ui",
    "html", "css", "redux", "vite", "sass", "bootstrap",
}
_CONCEPTUAL_SKILLS: Set[str] = {
    "user experience", "ui/ux", "artificial intelligence", "machine learning",
    "deep learning", "natural language processing", "computer vision",
    "reinforcement learning", "retrieval-augmented generation",
    "prompt engineering", "generative ai", "large language models",
    "data science", "scalability", "problem solving", "distributed systems",
}
_NON_TECHNOLOGY_PHRASES: Set[str] = {
    "user experience", "scalability", "problem solving", "communication",
    "teamwork", "leadership", "maintainability", "performance",
}

_LINK_LINE_RE = re.compile(
    r"(?:^embedded\s+links:?$|^(?:https?://|mailto:|www\.)\S+$|linkedin\.com/|github\.com/)",
    re.IGNORECASE,
)


def _normalize_name_value(raw_name: Optional[str], raw_text: str = "") -> Tuple[Optional[str], Optional[str], List[str], List[str]]:
    """
    Cleans name whitespace and ALL-CAPS casing when structurally valid.
    Never alters or guesses an invalid name (preserves original_value and emits warning).
    """
    transforms: List[str] = []
    warnings: List[str] = []
    if not raw_name or not str(raw_name).strip():
        return None, raw_name, transforms, warnings

    orig = str(raw_name)
    cleaned = normalize_whitespace_name(orig)
    res = validate_full_name(cleaned)
    if not res.is_valid:
        warnings.append(res.reason or f"Invalid candidate name '{orig}' preserved in original_values")
        return None, orig, transforms, warnings

    normalized = res.normalized_value or ""
    if normalized != orig:
        transforms.append(f"profile.full_name: normalized whitespace '{orig}' -> '{normalized}'")

    if normalized.isupper() and len(normalized.split()) <= 5:
        titled = " ".join(w.capitalize() for w in normalized.split())
        if titled != normalized:
            transforms.append(f"profile.full_name: title-cased '{normalized}' -> '{titled}'")
            normalized = titled

    return normalized or None, orig, transforms, warnings


def _normalize_phone_value(raw_phone: Optional[str]) -> Tuple[Optional[str], Optional[str], List[str]]:
    transforms: List[str] = []
    if not raw_phone or not str(raw_phone).strip():
        return None, raw_phone, transforms

    orig = str(raw_phone).strip()
    compact = re.sub(r"\s+", " ", orig)
    # Preserve leading +country code cleanly, e.g. '+91 9000000001'
    m = re.fullmatch(r"\+(\d{1,3})[-.\s]*(\d{4,5})[-.\s]*(\d{5,6})", compact)
    if m:
        normalized = f"+{m.group(1)} {m.group(2)}{m.group(3)}"
        if normalized != orig:
            transforms.append(f"profile.phone: normalized '{orig}' -> '{normalized}'")
        return normalized, orig, transforms

    # Preserve international grouped phones such as '+1-555-0141' or '+34 612345678'
    m_intl = re.fullmatch(r"\+(\d{1,3})[-.\s]+([\d\s().-]{7,18})", compact)
    if m_intl:
        sub_clean = re.sub(r"\s+", " ", m_intl.group(2)).strip()
        if orig.startswith(f"+{m_intl.group(1)}-"):
            normalized = f"+{m_intl.group(1)}-{sub_clean}"
        else:
            normalized = f"+{m_intl.group(1)} {sub_clean}"
        if normalized != orig:
            transforms.append(f"profile.phone: normalized '{orig}' -> '{normalized}'")
        return normalized, orig, transforms

    return compact, orig, transforms


def _normalize_url_value(raw_url: Optional[str], field: str) -> Tuple[Optional[str], Optional[str], List[str], List[str]]:
    transforms: List[str] = []
    warnings: List[str] = []
    if not raw_url or not str(raw_url).strip():
        return None, raw_url, transforms, warnings

    orig = str(raw_url).strip()

    if field == "linkedin_url":
        res = validate_linkedin_url(orig)
        if not res.is_valid:
            warnings.append(res.reason or f"Invalid LinkedIn URL '{orig}' preserved in original_values")
            return None, orig, transforms, warnings
        normalized = res.normalized_value
        if normalized and normalized != orig:
            transforms.append(f"profile.linkedin_url: normalized '{orig}' -> '{normalized}'")
        return normalized, orig, transforms, warnings

    if field == "github_url":
        res = validate_github_url(orig)
        if not res.is_valid:
            warnings.append(res.reason or f"Invalid GitHub URL '{orig}' preserved in original_values")
            return None, orig, transforms, warnings
        normalized = res.normalized_value
        if normalized and normalized != orig:
            transforms.append(f"profile.github_url: normalized '{orig}' -> '{normalized}'")
        return normalized, orig, transforms, warnings

    candidate = orig if orig.startswith(("http://", "https://")) else f"https://{orig}"
    try:
        parsed = urlparse(candidate)
        clean_path = parsed.path.rstrip("/")
        # Strip tracking parameters while keeping canonical profile/repo path
        normalized = urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), clean_path, "", "", ""))
    except Exception:
        normalized = candidate

    if normalized != orig:
        transforms.append(f"profile.{field}: normalized '{orig}' -> '{normalized}'")
    return normalized, orig, transforms, warnings


def _normalize_degree_title(raw_deg: Optional[str]) -> Tuple[Optional[str], List[str]]:
    transforms: List[str] = []
    if not raw_deg or not raw_deg.strip():
        return None, transforms

    s = re.sub(r"\s+", " ", raw_deg.strip())
    low = s.lower().rstrip(".")

    if low in _DEGREE_EXPANSIONS:
        expanded = _DEGREE_EXPANSIONS[low]
        transforms.append(f"education.degree: standardized '{s}' -> '{expanded}'")
        return expanded, transforms
    if s.lower() in _DEGREE_EXPANSIONS:
        expanded = _DEGREE_EXPANSIONS[s.lower()]
        transforms.append(f"education.degree: standardized '{s}' -> '{expanded}'")
        return expanded, transforms

    if re.search(r"\b(?:class\s*(?:xii|12(?:th)?)|12th(?:\s+grade)?|(?:higher|senior)\s+secondary|hsc|intermediate|10\s*\+\s*2)\b", s, re.I):
        std = "Higher Secondary (Class XII)"
        if s != std:
            transforms.append(f"education.degree: standardized '{s}' -> '{std}'")
        return std, transforms

    if re.search(r"\b(?:class\s*(?:x|10(?:th)?)|10th(?:\s+grade)?|secondary\s+school|ssc|matriculation)\b", s, re.I):
        std = "Secondary Education (Class X)"
        if s != std:
            transforms.append(f"education.degree: standardized '{s}' -> '{std}'")
        return std, transforms

    return s, transforms


def _normalize_specialization(raw_field: Optional[str]) -> Tuple[Optional[str], List[str]]:
    transforms: List[str] = []
    if not raw_field or not raw_field.strip():
        return None, transforms

    s = re.sub(r"\s+", " ", raw_field.strip())
    low = s.lower()

    # Handle patterns like 'CSE (AI & ML)'
    paren_m = re.fullmatch(r"([A-Za-z.&]+)\s*\(([^)]+)\)", s)
    if paren_m:
        base = paren_m.group(1).strip().lower()
        sub = paren_m.group(2).strip()
        if base in _SPEC_EXPANSIONS:
            expanded = f"{_SPEC_EXPANSIONS[base]} ({sub})"
            transforms.append(f"education.field_of_study: expanded '{s}' -> '{expanded}'")
            return expanded, transforms

    if low in _SPEC_EXPANSIONS:
        expanded = _SPEC_EXPANSIONS[low]
        transforms.append(f"education.field_of_study: expanded '{s}' -> '{expanded}'")
        return expanded, transforms

    return s, transforms


def _normalize_skills_section(raw_skills: List[str]) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """Organizes deduplicated skills into the 8 Niyukti categories + separates conceptual phrases."""
    transforms: List[str] = []
    warnings: List[str] = []

    categories: Dict[str, List[str]] = {
        "Programming Languages": [],
        "AI/ML": [],
        "Backend": [],
        "Frontend": [],
        "Cloud & DevOps": [],
        "Databases": [],
        "Frameworks & Libraries": [],
        "Tools": [],
    }
    conceptual: List[str] = []
    technical_flat: List[str] = []
    seen_low: Set[str] = set()

    for item in raw_skills:
        clean = item.strip()
        if not clean:
            continue
        low = clean.lower()
        if low in seen_low:
            transforms.append(f"skills: deduplicated '{clean}'")
            continue
        seen_low.add(low)

        if low in _NON_TECHNOLOGY_PHRASES:
            conceptual.append(clean)
            warnings.append(f"Excluded non-technical phrase '{clean}' from technical skills")
            continue

        if low in _CONCEPTUAL_SKILLS:
            conceptual.append(clean)

        technical_flat.append(clean)
        raw_cat = _categorize_skill(clean)

        if raw_cat == "languages":
            categories["Programming Languages"].append(clean)
        elif low in _BACKEND_TOOLS:
            categories["Backend"].append(clean)
        elif low in _FRONTEND_TOOLS:
            categories["Frontend"].append(clean)
        elif raw_cat == "databases":
            categories["Databases"].append(clean)
        elif raw_cat == "cloud_devops":
            categories["Cloud & DevOps"].append(clean)
        elif raw_cat == "ai_ml_data":
            categories["AI/ML"].append(clean)
        elif raw_cat == "frameworks_libraries":
            categories["Frameworks & Libraries"].append(clean)
        elif raw_cat == "domain_specific":
            categories.setdefault("Domain-Specific Skills", []).append(clean)
        elif raw_cat == "soft_skills":
            categories.setdefault("Soft Skills", []).append(clean)
        elif raw_cat == "testing_qa":
            categories.setdefault("Testing & Quality Assurance", []).append(clean)
        elif raw_cat == "security":
            categories.setdefault("Cybersecurity", []).append(clean)
        else:
            categories["Tools"].append(clean)

    return {
        "categories": categories,
        "technologies": technical_flat,
        "conceptual_skills": conceptual,
    }, transforms, warnings


_KNOWN_CERT_ISSUERS = (
    "nasscom futureskills prime", "nasscom", "futureskills prime", "futureskills",
    "cisco networking academy", "cisco", "servicenow", "nptel",
    "amazon web services", "aws", "google cloud", "google", "microsoft",
    "ibm", "meta", "oracle", "hackerrank", "leetcode", "freecodecamp",
    "coursera", "udemy", "edx", "udacity", "pluralsight", "kaggle",
    "great learning", "simplilearn", "linkedin learning", "deeplearning.ai",
    "postman", "mongodb", "databricks", "snowflake", "comptia", "red hat",
    "nvidia", "salesforce", "infosys springboard", "infosys", "tcs ion", "tcs",
    "stanford", "iit", "mit", "apna college",
)
_ORG_SUFFIX_RE = re.compile(
    r"\b(?:university|institute|academy|foundation|college|learning|prime|networks|systems|labs|technologies|inc|corp|online)\b",
    re.IGNORECASE,
)
_CERT_TITLE_HINT_RE = re.compile(
    r"\b(?:certification|certificate|certified|course|bootcamp|specialization|essentials|fundamentals|"
    r"introduction|programming|developer|architect|administrator|engineer|scientist|analyst|"
    r"track|path|masterclass|workshop|training)\b",
    re.IGNORECASE,
)
_CERT_DATE_RE = re.compile(
    r"\b(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+(?:19|20)\d{2}|(?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_CREDENTIAL_ID_RE = re.compile(
    r"(?:credential\s*id|cert(?:ificate)?\s*id|id)\s*[:#\-]\s*([A-Za-z0-9\-_]{4,})",
    re.IGNORECASE,
)
_CERT_URL_RE = re.compile(r"(?:credential\s*url\s*[:\-]?\s*|verify(?:\s+at)?\s*[:\-]?\s*)?(https?://[^\s\)\]>]+)", re.IGNORECASE)


def _issuer_match_score(segment: str) -> int:
    """Scores how strongly a segment represents a certification issuer/platform rather than a course title."""
    s = (segment or "").strip()
    if not s or len(s) > 65:
        return -5
    low = s.lower()
    score = 0
    for known in _KNOWN_CERT_ISSUERS:
        if re.search(rf"\b{re.escape(known)}\b", low):
            # Exact / whole-segment issuer match gets highest weight
            if re.fullmatch(rf"{re.escape(known)}(?:\s*\([^)]*\))?", low):
                score += 6
            else:
                score += 3
            break
    if _ORG_SUFFIX_RE.search(s):
        score += 2
    if _CERT_TITLE_HINT_RE.search(s):
        score -= 3
    if len(s.split()) <= 3:
        score += 1
    return score


def _parse_certification_entry(raw_cert: str) -> Dict[str, Any]:
    """Parses raw certification string into structured {raw, name, issuer, issuing_organization, issue_date, year, expiration_date, credential_id, credential_url, skills}."""
    work = raw_cert.strip()

    url_m = _CERT_URL_RE.search(work)
    credential_url = url_m.group(1).rstrip(".,;)") if url_m else None
    if url_m:
        work = (work[:url_m.start()] + " " + work[url_m.end():]).strip()

    exp_m = re.search(
        r"(?:exp(?:ires|iration)?|valid\s+(?:until|till|thru))\s*[:\-]?\s*([A-Za-z]*\.?\s*(?:19|20)\d{2})",
        work,
        re.IGNORECASE,
    )
    expiration_date = exp_m.group(1).strip() if exp_m else None
    if exp_m:
        work = (work[:exp_m.start()] + " " + work[exp_m.end():]).strip()

    cred_m = _CREDENTIAL_ID_RE.search(work)
    credential_id = cred_m.group(1).strip() if cred_m else None
    if cred_m:
        work = (work[:cred_m.start()] + " " + work[cred_m.end():]).strip()

    date_m = _CERT_DATE_RE.search(work)
    issue_date = date_m.group(0).strip() if date_m else None
    year_m = re.search(r"\b((?:19|20)\d{2})\b", issue_date or raw_cert)
    year = year_m.group(1) if year_m else None
    if not issue_date and year:
        issue_date = year

    # Remove empty/date/Issued tails before splitting title vs issuing organization
    work = re.sub(
        r"[|\-–—,]?\s*\bissued?(?:\s+(?:on|in))?\s*[:\-]?\s*(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+)?(?:19|20)\d{2}\b",
        "",
        work,
        flags=re.IGNORECASE,
    )
    work = re.sub(
        r"\s*\(\s*(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+)?(?:19|20)\d{2}\s*\)\s*$",
        "",
        work,
        flags=re.IGNORECASE,
    )
    work = re.sub(r",\s*(?:19|20)\d{2}\s*\)", ")", work)
    work = re.sub(
        r"(?:\s*[|\-–—·,]\s*|\s+)(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+)?(?:19|20)\d{2}\s*$",
        "",
        work,
        flags=re.IGNORECASE,
    ).strip(" |·-–—,:")

    # Split parts across pipe, dashes, middot, or colon while filtering pure metadata segments
    raw_parts = [
        p.strip(" ,|·-–—")
        for p in re.split(r"\s*\|\s*|\s+[—–]\s+|\s+-\s+|\s+·\s+", work)
        if p.strip(" ,|·-–—")
    ]
    parts = [
        p for p in raw_parts
        if not _CERT_DATE_RE.fullmatch(p) and not re.fullmatch(r"(?:verify|credential|certificate)", p, re.I)
    ]

    issuer: Optional[str] = None
    name: str = work

    if len(parts) >= 2:
        # Score each segment to determine which segment is the issuing organization
        scored = [(_issuer_match_score(p), i, p) for i, p in enumerate(parts)]
        best_score, best_idx, best_part = max(scored, key=lambda x: (x[0], -x[1]))
        if best_score > 0:
            # Handle explicit "Issued by X" / "By X" prefix cleanly
            issuer = re.sub(r"^(?:issued\s+by|by|from)\s+", "", best_part, flags=re.IGNORECASE).strip()
            other_parts = [p for i, p in enumerate(parts) if i != best_idx]
            name = " — ".join(other_parts).strip() if other_parts else best_part
        elif len(parts) == 2:
            left, right = parts[0], parts[1]
            # Default heuristic: "Issued/Organization — Title" when left is compact,
            # unless pipe-delimited "Long Cert Title | Org"
            if " | " in work and len(left.split()) > len(right.split()):
                name, issuer = left, right
            elif 2 <= len(left) <= 55:
                issuer, name = left, right
    elif ": " in work and not re.match(r"^(?:http|verify|credential|id)\b", work, re.I):
        left, right = work.split(": ", 1)
        left_clean = left.strip()
        is_pure_issuer = any(re.fullmatch(rf"{re.escape(k)}", left_clean.lower()) for k in _KNOWN_CERT_ISSUERS)
        if is_pure_issuer or (_issuer_match_score(left_clean) >= 3 and not re.search(r"\d", left_clean)):
            issuer, name = left_clean, right.strip()

    # Fallback: check "by <Issuer>" / "from <Issuer>" / trailing "(Issuer[, Year])"
    if not issuer:
        by_m = re.search(r"\b(?:issued\s+by|by|from)\s+([A-Z][A-Za-z0-9&\.\s]{2,40})(?:[,\(]|$)", work)
        if by_m:
            issuer = by_m.group(1).strip()
            name = (work[:by_m.start()] + " " + work[by_m.end():]).strip(" ,-–—(")
        else:
            # Handle "(Cisco, 2024)" where trailing ', 2024' may already have been turned into '(Cisco, 2024)'
            paren_m = re.search(r"\(([^()]{2,45})\)\s*$", name)
            if paren_m:
                inner = re.sub(r",?\s*(?:19|20)\d{2}\b", "", paren_m.group(1)).strip(" ,")
                if inner and _issuer_match_score(inner) >= 2:
                    issuer = inner
                    name = name[:paren_m.start()].strip()
            else:
                low_raw = raw_cert.lower()
                for known in _KNOWN_CERT_ISSUERS:
                    if re.search(rf"\b{re.escape(known)}\b", low_raw):
                        issuer = known.upper() if known in ("aws", "ibm", "iit", "nptel", "nasscom") else known.title()
                        break

    clean_name = re.sub(r"\s*\(\s*(?:19|20)\d{2}\s*\)\s*$", "", name).strip()
    clean_name = re.sub(r",\s*(?:19|20)\d{2}\s*\)$", ")", clean_name).strip()
    clean_name = clean_name.strip(" |·-–—,:")

    if issuer:
        issuer = re.sub(
            r"\s*\(\s*(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+)?(?:19|20)\d{2}\s*\)\s*$",
            "",
            issuer,
            flags=re.IGNORECASE,
        ).strip(" |·-–—,:") or None

    extracted_skill_map = extract_skills(raw_cert)
    cert_skills: List[str] = []
    seen_cs: Set[str] = set()
    for bucket in extracted_skill_map.values():
        for sk in bucket:
            lk = sk.lower()
            if lk not in seen_cs and lk not in _NON_TECHNOLOGY_PHRASES:
                seen_cs.add(lk)
                cert_skills.append(sk)

    return {
        "raw": raw_cert,
        "name": clean_name or raw_cert,
        "issuer": issuer,
        "issuing_organization": issuer,
        "issue_date": issue_date,
        "year": year,
        "expiration_date": expiration_date,
        "credential_id": credential_id,
        "credential_url": credential_url,
        "skills": cert_skills,
    }


def _parse_achievements(
    raw_items: List[str],
    project_names: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Groups raw achievement lines into structured achievement records with position, score, year, and project links."""
    structured: List[Dict[str, Any]] = []
    for line in raw_items:
        clean = line.strip()
        if not clean or _LINK_LINE_RE.search(clean):
            continue

        # Check if previous item was a title and this line is an unbulleted detail sentence
        if (
            structured
            and not structured[-1]["details"]
            and (len(clean.split()) >= 7 or clean.endswith("."))
            and not any(
                kw in clean.lower()
                for kw in (
                    "qualified", "runner-up", "winner", "solved", "achieved",
                    "gold category", "silver category", "finalist", "rank",
                    "air ", "distinction", "certificat", "top ", "award",
                    "ambassador", "contributor", "team lead", "team head",
                    "coordinator", "president", "secretary", "gssoc", "gdgoc", "nss",
                    "hackathon", "techfest",
                )
            )
            and not re.search(r"\d{1,3}(?:\.\d+)?%\s*\)?$", clean)
        ):
            structured[-1]["details"] = clean
            structured[-1]["description"] = clean
            structured[-1]["raw"] = f"{structured[-1]['raw']}\n{clean}"
            score_m = re.search(r"\b(\d+(?:\.\d+)?%|\d+\+|rank\s*#?\d+)\b", clean, re.IGNORECASE)
            if score_m and not structured[-1]["score"]:
                structured[-1]["score"] = score_m.group(1)
            continue

        org: Optional[str] = None
        paren_org = re.search(r"\(([^)]+)\)", clean)
        if paren_org:
            cand_org = paren_org.group(1).strip()
            if (
                not re.fullmatch(r"\d{2,4}%?", cand_org)
                and "%" not in cand_org
                and "gold category" not in cand_org.lower()
                and "silver category" not in cand_org.lower()
            ):
                org = cand_org

        if not org:
            # Check comma-separated organization (e.g. "Operations Team Lead, GDGoC IET-DAVV" or "MeshMerize, IIT Bombay Techfest 2025")
            head_part = re.split(r"\s*[—–]\s*", clean, maxsplit=1)[0].strip()
            if "," in head_part:
                after_comma = head_part.split(",", 1)[1].strip()
                if after_comma and not re.fullmatch(r"\d{4}", after_comma):
                    org = (re.sub(r"\s*\b(?:19|20)\d{2}\b\s*$", "", after_comma).strip() or after_comma).rstrip(".,;:")
            elif "gssoc" in clean.lower():
                org = "GSSoC"

        pos_m = re.search(
            r"\b(Runner[\-\s]?Up|Winner|1st\s+Place|2nd\s+Place|3rd\s+Place|First\s+Prize|"
            r"Finalist(?:\s+and\s+team\s+lead)?|Student\s+Ambassador|"
            r"(?:Open[\-\s]?Source\s+)?Contributor|"
            r"(?:Operations|Content\s+and\s+Technical)\s+Team\s+(?:Lead|Head)|"
            r"Team\s+(?:Lead|Head)|"
            r"Gold\s+Category|Silver\s+Category|All\s+India\s+Rank\s*\d+|AIR\s*\d+|Qualified)\b",
            clean,
            re.IGNORECASE,
        )
        position = pos_m.group(1).strip() if pos_m else None

        score_m = re.search(
            r"(Top\s+[\d,]+\s+(?:of|out\s+of)\s+[\d,]+\+?(?:\s+teams)?|"
            r"Rank\s*#?\s*[\d,]+(?:\s+in\s+[A-Za-z]+)?|"
            r"\d{1,3}(?:\.\d+)?%|\d{2,4}\+(?:\s*problems?)?|"
            r"score\s*[:\-]?\s*\d+(?:\.\d+)?|\d+\s*/\s*\d+)",
            clean,
            re.IGNORECASE,
        )
        score = score_m.group(1).strip() if score_m else None

        yr_m = re.search(r"\b((?:19|20)\d{2})\b", clean)
        year = int(yr_m.group(1)) if yr_m else None

        assoc_proj: Optional[str] = None
        if project_names:
            low_clean = clean.lower()
            for pname in project_names:
                short_p = pname.split("—")[0].split("-")[0].strip()
                if short_p and len(short_p) >= 3 and short_p.lower() in low_clean:
                    assoc_proj = pname
                    break

        low = clean.lower()
        if any(k in low for k in ("runner-up", "winner", "hackathon", "summit", "competition", "finalist", "techfest", "devcraft", "meshmerize")):
            cat = "competition"
        elif any(k in low for k in ("open-source", "open source", "gssoc")):
            cat = "open_source"
        elif any(k in low for k in ("team lead", "team head", "ambassador", "coordinator", "president", "gdgoc", "nss")):
            cat = "leadership"
        elif "gate" in low or "exam" in low or "rank" in low:
            cat = "exam_or_rank"
        elif "certificat" in low or "gold category" in low:
            cat = "certification_award"
        elif "dsa" in low or "problem" in low or "leetcode" in low:
            cat = "coding_milestone"
        else:
            cat = "general"

        structured.append({
            "raw": clean,
            "title": clean,
            "description": None,
            "organization": org,
            "category": cat,
            "position": position,
            "score": score,
            "year": year,
            "associated_project": assoc_proj,
            "details": None,
        })

    return structured


# =========================================================================
# SECTION 2: Full Resume Normalization Orchestrator
# Next -> Returned dictionaries populate ResumeOutput.metadata & API structured_response.
# =========================================================================
def normalize_resume_data(
    resume: ResumeOutput,
    original_text: str = "",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Applies structured data normalization across Profile, Education, Skills, Projects,
    Experience, Certifications, and Achievements while preserving original values.

    Returns:
        (normalized_resume_dict, normalization_report_dict)
    """
    transformations: List[str] = []
    warnings: List[str] = []

    # 1. Profile Normalization
    norm_name, orig_name, t_name, w_name = _normalize_name_value(resume.profile.full_name, original_text)
    transformations.extend(t_name)
    warnings.extend(w_name)

    norm_phone, orig_phone, t_phone = _normalize_phone_value(resume.profile.phone)
    transformations.extend(t_phone)

    orig_email = resume.profile.email
    norm_email = orig_email.strip().lower() if isinstance(orig_email, str) and orig_email.strip() else None
    if norm_email and orig_email and norm_email != orig_email:
        transformations.append(f"profile.email: lowercased '{orig_email}' -> '{norm_email}'")

    norm_li, orig_li, t_li, w_li = _normalize_url_value(resume.profile.linkedin_url, "linkedin_url")
    norm_gh, orig_gh, t_gh, w_gh = _normalize_url_value(resume.profile.github_url, "github_url")
    norm_pf, orig_pf, t_pf, w_pf = _normalize_url_value(resume.profile.portfolio_url, "portfolio_url")
    transformations.extend(t_li + t_gh + t_pf)
    warnings.extend(w_li + w_gh + w_pf)

    normalized_profile = {
        "full_name": norm_name,
        "email": norm_email,
        "phone": norm_phone,
        "location": resume.profile.location.strip() if resume.profile.location else None,
        "linkedin_url": norm_li,
        "github_url": norm_gh,
        "portfolio_url": norm_pf,
        "summary": resume.profile.summary.strip() if resume.profile.summary else None,
        "original_values": {
            "full_name": orig_name,
            "email": orig_email,
            "phone": orig_phone,
            "linkedin_url": orig_li,
            "github_url": orig_gh,
            "portfolio_url": orig_pf,
        },
    }

    # 2. Education Normalization
    normalized_education: List[Dict[str, Any]] = []
    for edu in resume.education:
        std_deg, t_deg = _normalize_degree_title(edu.degree)
        std_spec, t_spec = _normalize_specialization(edu.field_of_study)
        transformations.extend(t_deg + t_spec)

        grade_obj = _parse_grade(edu.grade_or_gpa, context=edu.degree or "")
        grade_dict: Optional[Dict[str, Any]] = None
        if grade_obj:
            grade_dict = {
                "kind": grade_obj.kind,
                "value": grade_obj.value,
                "scale": grade_obj.scale,
                "raw": grade_obj.raw,
            }
            if grade_obj.kind == "other" and grade_obj.raw:
                # Bare float like '8.68' without scale keyword
                try:
                    num = float(grade_obj.raw.strip())
                    if 0.0 <= num <= 10.0:
                        grade_dict["kind"] = "cgpa"
                        grade_dict["value"] = num
                except ValueError:
                    pass

        end_val_info = validate_date_value(edu.end_date)
        normalized_education.append({
            "institution": edu.institution.strip() if edu.institution else None,
            "degree": std_deg,
            "course": getattr(edu, "course", None) or std_deg,
            "original_degree": edu.degree,
            "specialization": std_spec,
            "original_specialization": edu.field_of_study,
            "start_date": edu.start_date,
            "end_date": end_val_info.get("normalized_iso") or edu.end_date,
            "original_end_date": edu.end_date,
            "start_year": getattr(edu, "start_year", None),
            "end_year": getattr(edu, "end_year", None),
            "cgpa": getattr(edu, "cgpa", None),
            "percentage": getattr(edu, "percentage", None),
            "backlogs": getattr(edu, "backlogs", None),
            "is_expected": bool(end_val_info.get("is_expected") or (edu.end_date and "expected" in edu.end_date.lower())),
            "grade": grade_dict,
        })

    # 3. Skills Normalization
    skills_norm, t_sk, w_sk = _normalize_skills_section(resume.technical_skills.technologies)
    transformations.extend(t_sk)
    warnings.extend(w_sk)

    # 4. Projects Normalization
    normalized_projects: List[Dict[str, Any]] = []
    for proj in resume.projects:
        desc = (proj.description or "").strip() or None
        combined_proj_text = "\n".join(p for p in [proj.title or proj.name or "", desc or ""] if p)
        extracted_map = extract_skills(combined_proj_text) if combined_proj_text else {}

        techs: List[str] = []
        seen_t: Set[str] = set()
        for raw_t in list(proj.technologies or []) + [s for b in extracted_map.values() for s in b]:
            clean_t = raw_t.strip()
            low_t = clean_t.lower()
            if not clean_t or low_t in seen_t or low_t in _CONCEPTUAL_SKILLS or low_t in _NON_TECHNOLOGY_PHRASES:
                if low_t in _NON_TECHNOLOGY_PHRASES or low_t in _CONCEPTUAL_SKILLS:
                    transformations.append(f"projects.{proj.title}: excluded non-tool concept '{clean_t}'")
                continue
            seen_t.add(low_t)
            techs.append(clean_t)

        normalized_projects.append({
            "title": proj.title or proj.name,
            "name": proj.name or proj.title,
            "subtitle": getattr(proj, "subtitle", None),
            "problem_statement": getattr(proj, "problem_statement", None),
            "technologies": techs,
            "features": list(getattr(proj, "features", []) or []),
            "implementation_details": list(getattr(proj, "implementation_details", []) or []),
            "contributions": list(getattr(proj, "contributions", []) or []),
            "achievements": list(getattr(proj, "achievements", []) or []),
            "technology_evidence": getattr(proj, "technology_evidence", {}) or {},
            "url": getattr(proj, "url", None) or proj.link,
            "role": proj.role,
        })

    # 5. Experience Normalization
    normalized_experience: List[Dict[str, Any]] = []
    for exp in resume.experience:
        raw_type = (exp.experience_type or "full_time").lower()
        display_type = _EXPERIENCE_TYPE_DISPLAY.get(raw_type, "Full-time")
        responsibilities = list(getattr(exp, "responsibilities", []) or []) or [
            ln.strip() for ln in (exp.description or "").splitlines() if ln.strip()
        ]

        techs = []
        seen_et: Set[str] = set()
        for t in exp.technologies or []:
            ct = t.strip()
            if ct and ct.lower() not in seen_et and ct.lower() not in _NON_TECHNOLOGY_PHRASES:
                seen_et.add(ct.lower())
                techs.append(ct)

        normalized_experience.append({
            "company": exp.company.strip() if exp.company else None,
            "organization": (getattr(exp, "organization", None) or exp.company or "").strip() or None,
            "role": exp.role.strip() if exp.role else None,
            "experience_type": raw_type,
            "employment_type": getattr(exp, "employment_type", None) or raw_type,
            "experience_type_label": display_type,
            "start_date": exp.start_date,
            "end_date": exp.end_date,
            "responsibilities": responsibilities,
            "technologies": techs,
            "achievements": list(getattr(exp, "achievements", []) or []),
        })

    # 6. Certifications & Achievements Normalization (clean separation & link removal)
    normalized_certs: List[Dict[str, Any]] = []
    seen_certs: Set[str] = set()
    for cert in resume.certifications:
        clean_c = cert.strip()
        if not clean_c or _LINK_LINE_RE.search(clean_c):
            if clean_c:
                transformations.append(f"certifications: removed embedded link/non-cert '{clean_c}'")
            continue
        if clean_c.lower() in seen_certs:
            warnings.append(f"Duplicate certification detected: '{clean_c}'")
            continue
        seen_certs.add(clean_c.lower())
        normalized_certs.append(_parse_certification_entry(clean_c))

    proj_names_for_link = [p.name or p.title for p in resume.projects if (p.name or p.title)]
    normalized_achievements = _parse_achievements(resume.achievements, project_names=proj_names_for_link)

    normalized_resume = {
        "profile": normalized_profile,
        "education": normalized_education,
        "skills": skills_norm,
        "projects": normalized_projects,
        "experience": normalized_experience,
        "certifications": normalized_certs,
        "achievements": normalized_achievements,
    }

    report = {
        "status": "completed",
        "transformations": transformations,
        "warnings": warnings,
    }
    return normalized_resume, report
