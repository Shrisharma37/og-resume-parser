"""
src/parsers/date_parser.py
Centralized date parsing and normalization for education, experience, and projects.
Supports Month YYYY, dotted months, MM/YYYY, YYYY-MM, abbreviated 'YY ranges,
seasons, 'Present' / 'Current' / 'Pursuing', and expected graduation context.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

from src.parsers.knowledge_base import load_knowledge_base

_KB = load_knowledge_base()
_DATE_KB = _KB.get("date_rules", {})
_SEASON_MONTH_ABBR = {
    k.lower(): v for k, v in _DATE_KB.get("season_months", {}).items()
}

MONTH_MAP = {
    "jan": "Jan", "january": "Jan",
    "feb": "Feb", "february": "Feb",
    "mar": "Mar", "march": "Mar",
    "apr": "Apr", "april": "Apr",
    "may": "May",
    "jun": "Jun", "june": "Jun",
    "jul": "Jul", "july": "Jul",
    "aug": "Aug", "august": "Aug",
    "sep": "Sep", "sept": "Sep", "september": "Sep",
    "oct": "Oct", "october": "Oct",
    "nov": "Nov", "november": "Nov",
    "dec": "Dec", "december": "Dec",
}

MONTH_NUM_TO_ABBR = {
    "01": "Jan", "02": "Feb", "03": "Mar", "04": "Apr",
    "05": "May", "06": "Jun", "07": "Jul", "08": "Aug",
    "09": "Sep", "10": "Oct", "11": "Nov", "12": "Dec",
}

MONTH_ABBR_TO_NUM = {
    "jan": "01", "feb": "02", "mar": "03", "apr": "04",
    "may": "05", "jun": "06", "jul": "07", "aug": "08",
    "sep": "09", "oct": "10", "nov": "11", "dec": "12",
}

YEAR_TOKEN = r"(?:19|20)\d{2}"
SHORT_YEAR_TOKEN = r"['`]\d{2}"
MONTH_NAME_TOKEN = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
)
SEASON_TOKEN = r"(?:Spring|Summer|Monsoon|Fall|Autumn|Winter)"
MM_YYYY_TOKEN = rf"(?:0?[1-9]|1[0-2])\s*/\s*{YEAR_TOKEN}"
YYYY_MM_TOKEN = rf"{YEAR_TOKEN}\s*-\s*(?:0?[1-9]|1[0-2])"

DATE_TOKEN = (
    rf"(?:{MONTH_NAME_TOKEN}\s*,?\s*{YEAR_TOKEN}"
    rf"|{SEASON_TOKEN}\s+{YEAR_TOKEN}"
    rf"|{MM_YYYY_TOKEN}"
    rf"|{YYYY_MM_TOKEN}"
    rf"|{YEAR_TOKEN}"
    rf"|{SHORT_YEAR_TOKEN})"
)
PRESENT_TOKEN = r"(?:Present|Current|Ongoing|Till\s+Date|Now|Pursuing|Currently\s+Pursuing)"

DATE_RANGE_PATTERN = re.compile(
    rf"({DATE_TOKEN})\s*(?:[-–—]|(?:\s+(?:to|until)\s+))\s*({DATE_TOKEN}|{PRESENT_TOKEN})",
    re.IGNORECASE,
)
SINGLE_DATE_PATTERN = re.compile(rf"(?<!\d)({DATE_TOKEN})(?!\d)", re.IGNORECASE)

GRADUATION_CONTEXT_RE = re.compile(
    r"\b(?:expected\s+(?:graduation|completion|passout|in)?|graduation|graduating(?:\s+in)?|class\s+of|pursuing)\b",
    re.IGNORECASE,
)
_PRESENT_RE = re.compile(rf"^(?:{PRESENT_TOKEN})$", re.IGNORECASE)


def _expand_short_year(two_digits: str) -> str:
    yy = int(two_digits)
    return f"19{yy:02d}" if yy >= 70 else f"20{yy:02d}"


def normalize_date_token(token: Optional[str]) -> Optional[str]:
    """Cleans and standardizes individual date string components."""
    if not token:
        return None

    token = token.strip().strip(".,; ")
    if _PRESENT_RE.fullmatch(token):
        return "Present"

    # Abbreviated '22 or `24
    short_m = re.fullmatch(r"['`](\d{2})", token)
    if short_m:
        return _expand_short_year(short_m.group(1))

    # MM/YYYY
    mm_yyyy = re.fullmatch(r"(0?[1-9]|1[0-2])\s*/\s*((?:19|20)\d{2})", token)
    if mm_yyyy:
        mm = mm_yyyy.group(1).zfill(2)
        return f"{MONTH_NUM_TO_ABBR[mm]} {mm_yyyy.group(2)}"

    # YYYY-MM
    yyyy_mm = re.fullmatch(r"((?:19|20)\d{2})\s*-\s*(0?[1-9]|1[0-2])", token)
    if yyyy_mm:
        mm = yyyy_mm.group(2).zfill(2)
        return f"{MONTH_NUM_TO_ABBR[mm]} {yyyy_mm.group(1)}"

    # Season YYYY
    season_m = re.fullmatch(rf"({SEASON_TOKEN})\s+((?:19|20)\d{{2}})", token, re.IGNORECASE)
    if season_m:
        abbr = _SEASON_MONTH_ABBR.get(season_m.group(1).lower())
        if abbr:
            return f"{abbr} {season_m.group(2)}"

    # Month YYYY (with optional dot/comma e.g. Sept. 2023)
    month_m = re.fullmatch(rf"({MONTH_NAME_TOKEN})\s*,?\s*((?:19|20)\d{{2}})", token, re.IGNORECASE)
    if month_m:
        month_part = month_m.group(1).lower().rstrip(".,")
        if month_part in MONTH_MAP:
            return f"{MONTH_MAP[month_part]} {month_m.group(2)}"

    if re.fullmatch(r"(?:19|20)\d{2}", token):
        return token

    return token


def normalize_iso_date(value: Optional[str]) -> Optional[str]:
    """Normalize parsed date tokens to ISO-like YYYY-MM or YYYY strings (None for Present)."""
    if not value:
        return None

    normalized = normalize_date_token(value)
    if not normalized or normalized == "Present":
        return None

    m = re.fullmatch(r"([A-Za-z]{3})\s+((?:19|20)\d{2})", normalized)
    if m:
        month_num = MONTH_ABBR_TO_NUM.get(m.group(1).lower())
        if month_num:
            return f"{m.group(2)}-{month_num}"

    if re.fullmatch(r"(?:19|20)\d{2}", normalized):
        return normalized

    return normalized


def parse_date_details(text: str) -> Dict[str, Any]:
    """
    Parses date details with semantic context (start, end, expected graduation, etc.).
    Prevents graduation dates from being indistinguishable from past end dates.
    """
    if not text:
        return {
            "start_date": None,
            "end_date": None,
            "graduation_date": None,
            "is_expected": False,
            "date_type": "none",
            "raw_match": "",
        }

    is_grad_context = bool(GRADUATION_CONTEXT_RE.search(text))
    is_expected = bool(re.search(r"\b(?:expected|pursuing)\b", text, re.IGNORECASE))

    range_match = DATE_RANGE_PATTERN.search(text)
    if range_match:
        start_str = normalize_date_token(range_match.group(1))
        end_str = normalize_date_token(range_match.group(2))
        return {
            "start_date": start_str,
            "end_date": end_str,
            "graduation_date": end_str if is_grad_context else None,
            "is_expected": is_expected,
            "date_type": "range",
            "raw_match": range_match.group(0),
        }

    single_matches = list(SINGLE_DATE_PATTERN.finditer(text))
    if len(single_matches) >= 2:
        start_str = normalize_date_token(single_matches[0].group(1))
        end_str = normalize_date_token(single_matches[1].group(1))
        return {
            "start_date": start_str,
            "end_date": end_str,
            "graduation_date": end_str if is_grad_context else None,
            "is_expected": is_expected,
            "date_type": "range",
            "raw_match": f"{single_matches[0].group(0)} {single_matches[1].group(0)}",
        }

    if len(single_matches) == 1:
        d = normalize_date_token(single_matches[0].group(1))
        return {
            "start_date": None,
            "end_date": d,
            "graduation_date": d if is_grad_context else None,
            "is_expected": is_expected or is_grad_context,
            "date_type": "expected_graduation" if is_grad_context else "single_date",
            "raw_match": single_matches[0].group(0),
        }

    return {
        "start_date": None,
        "end_date": None,
        "graduation_date": None,
        "is_expected": False,
        "date_type": "none",
        "raw_match": "",
    }


def parse_date_range(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Parses start and end dates from a text snippet safely."""
    details = parse_date_details(text)
    return details["start_date"], details["end_date"]


def extract_date_range(text: str) -> Optional[Dict[str, Any]]:
    """Extracts start and end dates from a text string with context."""
    if not text:
        return None

    details = parse_date_details(text)
    if details["date_type"] == "none":
        return None

    raw_end = details["end_date"]
    is_current = bool(raw_end and raw_end.lower() == "present")

    return {
        "start_date": details["start_date"],
        "end_date": None if is_current else raw_end,
        "graduation_date": details["graduation_date"],
        "is_expected": details["is_expected"],
        "is_current": is_current,
        "raw_match": details.get("raw_match", ""),
    }
