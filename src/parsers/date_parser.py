"""
src/parsers/date_parser.py
Centralized date parsing and normalization for education, experience, and projects.
Supports Month YYYY, dotted months, MM/YYYY, YYYY-MM, abbreviated 'YY ranges,
seasons, 'Present' / 'Current' / 'Pursuing', and expected graduation context.

Flow Role:
    Called by education_parser, experience_parser, projects_parser, repair_validator,
    resume_validator, and data_normalizer to standardize raw date spans into ISO
    strings ('YYYY-MM' / 'YYYY') and validate chronological order.
"""

from __future__ import annotations

import calendar
import datetime
import re
from typing import Any, Dict, Optional, Tuple

from src.parsers.knowledge_base import load_knowledge_base

# =========================================================================
# SECTION 1: Month/Season Tables & Regex Building Blocks
# =========================================================================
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
DD_MM_YYYY_TOKEN = rf"(?:0?[1-9]|[12]\d|3[01])\s*[-/]\s*(?:0?[1-9]|1[0-2])\s*[-/]\s*{YEAR_TOKEN}"

DATE_TOKEN = (
    rf"(?:{DD_MM_YYYY_TOKEN}"
    rf"|{MONTH_NAME_TOKEN}\s*,?\s*{YEAR_TOKEN}"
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
SHARED_YEAR_MONTH_RANGE_PATTERN = re.compile(
    rf"({MONTH_NAME_TOKEN})\s*(?:[-–—]|(?:\s+(?:to|until)\s+))\s*({MONTH_NAME_TOKEN})\s*,?\s*({YEAR_TOKEN})",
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
    """Cleans and standardizes individual date string components without guessing invalid dates."""
    if not token:
        return None

    token = token.strip().strip(".,; ")
    if _PRESENT_RE.fullmatch(token):
        return "Present"

    # Abbreviated '22 or `24
    short_m = re.fullmatch(r"['`](\d{2})", token)
    if short_m:
        return _expand_short_year(short_m.group(1))

    # DD/MM/YYYY or DD-MM-YYYY
    dmy_m = re.fullmatch(r"(0?[1-9]|[12]\d|3[01])\s*[-/]\s*(0?[1-9]|1[0-2])\s*[-/]\s*((?:19|20)\d{2})", token)
    if dmy_m:
        day, month, year = int(dmy_m.group(1)), int(dmy_m.group(2)), int(dmy_m.group(3))
        max_day = calendar.monthrange(year, month)[1]
        if day > max_day:
            return token  # Preserve unrecognized/invalid calendar date for validation flagging
        mm = str(month).zfill(2)
        return f"{MONTH_NUM_TO_ABBR[mm]} {year}"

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


def validate_date_value(raw_date: Optional[str]) -> Dict[str, Any]:
    """
    Validates a date string against supported calendar formats without silently inventing dates.
    Supported: YYYY, MM/YYYY, Month YYYY, DD/MM/YYYY, YYYY-MM, Present/Current, Expected graduation.
    """
    if raw_date is None or not str(raw_date).strip():
        return {
            "is_valid": True,
            "original_raw": raw_date,
            "normalized_iso": None,
            "is_current": False,
            "is_expected": False,
            "error": None,
        }

    s = str(raw_date).strip()
    s_no_expected = re.sub(r"^(?:expected(?:\s+graduation)?\s*[:\-]?\s*)", "", s, flags=re.IGNORECASE).strip()
    is_expected = bool(re.search(r"\b(?:expected|pursuing)\b", s, re.IGNORECASE))

    if _PRESENT_RE.fullmatch(s_no_expected):
        return {
            "is_valid": True,
            "original_raw": raw_date,
            "normalized_iso": None,
            "is_current": True,
            "is_expected": is_expected,
            "error": None,
        }

    # Check explicit DD/MM/YYYY or DD-MM-YYYY
    dmy = re.fullmatch(r"(\d{1,2})\s*[-/]\s*(\d{1,2})\s*[-/]\s*(\d{4})", s_no_expected)
    if dmy:
        day, month, year = int(dmy.group(1)), int(dmy.group(2)), int(dmy.group(3))
        if not (1950 <= year <= 2040):
            return {"is_valid": False, "original_raw": raw_date, "normalized_iso": None, "is_current": False, "is_expected": is_expected, "error": f"year out of plausible range: '{raw_date}'"}
        try:
            datetime.date(year, month, day)
        except ValueError as err:
            return {"is_valid": False, "original_raw": raw_date, "normalized_iso": None, "is_current": False, "is_expected": is_expected, "error": f"invalid calendar date '{raw_date}': {err}"}
        return {"is_valid": True, "original_raw": raw_date, "normalized_iso": f"{year:04d}-{month:02d}-{day:02d}", "is_current": False, "is_expected": is_expected, "error": None}

    # Check YYYY-MM
    ym = re.fullmatch(r"(\d{4})\s*-\s*(\d{1,2})", s_no_expected)
    if ym:
        year, month = int(ym.group(1)), int(ym.group(2))
        if not (1950 <= year <= 2040) or not (1 <= month <= 12):
            return {"is_valid": False, "original_raw": raw_date, "normalized_iso": None, "is_current": False, "is_expected": is_expected, "error": f"invalid YYYY-MM date '{raw_date}'"}
        return {"is_valid": True, "original_raw": raw_date, "normalized_iso": f"{year:04d}-{month:02d}", "is_current": False, "is_expected": is_expected, "error": None}

    # Check MM/YYYY
    my = re.fullmatch(r"(\d{1,2})\s*/\s*(\d{4})", s_no_expected)
    if my:
        month, year = int(my.group(1)), int(my.group(2))
        if not (1950 <= year <= 2040) or not (1 <= month <= 12):
            return {"is_valid": False, "original_raw": raw_date, "normalized_iso": None, "is_current": False, "is_expected": is_expected, "error": f"invalid MM/YYYY date '{raw_date}'"}
        return {"is_valid": True, "original_raw": raw_date, "normalized_iso": f"{year:04d}-{month:02d}", "is_current": False, "is_expected": is_expected, "error": None}

    # Check YYYY
    yr = re.fullmatch(r"\d{4}", s_no_expected)
    if yr:
        year = int(s_no_expected)
        if not (1950 <= year <= 2040):
            return {"is_valid": False, "original_raw": raw_date, "normalized_iso": None, "is_current": False, "is_expected": is_expected, "error": f"year out of plausible range '{raw_date}'"}
        return {"is_valid": True, "original_raw": raw_date, "normalized_iso": f"{year:04d}", "is_current": False, "is_expected": is_expected, "error": None}

    # Check Month YYYY or Season YYYY
    month_m = re.fullmatch(rf"({MONTH_NAME_TOKEN})\s*,?\s*(\d{{4}})", s_no_expected, re.IGNORECASE)
    if month_m:
        m_key = month_m.group(1).lower().rstrip(".,")
        year = int(month_m.group(2))
        if m_key in MONTH_MAP and 1950 <= year <= 2040:
            m_num = MONTH_ABBR_TO_NUM[MONTH_MAP[m_key].lower()]
            return {"is_valid": True, "original_raw": raw_date, "normalized_iso": f"{year:04d}-{m_num}", "is_current": False, "is_expected": is_expected, "error": None}

    season_m = re.fullmatch(rf"({SEASON_TOKEN})\s+(\d{{4}})", s_no_expected, re.IGNORECASE)
    if season_m:
        s_key = season_m.group(1).lower()
        year = int(season_m.group(2))
        if s_key in _SEASON_MONTH_ABBR and 1950 <= year <= 2040:
            m_num = MONTH_ABBR_TO_NUM[_SEASON_MONTH_ABBR[s_key].lower()]
            return {"is_valid": True, "original_raw": raw_date, "normalized_iso": f"{year:04d}-{m_num}", "is_current": False, "is_expected": is_expected, "error": None}

    return {
        "is_valid": False,
        "original_raw": raw_date,
        "normalized_iso": None,
        "is_current": False,
        "is_expected": is_expected,
        "error": f"unsupported or malformed date format '{raw_date}'",
    }


def _iso_to_comparable_bounds(iso_str: Optional[str], is_end: bool = False) -> Optional[Tuple[int, int, int]]:
    """Converts normalized ISO date ('YYYY', 'YYYY-MM', 'YYYY-MM-DD') to comparable (Y, M, D)."""
    if not iso_str:
        return None
    parts = [int(p) for p in iso_str.split("-")]
    if len(parts) == 1:
        return (parts[0], 12 if is_end else 1, 31 if is_end else 1)
    if len(parts) == 2:
        max_d = calendar.monthrange(parts[0], parts[1])[1]
        return (parts[0], parts[1], max_d if is_end else 1)
    if len(parts) == 3:
        return (parts[0], parts[1], parts[2])
    return None


def validate_date_sequence(
    start_date: Optional[str],
    end_date: Optional[str],
    is_current: bool = False,
    is_expected: bool = False,
) -> Tuple[bool, Optional[str]]:
    """
    Validates format and chronological ordering of start_date and end_date.
    Returns: (is_valid, error_message)
    """
    start_info = validate_date_value(start_date)
    if not start_info["is_valid"]:
        return False, start_info["error"]

    end_info = validate_date_value(end_date)
    if not end_info["is_valid"]:
        return False, end_info["error"]

    if is_current or end_info["is_current"]:
        return True, None

    s_bound = _iso_to_comparable_bounds(start_info["normalized_iso"], is_end=False)
    e_bound = _iso_to_comparable_bounds(end_info["normalized_iso"], is_end=True)

    if s_bound and e_bound and s_bound > e_bound:
        return False, f"chronological contradiction: start_date '{start_date}' > end_date '{end_date}'"

    # Flag implausible far-future start dates on non-expected entries
    current_year = datetime.date.today().year
    if s_bound and not is_expected and not end_info["is_expected"]:
        if s_bound[0] > current_year + 2:
            return False, f"implausible future start_date '{start_date}'"

    return True, None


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

    shared_yr_match = SHARED_YEAR_MONTH_RANGE_PATTERN.search(text)
    if shared_yr_match:
        yr = shared_yr_match.group(3)
        start_str = normalize_date_token(f"{shared_yr_match.group(1)} {yr}")
        end_str = normalize_date_token(f"{shared_yr_match.group(2)} {yr}")
        return {
            "start_date": start_str,
            "end_date": end_str,
            "graduation_date": end_str if is_grad_context else None,
            "is_expected": is_expected,
            "date_type": "range",
            "raw_match": shared_yr_match.group(0),
        }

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
