"""
src/parsers/education_parser.py
Robust deterministic education parser with block-first segmentation,
multi-degree association, coursework capture, and typed candidate tracking.

Flow Role:
    orchestrator.parse() [Step 3] -> heuristic_parser.extract_education(sections["education"])
      -> parse_education_section()
         1. Detect degree, field of study, institution, dates & grade per line
         2. Group lines into EducationBlock records & merge coursework
         3. Emit List[EducationItem] -> Flows to orchestrator Step 4 validation
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Pattern, Tuple

from src.parsers.date_parser import parse_date_details, parse_date_range
from src.parsers.knowledge_base import load_knowledge_base
from src.schemas import EducationItem

# =========================================================================
# SECTION 1: Knowledge Base Rules, Degree/Field Regexes & Block State Model
# =========================================================================
_KB = load_knowledge_base()
_EDU_KB = _KB.get("education_rules", {})

DEGREE_KEYWORDS: List[str] = list(_EDU_KB.get("degree_patterns", []))
_STRICT_ACRONYMS_SET = {"BE", "ME", "BS", "MS", "BA", "MA", "AA", "AS", "BSc", "MSc", "B.E.", "M.E.", "B.Sc.", "M.Sc."}
_STRICT_DEGREE_RE = re.compile(
    r"\b(B\.?E\.?|M\.?E\.?|B\.?S\.?c?|M\.?S\.?c?|B\.?A\.?|M\.?A\.?|A\.?A\.?|A\.?S\.?)\b"
)
_SECONDARY_DEGREE_RE = re.compile(
    r"\b(Class\s+(?:XII|X|12(?:th)?|10(?:th)?)|(?:Higher|Senior)\s+Secondary|Secondary\s+School|10\s*\+\s*2|HSC|SSC|Matriculation|Intermediate)\b",
    re.IGNORECASE,
)

_COMPILED_DEGREE_PATTERNS: List[Pattern[str]] = [
    re.compile(rf"\b({pat})\b", re.IGNORECASE) for pat in DEGREE_KEYWORDS
]

INSTITUTION_KEYWORDS: List[str] = list(_EDU_KB.get("institution_indicators", []))

_FIELDS_OF_STUDY: List[str] = sorted(
    _EDU_KB.get("fields_of_study", []), key=len, reverse=True
)
_FIELD_FALLBACK_RE: Optional[Pattern[str]] = (
    re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(f) for f in _FIELDS_OF_STUDY) + r")(?!\w)",
        re.IGNORECASE,
    )
    if _FIELDS_OF_STUDY
    else None
)

GRADE_PATTERNS: List[Pattern[str]] = [
    re.compile(pat) for pat in _EDU_KB.get("grade_patterns", [])
]

# Patterns for coursework, minors, or specializations that belong inside an education block
COURSEWORK_RE = re.compile(
    r"^(?:relevant\s+coursework|coursework|core\s+courses|courses|minor(?:\s+in)?|major(?:\s+in)?|specialization(?:\s+in)?|honors?)\s*[:\-–|]\s*(.+)$",
    re.IGNORECASE,
)
COURSEWORK_LINE_START_RE = re.compile(
    r"^(?:relevant\s+coursework|coursework|courses|minor|major|specialization|honors)\b",
    re.IGNORECASE,
)

TABLE_HEADER_KEYWORDS = {
    "year", "degree", "institute", "institution", "score", "marks", "percentage",
    "board", "cgpa", "gpa", "passing", "passed", "duration", "qualification",
    "stream", "branch", "specialization", "school", "college", "s.no", "serial",
}


def _is_table_header_line(line: str) -> bool:
    tokens = set(re.findall(r"\b[a-zA-Z.]+\b", line.lower()))
    matches = tokens & TABLE_HEADER_KEYWORDS
    if len(matches) >= 2:
        if not any(re.search(rf"\b{pat}\b", line, re.I) for pat in [r"b\.?tech", r"m\.?tech", "bachelor", "master", "high school", "senior secondary"]):
            return True
    return False


@dataclass
class EducationBlock:
    """Internal model for an segmented education entry candidate with evidence tracking."""
    raw_lines: List[str] = field(default_factory=list)
    degree_candidates: List[str] = field(default_factory=list)
    institution_candidates: List[str] = field(default_factory=list)
    field_candidates: List[str] = field(default_factory=list)
    date_candidates: List[Tuple[Optional[str], Optional[str]]] = field(default_factory=list)
    grade_candidates: List[str] = field(default_factory=list)
    coursework: List[str] = field(default_factory=list)
    confidence: float = 0.0
    source_spans: List[Tuple[int, int]] = field(default_factory=list)


_ABBREV_INSTITUTION_RE = re.compile(
    r"\b(?:IIT|NIT|IIIT|BITS|VIT|SRM|DTU|NSUT|IIEST|IISc|DAVV|IET|COEP|VJTI|RVCE|BMSCE|MANIT|VNIT|SVNIT|MIT|CMU|UCLA|NYU|Stanford|Harvard|Oxford|Cambridge)\b",
    re.IGNORECASE,
)

_FIELD_DATE_TAIL_RE = re.compile(
    r"(?:\s*[—–\-|,/]\s*(?:expected|present|current|ongoing|jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|(?:19|20)\d{2})\b.*$|"
    r"\s+\b(?:expected|present|current|ongoing)\b.*$|"
    r"\s+\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(?:19|20)\d{2}\b.*$|"
    r"\s+\b(?:19|20)\d{2}\s*(?:[-–—to]+.*)?$)",
    re.IGNORECASE,
)


def _clean_field_of_study(raw_field: Optional[str]) -> Optional[str]:
    if not raw_field:
        return None
    cleaned = _FIELD_DATE_TAIL_RE.sub("", raw_field).strip(" \t,|-–—/:()")
    return cleaned or None


def extract_degree_and_field(text: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Identifies degree title and field of study (specialization) cleanly without
    splitting on 'of' inside 'Bachelor of Technology' or matching ordinary words like 'be'.
    """
    degree: Optional[str] = None
    field: Optional[str] = None

    # 0. Prioritize explicit Class X / Class XII / 10th / 12th markers before school-name words
    # (prevents "Class X — St. Paul Senior Secondary School" from matching "Senior Secondary")
    explicit_sec = re.search(
        r"\b(Class\s+(?:XII|X|12(?:th)?|10(?:th)?)|12th|10th|10\s*\+\s*2|HSC|SSC)\b",
        text,
        re.IGNORECASE,
    )
    if explicit_sec:
        degree = explicit_sec.group(1).strip()

    # 1. Match core degree patterns (ordered compound-first)
    if not degree:
        for pat in _COMPILED_DEGREE_PATTERNS:
            match = pat.search(text)
            if match:
                cand = match.group(1).strip()
                # Ignore "Senior Secondary" / "High School" when it's part of an institution name
                tail_after = text[match.end():].lstrip()
                if cand.lower() in ("senior secondary", "higher secondary", "high school") and re.match(
                    r"^(?:school|academy|convent|vidyalaya|public|institution)\b", tail_after, re.IGNORECASE
                ):
                    continue
                degree = cand
                in_match = re.search(
                    rf"{re.escape(degree)}\s+(?:in|of|–|-)\s+([^,\n\(\)\|]+)", text, re.I
                )
                if in_match:
                    candidate_field = in_match.group(1).strip()
                    if not is_institution_line(candidate_field) and not extract_grade(candidate_field):
                        field = candidate_field
                break

    # 1b. Strict uppercase acronyms (e.g. 'BE', 'BS', 'ME', 'MS', 'BA', 'MA')
    if not degree:
        strict_match = _STRICT_DEGREE_RE.search(text)
        if strict_match:
            candidate = strict_match.group(1)
            if "." in candidate or candidate in _STRICT_ACRONYMS_SET:
                degree = candidate
                in_match = re.search(
                    rf"{re.escape(degree)}\s+(?:in|–|-)\s+([^,\n\(\)\|]+)", text, re.I
                )
                if in_match:
                    field = in_match.group(1).strip()

    # 1c. Secondary and High School qualifications (e.g. 'Class 12', 'Class X', '10+2')
    if not degree:
        sec_match = _SECONDARY_DEGREE_RE.search(text)
        if sec_match:
            degree = sec_match.group(1).strip()
            in_match = re.search(
                rf"{re.escape(degree)}\s+(?:in|–|-)\s+([^,\n\(\)\|]+)", text, re.I
            )
            if in_match:
                candidate_field = in_match.group(1).strip()
                if not is_institution_line(candidate_field) and not extract_grade(candidate_field):
                    field = candidate_field

    # 2. Fallback check for field of study keywords
    if not field and _FIELD_FALLBACK_RE is not None:
        field_match = _FIELD_FALLBACK_RE.search(text)
        if field_match:
            field = field_match.group(0).strip()

    return degree, _clean_field_of_study(field)


def is_institution_line(line: str) -> bool:
    """Checks if a given line contains an educational institution name."""
    lower = line.lower()
    if _ABBREV_INSTITUTION_RE.search(line):
        return True
    return any(
        re.search(rf"\b{re.escape(k)}\b", lower) if len(k) <= 4 else k in lower
        for k in INSTITUTION_KEYWORDS
    )


def _extract_institution_from_segment(text: str) -> Optional[str]:
    """Extracts institution name cleanly from a segmented text snippet, multi-column table row, or collapsed row."""
    for segment in re.split(r"[,|–—;\t]|\s{2,}|\b(?:at|from)\b", text, flags=re.I):
        clean_seg = segment.strip().strip(" ,|•-–")
        if not clean_seg or len(clean_seg) < 3:
            continue
        clean_sub = re.sub(r"\(?\b(?:19|20)\d{2}.*$", "", clean_seg).strip().rstrip("()|-–,")
        clean_sub = re.sub(
            r"\s+[0-9]{1,2}(?:\.[0-9]+)?(?:\s*/\s*[0-9]{1,2}(?:\.[0-9]+)?)?%?\s*$",
            "",
            clean_sub,
        ).strip()
        target = clean_sub if clean_sub and is_institution_line(clean_sub) else clean_seg
        if is_institution_line(target):
            deg, fld = extract_degree_and_field(target)
            dates = parse_date_range(target)
            if not deg and not dates[0] and not dates[1]:
                return target

            # Strip leading years, degree, and field tokens from flattened table rows
            sub = re.sub(r"^\s*\b(?:19|20)\d{2}\b\s*", "", target)
            if deg:
                sub = re.sub(rf"(?<!\w){re.escape(deg)}(?!\w)", "", sub, count=1, flags=re.I)
            if fld:
                sub = re.sub(rf"(?<!\w){re.escape(fld)}(?!\w)", "", sub, count=1, flags=re.I)
            sub = re.sub(r"\b(?:19|20)\d{2}\b.*$", "", sub)
            sub = re.sub(
                r"\s+[0-9]{1,2}(?:\.[0-9]+)?(?:\s*/\s*[0-9]{1,2}(?:\.[0-9]+)?)?%?\s*$",
                "",
                sub,
            ).strip(" |–,-()")
            if sub and is_institution_line(sub):
                sub_deg, _ = extract_degree_and_field(sub)
                if not sub_deg:
                    return sub
    return None


def extract_grade(text: str) -> Optional[str]:
    """Extracts GPA, CGPA, SGPA, percentage, or division value with full scale/percentage formatting."""
    # 1. Percentage match e.g. 85%, 88.4%
    pct_match = re.search(r"([0-9]{1,3}(?:\.[0-9]+)?)\s*%", text, re.IGNORECASE)
    if pct_match:
        return f"{pct_match.group(1).strip()}%"

    # 2. General patterns
    for pattern in GRADE_PATTERNS:
        match = pattern.search(text)
        if match:
            # Handle patterns with optional numerator/denominator groups
            if match.lastindex and match.lastindex >= 2 and match.group(2):
                return f"{match.group(1).strip()}/{match.group(2).strip()}"
            val = match.group(1).strip()
            # If line has percentage, preserve %
            if "%" in text and not val.endswith("%"):
                val = f"{val}%"
            return val

    # 3. Bare GPA / CGPA decimal (e.g. 7.8, 8.42, 9.1) in education table context
    bare_gpa = re.search(r"\b([4-9]\.[0-9]{1,2}|10\.0)\b", text)
    if bare_gpa:
        return bare_gpa.group(1).strip()

    return None
    return None


def _calculate_education_confidence(block: EducationBlock) -> float:
    """Calculates deterministic confidence for an extracted education entry."""
    score = 0.0
    if block.degree_candidates:
        score += 0.35
    if block.institution_candidates:
        score += 0.35
    if block.date_candidates and any(d[0] or d[1] for d in block.date_candidates):
        score += 0.15
    if block.grade_candidates:
        score += 0.15
    return min(1.0, round(score, 2))


def parse_education_blocks(education_text: str) -> List[EducationBlock]:
    """
    Parses education text into structured EducationBlock records using block-first segmentation.
    Supports single-line, multi-line, coursework retention, and multi-degree splitting.
    """
    if not education_text or not education_text.strip():
        return []

    lines = [line.strip() for line in education_text.splitlines() if line.strip()]
    blocks: List[EducationBlock] = []
    current_block: Optional[EducationBlock] = None

    # =========================================================================
    # SECTION 2: Block-First Segmentation Loop & EducationItem Emission
    # Next -> Returned List[EducationItem] feeds orchestrator.parse() & validate_resume().
    # =========================================================================
    for line in lines:
        if _is_table_header_line(line):
            continue

        # Check for coursework / minor / specialization
        if COURSEWORK_LINE_START_RE.search(line):
            if current_block is None:
                current_block = EducationBlock(raw_lines=[line], coursework=[line])
            else:
                current_block.raw_lines.append(line)
                current_block.coursework.append(line)
            continue

        deg, fld = extract_degree_and_field(line)
        inst = is_institution_line(line)
        dates = parse_date_range(line)
        has_dates = bool(dates[0] or dates[1])
        grd = extract_grade(line)
        if inst and not deg and not has_dates and not grd:
            inst_name = line.strip()
        else:
            inst_name = _extract_institution_from_segment(line) or (line if inst and not deg else None)

        # Decide whether to start a new block
        # Start new block if:
        # 1. No current block
        # 2. Current block already has an institution OR degree, and this line introduces a second degree or second institution
        starts_new = False
        if current_block is None:
            starts_new = True
        else:
            has_existing_anchor = bool(current_block.degree_candidates or current_block.institution_candidates)
            has_existing_tail = bool(current_block.date_candidates or current_block.grade_candidates)

            # If current block already has a degree, and this line has a NEW degree
            if deg and current_block.degree_candidates:
                # If there's an institution, date, or separator in either, split!
                if current_block.institution_candidates or has_existing_tail or inst or has_dates:
                    starts_new = True
            # If current block already has an institution, and this line has a NEW institution
            elif inst and current_block.institution_candidates:
                if has_existing_tail or deg or has_dates:
                    starts_new = True

        if starts_new:
            if current_block and (
                current_block.degree_candidates
                or current_block.institution_candidates
                or current_block.date_candidates
            ):
                current_block.confidence = _calculate_education_confidence(current_block)
                blocks.append(current_block)
            current_block = EducationBlock(raw_lines=[line])
        else:
            if current_block is not None:
                current_block.raw_lines.append(line)

        # Accumulate candidates in current block
        if deg and current_block is not None:
            current_block.degree_candidates.append(deg)
        if fld and current_block is not None:
            current_block.field_candidates.append(fld)
        if inst_name and current_block is not None:
            current_block.institution_candidates.append(inst_name)
        elif inst and not current_block.institution_candidates and current_block is not None:
            current_block.institution_candidates.append(line)
        if has_dates and current_block is not None:
            current_block.date_candidates.append(dates)
        if grd and current_block is not None:
            current_block.grade_candidates.append(grd)

    if current_block and (
        current_block.degree_candidates
        or current_block.institution_candidates
        or current_block.date_candidates
    ):
        current_block.confidence = _calculate_education_confidence(current_block)
        blocks.append(current_block)

    return blocks


def parse_education_section(education_text: str) -> List[EducationItem]:
    """
    Deterministic public interface for education section parsing.
    Conforms strictly to standard EducationItem schema while utilizing EducationBlock segmentation.
    """
    blocks = parse_education_blocks(education_text)
    items: List[EducationItem] = []

    for blk in blocks:
        # Nearest degree and field
        degree_val = blk.degree_candidates[0] if blk.degree_candidates else None
        field_val = blk.field_candidates[0] if blk.field_candidates else None

        # Clean field of study if attached to degree string
        if degree_val and not field_val:
            _, fld = extract_degree_and_field(degree_val)
            if fld:
                field_val = fld

        # Nearest institution (strip date, CGPA, percentage tails without altering clean names)
        inst_val = blk.institution_candidates[0] if blk.institution_candidates else None
        if inst_val:
            inst_val = re.sub(r"\b(?:19|20)\d{2}\b.*$", "", inst_val).strip()
            inst_val = re.sub(
                r"[-–—|,(]*\s*(?:cgpa|gpa|percentage|aggregate|marks)\s*[:\-]?\s*\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?\s*%?.*$",
                "",
                inst_val,
                flags=re.IGNORECASE,
            ).strip()
            inst_val = re.sub(r"[-–—|,]\s*\d{1,3}(?:\.\d+)?\s*%.*$", "", inst_val).strip()
            inst_val = inst_val.rstrip("|-–,(").strip() or None

        # Nearest dates and integer years
        start_d, end_d = None, None
        if blk.date_candidates:
            start_d, end_d = blk.date_candidates[0]

        def _extract_year_int(val: Optional[str]) -> Optional[int]:
            if not val:
                return None
            m = re.search(r"\b((?:19|20)\d{2})\b", str(val))
            return int(m.group(1)) if m else None

        start_yr = _extract_year_int(start_d)
        end_yr = _extract_year_int(end_d)
        if end_yr is None and start_yr is not None and end_d is None and blk.raw_lines:
            # Single year mentioned in entry (e.g. "2023" for Class XII) -> graduation/end year
            raw_joined_dates = " ".join(blk.raw_lines)
            if not re.search(r"\b(?:19|20)\d{2}\s*[-–—to]+\s*(?:(?:19|20)\d{2}|present|current|ongoing)\b", raw_joined_dates, re.IGNORECASE):
                end_yr = start_yr
                start_yr = None

        # Nearest grade -> structured cgpa / percentage
        grade_val = blk.grade_candidates[0] if blk.grade_candidates else None
        cgpa_val: Optional[float] = None
        pct_val: Optional[float] = None
        if grade_val:
            pct_m = re.search(r"(\d{1,3}(?:\.\d+)?)\s*%", grade_val)
            cgpa_m = re.search(r"(?:cgpa|gpa)?\s*[:\-]?\s*(\d{1,2}(?:\.\d+)?)(?:\s*/\s*(\d{1,2}(?:\.\d+)?))?", grade_val, re.IGNORECASE)
            if pct_m:
                try:
                    pct_val = float(pct_m.group(1))
                except ValueError:
                    pass
            elif cgpa_m and ("cgpa" in grade_val.lower() or "gpa" in grade_val.lower() or "/" in grade_val):
                try:
                    num = float(cgpa_m.group(1))
                    if num <= 10.0:
                        cgpa_val = num
                except ValueError:
                    pass

        # Explicit backlogs if stated
        backlogs_val: Optional[int] = None
        raw_joined = "\n".join(blk.raw_lines) if blk.raw_lines else ""
        if re.search(r"\b(?:no|zero)\s+backlogs?\b", raw_joined, re.IGNORECASE):
            backlogs_val = 0
        else:
            bl_m = re.search(r"\b(\d+)\s+(?:active\s+)?backlogs?\b|\bbacklogs?\s*[:\-]?\s*(\d+)\b", raw_joined, re.IGNORECASE)
            if bl_m:
                backlogs_val = int(bl_m.group(1) or bl_m.group(2))

        # Course label (preserve short explicit course token like B.Tech/M.Tech/Class XII if present)
        course_val: Optional[str] = degree_val
        course_alias_m = re.search(
            r"\b(B\.?Tech|M\.?Tech|B\.?E\.?|M\.?E\.?|B\.?Sc|M\.?Sc|B\.?C\.A|M\.?C\.A|B\.?Com|M\.?B\.?A|Ph\.?D|Class\s*(?:XII|X|12th|10th)|12th|10th)\b",
            raw_joined,
            re.IGNORECASE,
        )
        if course_alias_m:
            course_val = course_alias_m.group(1)

        items.append(
            EducationItem(
                institution=inst_val,
                degree=degree_val,
                course=course_val,
                field_of_study=field_val,
                specialization=field_val,
                start_date=start_d,
                end_date=end_d,
                start_year=start_yr,
                end_year=end_yr,
                grade_or_gpa=grade_val,
                cgpa=cgpa_val,
                percentage=pct_val,
                backlogs=backlogs_val,
                source_evidence=raw_joined or None,
            )
        )

    return items
