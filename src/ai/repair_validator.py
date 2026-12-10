"""
src/ai/repair_validator.py
Strict validation and authorization gate for every AI entity and field patch.
Enforces exact target authorization, protected deterministic fields, strict
evidence traceability to original text, placeholder rejection, and date checks.

Flow Role:
    OpenAIRepairClient.repair() -> RepairValidator.validate(response, request)
      -> Splits proposed patches into (accepted_entity_patches, validation_errors)
      -> Flows to patch_applier.apply_patches().
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple
from pydantic import EmailStr, HttpUrl, TypeAdapter, ValidationError

from src.ai.openai_repair_client import EntityPatch, FieldPatch, RepairResponse
from src.ai.repair_planner import RepairRequest, RepairTarget
from src.parsers.date_parser import validate_date_sequence, validate_date_value
from src.parsers.skills_constants import CANONICAL_SKILL_MAP
from src.validation.profile_validator import (
    validate_full_name,
    validate_github_url,
    validate_linkedin_url,
)

# =========================================================================
# SECTION 1: Placeholders, Evidence Grounding & Domain Constraint Helpers
# =========================================================================
_PLACEHOLDER_VALUES: Set[str] = {
    "unknown company",
    "unknown",
    "n/a",
    "na",
    "not specified",
    "not available",
    "untitled",
    "untitled project",
    "project",
    "unknown project",
    "unknown role",
    "unknown title",
    "none",
    "null",
    "tbd",
    "todo",
    "lorem ipsum",
    "example",
    "sample",
    "dummy",
    "placeholder",
    "company name",
    "project title",
    "your name",
    "test company",
    "test project",
    "skills",
    "education",
    "projects",
}

_ONGOING_WORDS_RE = re.compile(
    r"\b(?:present|current|currently|now|ongoing|till\s*date|to\s*date)\b",
    re.IGNORECASE,
)
_ASPIRATIONAL_RE = re.compile(
    r"\b(?:interested\s+in\s+learning|currently\s+learning|want\s+to\s+learn|eager\s+to\s+learn)\b",
    re.IGNORECASE,
)

_EMAIL_ADAPTER = TypeAdapter(EmailStr)
_URL_ADAPTER = TypeAdapter(HttpUrl)
_PHONE_FORBIDDEN_RE = re.compile(r"^(?:\d{4}\s*[-–—]\s*\d{4}|\d{1,2}(?:\.\d+)?\s*/\s*10|\d{1,2}\s*%)")
_PROJECT_ROLE_ACTION_VERB_RE = re.compile(
    r"^(?:[•·\-\*▪\u2022]+\s*)?(?:built|developed|designed|implemented|created|engineered|architected|deployed|managed|configured|integrated|automated|wrote|optimized|improved|reduced|increased|analyzed|trained|evaluated|tested|using|used|building|developing|designing|implementing|creating|worked)\b",
    re.IGNORECASE,
)
_PROJECT_ROLE_CLAUSE_RE = re.compile(
    r"\b(?:pipelines?|endpoints?|components?|modules?|features?|services?|models?|queries|metrics|accuracy|latency|throughput)\b",
    re.IGNORECASE,
)
_CANONICAL_SKILL_LOWER = {k.lower() for k in CANONICAL_SKILL_MAP} | {v.lower() for v in CANONICAL_SKILL_MAP.values()}

_STRICT_EVIDENCE_FIELDS: Set[str] = {
    "full_name",
    "institution",
    "company",
    "grade",
    "cgpa",
    "sgpa",
    "percentage",
    "start_date",
    "end_date",
    "email",
    "phone",
    "phone_raw",
    "phone_e164",
    "title",
    "name",
    "canonical_name",
    "certifications",
}
_STOPWORDS: Set[str] = {"the", "and", "for", "with", "in", "at", "of", "to", "a", "an", "on", "as", "by"}


def _is_placeholder(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, str):
        cleaned = val.strip().lower()
        return not cleaned or cleaned in _PLACEHOLDER_VALUES
    return False


def _normalize_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _check_evidence_grounding(
    field_name: str,
    value: Any,
    evidence: str,
    corpus: str,
) -> Tuple[bool, Optional[str]]:
    """
    Verifies both evidence traceability to the original resume corpus AND grounding
    of the proposed AI value inside that evidence/corpus so real-snippet spoofing
    cannot smuggle fabricated claims, dates, grades, companies, or skills.
    """
    if not evidence or not evidence.strip():
        return False, "missing evidence snippet"

    ev_norm = _normalize_for_match(evidence)
    corpus_norm = _normalize_for_match(corpus)
    if not corpus_norm:
        return False, "empty source corpus"

    f_low = field_name.lower()
    is_exact_substring = ev_norm in corpus_norm
    val_str = str(value or "").strip()
    val_norm = _normalize_for_match(val_str)

    if f_low in _STRICT_EVIDENCE_FIELDS:
        if not is_exact_substring:
            return False, f"strict field '{field_name}' evidence must match original text exactly"

        if val_norm:
            if f_low in ("start_date", "end_date"):
                if val_norm in ("present", "current", "now"):
                    if not _ONGOING_WORDS_RE.search(ev_norm):
                        return False, f"ongoing date '{val_str}' is not supported by evidence text"
                else:
                    yr_m = re.search(r"\b(19|20)\d{2}\b", val_norm)
                    if yr_m and yr_m.group(0) not in ev_norm:
                        return False, f"date value '{val_str}' year not found in evidence"
            elif f_low in ("grade", "cgpa", "sgpa", "percentage"):
                nums = re.findall(r"\d+(?:\.\d+)?", val_norm)
                if nums and not all(n in ev_norm for n in nums):
                    return False, f"grade value '{val_str}' numbers not grounded in evidence"
            elif len(val_norm) >= 2:
                # Proposed strict entity value must be directly grounded in its quoted evidence snippet
                if val_norm not in ev_norm:
                    return False, f"proposed value '{val_str}' not grounded in source evidence"
        return True, None

    # Narrative / summary / description / location / role / technologies
    if not is_exact_substring:
        ev_tokens = [t for t in re.findall(r"[a-z0-9+#.]+", ev_norm) if t not in _STOPWORDS]
        corpus_tokens = set(re.findall(r"[a-z0-9+#.]+", corpus_norm))
        if not ev_tokens:
            return False, "evidence contains no substantive tokens"
        overlap_ratio = len(set(ev_tokens) & corpus_tokens) / len(set(ev_tokens))
        if overlap_ratio < 0.75:
            return False, "evidence does not overlap source context sufficiently"

    # Ground proposed value directly against its evidence snippet (blocks unrelated-snippet spoofing)
    if val_norm:
        if _ASPIRATIONAL_RE.search(val_norm):
            return False, f"aspirational phrasing in '{field_name}' cannot be accepted as verified fact"

        ev_words = set(re.findall(r"[a-z0-9+#.]+", ev_norm))

        if f_low == "technologies":
            items = [it.strip().lower() for it in re.split(r"[,;|\n]+", val_norm) if it.strip()]
            ev_canonical = {
                CANONICAL_SKILL_MAP[t].lower()
                for t in ev_words
                if t in CANONICAL_SKILL_MAP
            }
            for item in items:
                if item in _PLACEHOLDER_VALUES:
                    return False, f"placeholder technology '{item}' rejected"
                if item not in ev_norm:
                    item_canon = CANONICAL_SKILL_MAP.get(item, item).lower()
                    item_toks = [t for t in re.findall(r"[a-z0-9+#.]+", item) if t not in _STOPWORDS]
                    tok_match = bool(item_toks) and all(t in ev_words for t in item_toks)
                    if not tok_match and item_canon not in ev_canonical:
                        return False, f"proposed technology '{item}' lacks supporting evidence in quoted snippet"
        elif f_low in ("role", "location"):
            val_tokens = [t for t in re.findall(r"[a-z0-9+#.]+", val_norm) if len(t) >= 2 and t not in _STOPWORDS]
            if val_tokens:
                val_overlap = len(set(val_tokens) & ev_words) / len(set(val_tokens))
                if val_overlap < 0.65:
                    return False, f"proposed {field_name} '{val_str}' is not supported by evidence tokens"
        elif f_low in ("description", "summary"):
            val_nums = re.findall(r"\b\d+(?:\.\d+)?\b", val_norm)
            for num in val_nums:
                if num not in ev_norm:
                    return False, f"numeric claim '{num}' in {field_name} is fabricated (absent from evidence)"
            val_tokens = [t for t in re.findall(r"[a-z0-9+#.]+", val_norm) if len(t) >= 3 and t not in _STOPWORDS]
            if len(val_tokens) >= 3:
                val_overlap = len(set(val_tokens) & ev_words) / len(set(val_tokens))
                if val_overlap < 0.55:
                    return False, f"proposed {field_name} is insufficiently grounded in evidence snippet"

    return True, None


def _validate_dates(start_date: Any, end_date: Any) -> Tuple[bool, Optional[str]]:
    """Ensures both dates are valid formats and start_date <= end_date chronologically."""
    ok, err = validate_date_sequence(
        str(start_date) if start_date is not None else None,
        str(end_date) if end_date is not None else None,
    )
    return ok, err


# =========================================================================
# SECTION 2: Patch Authorization & Multi-Rule Gatekeeper
# Enforces chronological dates, confidence >= 0.70, exact target ownership,
# non-overwriting of high-confidence Python extractions, and project.role guards.
# =========================================================================
class RepairValidator:
    """
    Strict validation and authorization gate for RepairResponse against RepairRequest.
    """

    CONFIDENCE_THRESHOLD = 0.70

    @classmethod
    def validate(
        cls,
        response: RepairResponse,
        request: RepairRequest,
    ) -> Tuple[List[EntityPatch], List[Dict[str, Any]]]:
        """
        Validates all entity and field patches.
        Returns:
            (accepted_entity_patches, validation_errors)
        """
        accepted_entities: List[EntityPatch] = []
        validation_errors: List[Dict[str, Any]] = []

        # Build STRICT authorization map: (entity_type, entity_index, field_name) -> RepairTarget
        # Zero permissive wildcard fallbacks.
        target_map: Dict[Tuple[str, Optional[int], str], RepairTarget] = {}
        authorized_entities: Set[Tuple[str, Optional[int]]] = set()
        for t in request.targets:
            authorized_entities.add((t.entity_type, t.entity_index))
            for f in t.fields:
                target_map[(t.entity_type, t.entity_index, f)] = t
                if f == "dates":
                    target_map[(t.entity_type, t.entity_index, "start_date")] = t
                    target_map[(t.entity_type, t.entity_index, "end_date")] = t
                if f == "title" and t.entity_type == "project":
                    target_map[(t.entity_type, t.entity_index, "name")] = t
                if f == "name" and t.entity_type == "project":
                    target_map[(t.entity_type, t.entity_index, "title")] = t

        grounding_corpus = request.original_text or request.source_context

        for entity in response.patches:
            if entity.action == "reject":
                continue

            accepted_fields: List[FieldPatch] = []

            # Reject invalid negative entity index
            if entity.entity_index is not None and entity.entity_index < 0:
                validation_errors.append({
                    "entity_type": entity.entity_type,
                    "entity_index": entity.entity_index,
                    "field": "__entity__",
                    "value": None,
                    "reason": f"invalid negative entity_index {entity.entity_index}",
                })
                continue

            # Check entity date consistency if both dates are present
            entity_dates: Dict[str, Any] = {}
            for fp in entity.fields:
                if fp.field in ("start_date", "end_date"):
                    entity_dates[fp.field] = fp.value

            if "start_date" in entity_dates and "end_date" in entity_dates:
                ok_seq, seq_err = _validate_dates(entity_dates["start_date"], entity_dates["end_date"])
                if not ok_seq:
                    validation_errors.append({
                        "entity_type": entity.entity_type,
                        "entity_index": entity.entity_index,
                        "field": "dates",
                        "value": entity_dates,
                        "reason": f"start_date exceeds end_date chronologically ({seq_err})",
                    })
                    continue

            for fp in entity.fields:
                err_reason = cls._validate_field_patch(fp, entity, grounding_corpus, target_map)
                if err_reason:
                    validation_errors.append({
                        "entity_type": entity.entity_type,
                        "entity_index": entity.entity_index,
                        "field": fp.field,
                        "value": fp.value,
                        "confidence": fp.confidence,
                        "reason": err_reason,
                    })
                else:
                    accepted_fields.append(fp)

            if accepted_fields:
                accepted_entities.append(
                    EntityPatch(
                        entity_type=entity.entity_type,
                        entity_index=entity.entity_index,
                        action=entity.action,
                        fields=accepted_fields,
                    )
                )

        return accepted_entities, validation_errors

    @classmethod
    def _validate_field_patch(
        cls,
        fp: FieldPatch,
        entity: EntityPatch,
        grounding_corpus: str,
        target_map: Dict[Tuple[str, Optional[int], str], RepairTarget],
    ) -> Optional[str]:
        # Rule 1: Confidence threshold
        if fp.confidence < cls.CONFIDENCE_THRESHOLD:
            return f"confidence {fp.confidence:.2f} is below threshold {cls.CONFIDENCE_THRESHOLD}"

        # Rule 2: Must be marked supported by source
        if not fp.is_supported_by_source:
            return "field is marked is_supported_by_source=False"

        # Rule 3: Strict Target Authorization (must match exact entity_type, entity_index, field)
        exact_key = (entity.entity_type, entity.entity_index, fp.field)
        target = target_map.get(exact_key)
        if target is None:
            return (
                f"unauthorized patch: ({entity.entity_type}, index={entity.entity_index}, "
                f"field='{fp.field}') was not requested"
            )

        # Reject unauthorized 'create' action unless target came from validation_failed unresolved block
        if entity.action == "create" and target.reason != "validation_failed":
            return f"unauthorized create action on target '{entity.entity_type}.{fp.field}'"

        # Rule 4: Reject placeholder values
        if _is_placeholder(fp.value):
            return f"value '{fp.value}' is a rejected placeholder"

        # Rule 5: Protect verified deterministic fields from AI overwrites
        current_field_val = None
        if isinstance(target.current_value, dict):
            current_field_val = target.current_value.get(fp.field)
        else:
            current_field_val = target.current_value

        is_field_empty = (
            current_field_val is None
            or current_field_val == ""
            or (isinstance(current_field_val, str) and current_field_val.strip().lower() in _PLACEHOLDER_VALUES)
            or target.reason in ("missing", "placeholder", "validation_failed")
        )
        if not is_field_empty:
            if target.heuristic_confidence >= cls.CONFIDENCE_THRESHOLD and target.reason != "contradictory":
                return (
                    f"protected deterministic field '{fp.field}' "
                    f"(confidence={target.heuristic_confidence:.2f}) cannot be overwritten"
                )
            if fp.confidence <= target.heuristic_confidence:
                return (
                    f"AI confidence {fp.confidence:.2f} does not exceed "
                    f"heuristic confidence {target.heuristic_confidence:.2f}"
                )

        # Rule 6: Evidence traceability check against original text
        grounded, ground_err = _check_evidence_grounding(fp.field, fp.value, fp.evidence, grounding_corpus)
        if not grounded:
            return ground_err or "evidence does not overlap source context"

        # Rule 6b: Strict validation for project.role (must be a grounded distinct title, not a bullet/tech/invention)
        if entity.entity_type == "project" and fp.field.lower() == "role":
            proj_role_err = cls._validate_project_role_patch(fp, target, grounding_corpus)
            if proj_role_err:
                return proj_role_err

        # Rule 7: Field-specific domain validation
        field_name = fp.field.lower()
        val_str = str(fp.value).strip() if fp.value is not None else ""

        if field_name == "full_name":
            name_res = validate_full_name(val_str)
            if not name_res.is_valid:
                return name_res.reason or f"invalid full_name '{val_str}'"

        elif field_name == "email":
            try:
                _EMAIL_ADAPTER.validate_python(val_str)
            except ValidationError:
                return f"invalid email format '{val_str}'"

        elif field_name == "linkedin_url":
            li_res = validate_linkedin_url(val_str)
            if not li_res.is_valid:
                return li_res.reason or f"invalid LinkedIn URL '{val_str}'"

        elif field_name == "github_url":
            gh_res = validate_github_url(val_str)
            if not gh_res.is_valid:
                return gh_res.reason or f"invalid GitHub URL '{val_str}'"

        elif field_name in ("portfolio_url", "link"):
            url_str = val_str if val_str.startswith(("http://", "https://")) else f"https://{val_str}"
            try:
                _URL_ADAPTER.validate_python(url_str)
            except ValidationError:
                return f"invalid url format '{val_str}'"

        elif field_name in ("phone", "phone_raw", "phone_e164"):
            if _PHONE_FORBIDDEN_RE.search(val_str):
                return f"phone value '{val_str}' matches forbidden date or grade pattern"
            digits = re.findall(r"\d", val_str)
            if not (7 <= len(digits) <= 15):
                return f"phone value '{val_str}' has invalid digit count"

        elif field_name in ("start_date", "end_date"):
            date_info = validate_date_value(val_str)
            if not date_info["is_valid"]:
                return date_info["error"] or f"unrecognized date format '{val_str}'"

        return None

    @classmethod
    def _validate_project_role_patch(
        cls,
        fp: FieldPatch,
        target: RepairTarget,
        grounding_corpus: str,
    ) -> Optional[str]:
        val_raw = str(fp.value or "").strip()
        cleaned = re.sub(r"^\s*[•·\-\*▪\u2022]+\s*", "", val_raw).strip()
        if not cleaned or _is_placeholder(cleaned):
            return "project role value is empty or placeholder"

        cleaned_norm = _normalize_for_match(cleaned)
        ev_norm = _normalize_for_match(fp.evidence or "")
        corpus_norm = _normalize_for_match(grounding_corpus or "")

        # 1. Exact evidence traceability required for project.role (no hallucinated role titles)
        if not ev_norm or not corpus_norm or ev_norm not in corpus_norm:
            return "project role evidence must match original text exactly"
        if cleaned_norm not in ev_norm:
            return f"proposed project role '{cleaned}' is not explicitly supported in evidence snippet"

        # 2. Cannot duplicate project description, bullet clauses, or project title
        if isinstance(target.current_value, dict):
            existing_desc = target.current_value.get("existing_description") or target.current_value.get("description")
            if existing_desc:
                desc_norm = _normalize_for_match(str(existing_desc))
                if cleaned_norm == desc_norm or (len(cleaned_norm) >= 20 and cleaned_norm in desc_norm):
                    return "project role duplicates project description"
            proj_title = target.current_value.get("title")
            if proj_title and cleaned_norm == _normalize_for_match(str(proj_title)):
                return "project role duplicates project title"
        elif isinstance(target.current_value, str) and len(cleaned_norm) >= 25:
            if cleaned_norm in _normalize_for_match(target.current_value):
                # Reject full bullet copy from unresolved snippet
                if _PROJECT_ROLE_ACTION_VERB_RE.match(cleaned) or cleaned.endswith("."):
                    return "project role duplicates descriptive project bullet"

        # 3. Reject full sentences or action-verb descriptive bullets
        if _PROJECT_ROLE_ACTION_VERB_RE.match(cleaned):
            return f"project role '{cleaned}' starts with an action verb (descriptive bullet, not a role title)"
        if len(cleaned.split()) > 6 or len(cleaned) > 60 or (cleaned.endswith(".") and len(cleaned.split()) >= 4):
            return f"project role '{cleaned}' resembles a descriptive sentence rather than a concise role title"
        if _PROJECT_ROLE_CLAUSE_RE.search(cleaned) and len(cleaned.split()) >= 4:
            return f"project role '{cleaned}' describes deliverables rather than a role title"

        # 4. Reject pure technology/tool names masquerading as a role
        tech_parts = [p.strip().lower() for p in re.split(r"[,/|;&]+", cleaned) if p.strip()]
        if tech_parts and all(tp in _CANONICAL_SKILL_LOWER for tp in tech_parts):
            return f"project role '{cleaned}' is a technology name, not a role title"

        return None
