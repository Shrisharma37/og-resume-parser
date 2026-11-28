"""
src/ai/repair_validator.py
Validates every AI entity and field patch against confidence thresholds,
evidence overlap with source context, domain schemas, placeholder rejections,
and chronological consistency.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple
from pydantic import EmailStr, HttpUrl, TypeAdapter, ValidationError

from src.ai.gemini_repair_client import EntityPatch, FieldPatch, RepairResponse
from src.ai.repair_planner import RepairRequest, RepairTarget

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
}

_EMAIL_ADAPTER = TypeAdapter(EmailStr)
_URL_ADAPTER = TypeAdapter(HttpUrl)
_PHONE_FORBIDDEN_RE = re.compile(r"^(?:\d{4}\s*[-–—]\s*\d{4}|\d{1,2}(?:\.\d+)?\s*/\s*10|\d{1,2}\s*%)")


def _is_placeholder(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, str):
        cleaned = val.strip().lower()
        return not cleaned or cleaned in _PLACEHOLDER_VALUES
    return False


def _check_evidence_overlap(evidence: str, source_context: str) -> bool:
    """Verifies that the provided evidence string overlaps the bounded source context."""
    if not evidence or not evidence.strip():
        return False
    ev_lower = evidence.strip().lower()
    ctx_lower = source_context.lower()
    if ev_lower in ctx_lower:
        return True

    # Check token overlap for fuzzy matches
    ev_tokens = set(re.findall(r"\w+", ev_lower))
    ctx_tokens = set(re.findall(r"\w+", ctx_lower))
    if not ev_tokens:
        return False
    overlap_ratio = len(ev_tokens & ctx_tokens) / len(ev_tokens)
    return overlap_ratio >= 0.6


def _validate_dates(start_date: Any, end_date: Any) -> bool:
    """Ensures start_date <= end_date if both are provided."""
    if not start_date or not end_date:
        return True
    s = str(start_date).strip()
    e = str(end_date).strip()
    if e.lower() in ("present", "current", "now"):
        return True
    if re.match(r"^\d{4}(?:-\d{2})?$", s) and re.match(r"^\d{4}(?:-\d{2})?$", e):
        return s <= e
    return True


class RepairValidator:
    """
    Validates RepairResponse against RepairRequest constraints.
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

        # Target map for heuristic confidence comparison
        target_map: Dict[Tuple[str, Any, str], RepairTarget] = {}
        for t in request.targets:
            for f in t.fields:
                target_map[(t.entity_type, t.entity_index, f)] = t
                # Also index with entity_index=None
                target_map[(t.entity_type, None, f)] = t

        for entity in response.patches:
            accepted_fields: List[FieldPatch] = []

            # Check entity date consistency if both dates are present
            entity_dates: Dict[str, Any] = {}
            for fp in entity.fields:
                if fp.field in ("start_date", "end_date"):
                    entity_dates[fp.field] = fp.value

            if "start_date" in entity_dates and "end_date" in entity_dates:
                if not _validate_dates(entity_dates["start_date"], entity_dates["end_date"]):
                    validation_errors.append({
                        "entity_type": entity.entity_type,
                        "entity_index": entity.entity_index,
                        "field": "dates",
                        "value": entity_dates,
                        "reason": "start_date exceeds end_date chronologically",
                    })
                    continue

            for fp in entity.fields:
                err_reason = cls._validate_field_patch(fp, entity, request, target_map)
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
        request: RepairRequest,
        target_map: Dict[Tuple[str, Any, str], RepairTarget],
    ) -> Optional[str]:
        # Rule 1: Confidence threshold
        if fp.confidence < cls.CONFIDENCE_THRESHOLD:
            return f"confidence {fp.confidence:.2f} is below threshold {cls.CONFIDENCE_THRESHOLD}"

        # Rule 2: Must be supported by source
        if not fp.is_supported_by_source:
            return "field is marked is_supported_by_source=False"

        # Rule 3: Evidence must overlap source context
        if not _check_evidence_overlap(fp.evidence, request.source_context):
            return "evidence does not overlap source context"

        # Rule 4: Reject placeholder values
        if _is_placeholder(fp.value):
            return f"value '{fp.value}' is a rejected placeholder"

        # Rule 5: Compare against heuristic confidence if target exists
        target_key = (entity.entity_type, entity.entity_index, fp.field)
        fallback_key = (entity.entity_type, None, fp.field)
        target = target_map.get(target_key) or target_map.get(fallback_key)

        if target:
            current_field_val = None
            if isinstance(target.current_value, dict):
                current_field_val = target.current_value.get(fp.field)
            else:
                current_field_val = target.current_value

            is_field_empty = (
                current_field_val is None
                or current_field_val == ""
                or (isinstance(current_field_val, str) and current_field_val.lower() in _PLACEHOLDER_VALUES)
                or target.reason in ("missing", "placeholder", "validation_failed")
            )
            if not is_field_empty and fp.confidence <= target.heuristic_confidence:
                return (
                    f"AI confidence {fp.confidence:.2f} does not exceed "
                    f"heuristic confidence {target.heuristic_confidence:.2f}"
                )

        # Rule 6: Field-specific domain validation
        field_name = fp.field.lower()
        val_str = str(fp.value).strip() if fp.value is not None else ""

        if field_name == "email":
            try:
                _EMAIL_ADAPTER.validate_python(val_str)
            except ValidationError:
                return f"invalid email format '{val_str}'"

        elif field_name in ("linkedin_url", "github_url", "portfolio_url", "link"):
            url_str = val_str if val_str.startswith(("http://", "https://")) else f"https://{val_str}"
            try:
                _URL_ADAPTER.validate_python(url_str)
            except ValidationError:
                return f"invalid url format '{val_str}'"

        elif field_name == "phone":
            if _PHONE_FORBIDDEN_RE.search(val_str):
                return f"phone value '{val_str}' matches forbidden date or grade pattern"
            digits = re.findall(r"\d", val_str)
            if len(digits) < 7:
                return f"phone value '{val_str}' has fewer than 7 digits"

        elif field_name in ("start_date", "end_date"):
            if val_str.lower() not in ("present", "current", "now"):
                if not re.match(r"^\d{4}(?:-\d{2})?$", val_str) and not re.search(r"\b(?:19|20)\d{2}\b", val_str):
                    return f"unrecognized date format '{val_str}'"

        return None
