"""
src/ai/patch_applier.py
Applies validated field patches to CanonicalResume, preserving local technologies,
recording telemetry in metadata.ai_repairs, and setting metadata.ai_used.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import HttpUrl

from src.ai.openai_repair_client import DEFAULT_OPENAI_MODEL, EntityPatch, RepairResponse
from src.ai.repair_planner import RepairRequest
from src.domain_models import CanonicalResume, Education, Experience, Grade, Project, Skill, SkillEvidence


def _apply_field_to_object(obj: Any, field_name: str, value: Any) -> bool:
    """Safely assigns value to obj attribute if attribute exists."""
    if hasattr(obj, field_name):
        # Handle HttpUrl conversion if needed
        attr_type = type(getattr(obj, field_name))
        if field_name.endswith("_url") or field_name == "link":
            if isinstance(value, str):
                v_str = value if value.startswith(("http://", "https://")) else f"https://{value}"
                setattr(obj, field_name, HttpUrl(v_str))
                return True
        setattr(obj, field_name, value)
        return True
    return False


def apply_patches(
    canonical_resume: CanonicalResume,
    repair_response: RepairResponse,
    repair_request: RepairRequest,
    accepted_patches: List[EntityPatch],
    validation_errors: Optional[List[Dict[str, Any]]] = None,
) -> CanonicalResume:
    """
    Applies validated patches to the internal CanonicalResume object.
    Updates metadata.ai_repairs and sets metadata.ai_used flag.
    """
    validation_errors = validation_errors or []
    accepted_fields_log: List[Dict[str, Any]] = []
    evidence_spans: List[str] = []
    confidences: List[float] = []

    profile = canonical_resume.profile
    contact = profile.contact

    if isinstance(repair_request.targets, list):
        authorized_keys = {
            (t.entity_type, t.entity_index, f)
            for t in repair_request.targets
            for f in (t.fields + (["start_date", "end_date"] if "dates" in t.fields else []))
        }
    else:
        authorized_keys = set()

    for entity in accepted_patches:
        e_type = entity.entity_type
        e_idx = entity.entity_index

        for fp in entity.fields:
            if authorized_keys and (e_type, e_idx, fp.field) not in authorized_keys:
                continue
            applied = False
            f_name = fp.field
            val = fp.value
            confidences.append(fp.confidence)
            if fp.evidence:
                evidence_spans.append(fp.evidence)

            # -----------------------------------------------------
            # 1. Profile Patches
            # -----------------------------------------------------
            if e_type == "profile":
                if f_name == "full_name":
                    profile.full_name = str(val)
                    applied = True
                elif f_name == "summary":
                    profile.summary = str(val)
                    applied = True
                elif f_name in ("location", "email", "phone_raw", "phone_e164", "linkedin_url", "github_url", "portfolio_url"):
                    applied = _apply_field_to_object(contact, f_name, val)

            # -----------------------------------------------------
            # 2. Education Patches
            # -----------------------------------------------------
            elif e_type == "education":
                if e_idx is not None and e_idx < len(canonical_resume.education):
                    edu = canonical_resume.education[e_idx]
                    if f_name == "grade" and isinstance(val, (str, dict)):
                        raw_g = val if isinstance(val, str) else str(val.get("raw", ""))
                        edu.grade = Grade(raw=raw_g)
                        applied = True
                    else:
                        applied = _apply_field_to_object(edu, f_name, val)
                elif entity.action == "create":
                    new_edu = Education(
                        institution=str(val) if f_name == "institution" else None,
                        degree=str(val) if f_name == "degree" else None,
                    )
                    canonical_resume.education.append(new_edu)
                    applied = True

            # -----------------------------------------------------
            # 3. Experience Patches
            # -----------------------------------------------------
            elif e_type == "experience":
                if e_idx is not None and e_idx < len(canonical_resume.experience):
                    exp = canonical_resume.experience[e_idx]
                    if f_name == "technologies":
                        tech_list = [t.strip() for t in val.split(",") if t.strip()] if isinstance(val, str) else list(val or [])
                        seen = {t.lower() for t in exp.technologies}
                        for t in tech_list:
                            if t and t.lower() not in seen:
                                exp.technologies.append(t)
                                seen.add(t.lower())
                        applied = True
                    else:
                        applied = _apply_field_to_object(exp, f_name, val)
                elif entity.action == "create" or (e_idx is not None and e_idx >= len(canonical_resume.experience)):
                    # Promote from unresolved block
                    new_exp = Experience(
                        company=str(val) if f_name == "company" else None,
                        role=str(val) if f_name == "role" else None,
                        confidence=fp.confidence,
                    )
                    canonical_resume.experience.append(new_exp)
                    applied = True

            # -----------------------------------------------------
            # 4. Project Patches
            # -----------------------------------------------------
            elif e_type == "project":
                if e_idx is not None and e_idx < len(canonical_resume.projects):
                    proj = canonical_resume.projects[e_idx]
                    if f_name == "technologies":
                        tech_list = [t.strip() for t in val.split(",") if t.strip()] if isinstance(val, str) else list(val or [])
                        seen = {t.lower() for t in proj.technologies}
                        for t in tech_list:
                            if t and t.lower() not in seen:
                                proj.technologies.append(t)
                                seen.add(t.lower())
                        applied = True
                    else:
                        applied = _apply_field_to_object(proj, f_name, val)
                elif entity.action == "create" or (e_idx is not None and e_idx >= len(canonical_resume.projects)):
                    new_proj = Project(
                        title=str(val) if f_name in ("title", "name") else None,
                        confidence=fp.confidence,
                    )
                    canonical_resume.projects.append(new_proj)
                    applied = True

            # -----------------------------------------------------
            # 5. Skill Patches
            # -----------------------------------------------------
            elif e_type == "skill":
                if f_name == "canonical_name":
                    skill_name = str(val).strip()
                    # Check if already in skills
                    existing_skill = next((s for s in canonical_resume.skills if s.canonical_name.lower() == skill_name.lower()), None)
                    if existing_skill:
                        if fp.confidence > existing_skill.confidence:
                            existing_skill.confidence = fp.confidence
                        applied = True
                    else:
                        new_sk = Skill(
                            canonical_name=skill_name,
                            confidence=fp.confidence,
                            evidence=[SkillEvidence(text=fp.evidence or skill_name, source_section="skills")],
                        )
                        canonical_resume.skills.append(new_sk)
                        applied = True

            if applied:
                accepted_fields_log.append({
                    "entity_type": e_type,
                    "entity_index": e_idx,
                    "field": f_name,
                    "value": str(val) if not isinstance(val, (int, float, bool, list, dict)) else val,
                    "confidence": fp.confidence,
                    "evidence": fp.evidence,
                })

    # Prepare rejected fields summary
    rejected_fields_log: List[Dict[str, Any]] = [
        {
            "entity_type": err.get("entity_type"),
            "entity_index": err.get("entity_index"),
            "field": err.get("field"),
            "value": err.get("value"),
            "reason": err.get("reason"),
        }
        for err in validation_errors
    ]

    avg_ai_confidence = round(sum(confidences) / len(confidences), 2) if confidences else 0.0

    repair_record = {
        "repair_id": repair_response.repair_id,
        "model": getattr(repair_response, "model_name", None) or os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
        "triggered_at": datetime.now(timezone.utc).isoformat(),
        "targets": [t.model_dump() for t in repair_request.targets],
        "accepted_fields": accepted_fields_log,
        "rejected_fields": rejected_fields_log,
        "ai_confidence": avg_ai_confidence,
        "evidence_spans": evidence_spans,
        "validation_errors": validation_errors,
        "tokens_prompt": repair_response.tokens_prompt,
        "tokens_completion": repair_response.tokens_completion,
        "latency_ms": repair_response.latency_ms,
    }

    ai_repairs = canonical_resume.metadata.setdefault("ai_repairs", [])
    ai_repairs.append(repair_record)

    # Set ai_used = true ONLY when at least one patch is accepted
    has_accepted = len(accepted_fields_log) > 0
    canonical_resume.metadata["ai_used"] = has_accepted
    canonical_resume.metadata["ai_called_for_projects_or_experience"] = True

    return canonical_resume
