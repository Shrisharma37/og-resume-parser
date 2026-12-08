"""
src/ai/patch_applier.py
Applies validated field patches to CanonicalResume, preserving local technologies,
recording telemetry in metadata.ai_repairs, and setting metadata.ai_used.

Flow Role:
    RepairValidator.validate() -> apply_patches(canonical, resp, req, accepted, errors)
      -> Mutates only authorized entities, logs accepted/rejected audit entries,
         populates manual_review_fields -> LegacyResumeAdapter.to_legacy()
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import HttpUrl

from src.ai.openai_repair_client import DEFAULT_OPENAI_MODEL, EntityPatch, RepairResponse
from src.ai.repair_planner import RepairRequest
from src.domain_models import CanonicalResume, Education, Experience, Grade, Project, Skill, SkillEvidence
from src.schemas import AISuggestionAuditEntry


# =========================================================================
# SECTION 1: Field Assignment & Entity Update / Audit Entry Application
# Loops through validated EntityPatch items and applies each FieldPatch safely
# to Profile, Education, Experience, Project, or Skill models.
# =========================================================================
def _apply_field_to_object(obj: Any, field_name: str, value: Any) -> bool:
    """Safely assigns value to obj attribute if attribute exists, guarding against None overwrites."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return False
    if hasattr(obj, field_name):
        # Handle HttpUrl conversion if needed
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
    audit_entries: List[Dict[str, Any]] = []
    manual_review_fields: List[str] = list(canonical_resume.metadata.get("manual_review_fields", []))
    evidence_spans: List[str] = []
    confidences: List[float] = []
    corpus_low = (repair_request.original_text or repair_request.source_context or "").lower()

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

    # Pre-create containers keyed by (entity_type, entity_index) when action == "create"
    created_entities: Dict[tuple, Any] = {}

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
                    if applied and fp.evidence and not edu.source_evidence:
                        edu.source_evidence = fp.evidence
                elif entity.action == "create":
                    key = ("education", e_idx)
                    if key not in created_entities:
                        created_entities[key] = Education(source_evidence=fp.evidence or None)
                        canonical_resume.education.append(created_entities[key])
                    edu = created_entities[key]
                    if f_name == "grade" and isinstance(val, (str, dict)):
                        raw_g = val if isinstance(val, str) else str(val.get("raw", ""))
                        edu.grade = Grade(raw=raw_g)
                        applied = True
                    else:
                        applied = _apply_field_to_object(edu, f_name, val)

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
                    if applied and fp.evidence and not exp.source_evidence:
                        exp.source_evidence = fp.evidence
                elif entity.action == "create" or (e_idx is not None and e_idx >= len(canonical_resume.experience)):
                    key = ("experience", e_idx)
                    if key not in created_entities:
                        created_entities[key] = Experience(confidence=fp.confidence, source_evidence=fp.evidence or None)
                        canonical_resume.experience.append(created_entities[key])
                    exp = created_entities[key]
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
                    elif f_name in ("title", "name"):
                        proj.title = str(val)
                        applied = True
                    elif f_name == "role":
                        clean_role = str(val or "").strip()
                        if clean_role and (
                            not proj.description
                            or clean_role.lower() != proj.description.strip().lower()
                        ):
                            proj.role = clean_role
                            applied = True
                    else:
                        applied = _apply_field_to_object(proj, f_name, val)
                    if applied and fp.evidence and not proj.source_evidence:
                        proj.source_evidence = fp.evidence
                elif entity.action == "create" or (e_idx is not None and e_idx >= len(canonical_resume.projects)):
                    key = ("project", e_idx)
                    if key not in created_entities:
                        created_entities[key] = Project(confidence=fp.confidence, source_evidence=fp.evidence or None)
                        canonical_resume.projects.append(created_entities[key])
                    proj = created_entities[key]
                    if f_name == "technologies":
                        tech_list = [t.strip() for t in val.split(",") if t.strip()] if isinstance(val, str) else list(val or [])
                        seen = {t.lower() for t in proj.technologies}
                        for t in tech_list:
                            if t and t.lower() not in seen:
                                proj.technologies.append(t)
                                seen.add(t.lower())
                        applied = True
                    elif f_name in ("title", "name"):
                        proj.title = str(val)
                        applied = True
                    elif f_name == "role":
                        clean_role = str(val or "").strip()
                        if clean_role and (
                            not proj.description
                            or clean_role.lower() != proj.description.strip().lower()
                        ):
                            proj.role = clean_role
                            applied = True
                    else:
                        applied = _apply_field_to_object(proj, f_name, val)

            # -----------------------------------------------------
            # 5. Skill Patches
            # -----------------------------------------------------
            elif e_type == "skill":
                if f_name == "canonical_name":
                    skill_name = str(val).strip()
                    existing_skill = next((s for s in canonical_resume.skills if s.canonical_name.lower() == skill_name.lower()), None)
                    if existing_skill:
                        if fp.confidence > existing_skill.confidence:
                            existing_skill.confidence = fp.confidence
                        if fp.evidence and not existing_skill.evidence:
                            existing_skill.evidence.append(SkillEvidence(text=fp.evidence, source_section="skills"))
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
                ev_low = (fp.evidence or "").strip().lower()
                is_exact_ev = bool(ev_low and corpus_low and ev_low in corpus_low)
                ev_strength = "exact" if is_exact_ev else ("contextual" if ev_low else "none")
                # Never treat high confidence alone as proof without exact evidence grounding
                needs_manual_review = (not is_exact_ev) or (fp.confidence < 0.85) or (f_name in ("description", "summary"))
                path_label = f"profile.{f_name}" if e_type == "profile" else f"{'projects' if e_type == 'project' else e_type}[{e_idx}].{f_name}"
                if needs_manual_review and path_label not in manual_review_fields:
                    manual_review_fields.append(path_label)

                field_entry = {
                    "entity_type": e_type,
                    "entity_index": e_idx,
                    "field": f_name,
                    "value": str(val) if not isinstance(val, (int, float, bool, list, dict)) else val,
                    "confidence": fp.confidence,
                    "evidence": fp.evidence,
                    "evidence_strength": ev_strength,
                    "manual_review_required": needs_manual_review,
                }
                accepted_fields_log.append(field_entry)
                audit_entries.append(
                    AISuggestionAuditEntry(
                        repair_id=repair_response.repair_id,
                        entity_type=e_type,
                        entity_index=e_idx,
                        field=f_name,
                        proposed_value=field_entry["value"],
                        status="accepted",
                        confidence=fp.confidence,
                        evidence=fp.evidence,
                        evidence_strength=ev_strength,
                        manual_review_required=needs_manual_review,
                    ).model_dump()
                )

    # =========================================================================
    # SECTION 2: Rejection Audit Logging & Telemetry Finalization
    # Next -> CanonicalResume returns to orchestrator -> LegacyResumeAdapter.to_legacy().
    # =========================================================================
    # Prepare rejected fields summary and audit entries
    rejected_fields_log: List[Dict[str, Any]] = []
    for err in validation_errors:
        rej_entry = {
            "entity_type": err.get("entity_type"),
            "entity_index": err.get("entity_index"),
            "field": err.get("field"),
            "value": err.get("value"),
            "reason": err.get("reason"),
        }
        rejected_fields_log.append(rej_entry)
        audit_entries.append(
            AISuggestionAuditEntry(
                repair_id=repair_response.repair_id,
                entity_type=str(err.get("entity_type") or "unknown"),
                entity_index=err.get("entity_index"),
                field=str(err.get("field") or ""),
                proposed_value=err.get("value"),
                status="rejected",
                confidence=err.get("confidence"),
                evidence=err.get("evidence"),
                rejection_reason=err.get("reason"),
                manual_review_required=True,
            ).model_dump()
        )

    avg_ai_confidence = round(sum(confidences) / len(confidences), 2) if confidences else 0.0

    repair_record = {
        "repair_id": repair_response.repair_id,
        "model": getattr(repair_response, "model_name", None) or os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
        "triggered_at": datetime.now(timezone.utc).isoformat(),
        "targets": [t.model_dump() for t in repair_request.targets],
        "accepted_fields": accepted_fields_log,
        "rejected_fields": rejected_fields_log,
        "audit_trail": audit_entries,
        "ai_confidence": avg_ai_confidence,
        "evidence_spans": evidence_spans,
        "validation_errors": validation_errors,
        "tokens_prompt": repair_response.tokens_prompt,
        "tokens_completion": repair_response.tokens_completion,
        "latency_ms": repair_response.latency_ms,
    }

    ai_repairs = canonical_resume.metadata.setdefault("ai_repairs", [])
    ai_repairs.append(repair_record)
    canonical_resume.metadata.setdefault("ai_audit_trail", []).extend(audit_entries)
    canonical_resume.metadata["manual_review_fields"] = manual_review_fields

    # Set ai_used = true ONLY when at least one patch is accepted
    has_accepted = len(accepted_fields_log) > 0
    canonical_resume.metadata["ai_used"] = has_accepted
    canonical_resume.metadata["ai_called_for_projects_or_experience"] = True

    return canonical_resume
