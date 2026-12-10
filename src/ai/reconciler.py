"""
src/ai/reconciler.py
Compares deterministic parser output against independent OpenAI extraction
using the original document text as the source of truth, and performs
evidence-based reconciliation while preserving the exact ResumeJSONSchema.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field

from src.ai.openai_extractor import (
    IndependentExtractionPayload,
    independent_payload_to_target_json,
)
from src.schemas import (
    AchievementDetail,
    CertificationTargetItem,
    ContactDetailsSchema,
    DegreeSchema,
    EducationEntrySchema,
    EducationTargetSchema,
    ExperienceTargetItem,
    LinksSchema,
    ProfileTargetSchema,
    ProjectTargetItem,
    ResumeJSONSchema,
    SchoolingSchema,
    TechnicalSkillsTargetSchema,
)

_WS_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")


def _norm_text(text: Optional[str]) -> str:
    if not text:
        return ""
    return _WS_RE.sub(" ", str(text)).strip().lower()


def _token_set(text: Optional[str]) -> set[str]:
    cleaned = _NON_ALNUM_RE.sub(" ", _norm_text(text))
    return {t for t in cleaned.split() if len(t) > 1}


def verify_text_support(
    candidate_value: Optional[str],
    original_text: str,
    page_texts: Optional[List[str]] = None,
) -> Tuple[bool, Optional[int], Optional[str], float]:
    """
    Verify whether `candidate_value` is supported by `original_text`.
    Returns: (is_supported, page_number_1based, matched_snippet, support_score)
    """
    if not candidate_value or not str(candidate_value).strip():
        return False, None, None, 0.0

    val_str = str(candidate_value).strip()
    norm_val = _norm_text(val_str)
    norm_orig = _norm_text(original_text)
    if not norm_orig:
        return False, None, None, 0.0

    # Find matching page
    matched_page: Optional[int] = None
    if page_texts:
        for idx, pt in enumerate(page_texts):
            if norm_val in _norm_text(pt):
                matched_page = idx + 1
                break

    # 1. Exact normalized substring match
    if norm_val in norm_orig:
        return True, matched_page or (1 if page_texts else None), val_str, 1.0

    # 2. Token overlap check for multi-word phrases / bullets / summaries
    val_tokens = _token_set(val_str)
    if not val_tokens:
        return False, None, None, 0.0

    orig_tokens = _token_set(original_text)
    overlap = len(val_tokens & orig_tokens) / len(val_tokens)
    if page_texts and matched_page is None:
        best_p_overlap = 0.0
        for idx, pt in enumerate(page_texts):
            pt_tokens = _token_set(pt)
            if pt_tokens:
                p_ov = len(val_tokens & pt_tokens) / len(val_tokens)
                if p_ov > best_p_overlap:
                    best_p_overlap = p_ov
                    matched_page = idx + 1

    if overlap >= 0.75:
        return True, matched_page, val_str, round(overlap, 3)

    return False, matched_page, None, round(overlap, 3)


# =========================================================================
# Internal Evidence & Comparison Models (never exported in ResumeJSONSchema)
# =========================================================================
class FieldEvidenceRecord(BaseModel):
    field_path: str
    value: Any = None
    source_text: Optional[str] = None
    page_number: Optional[int] = None
    extraction_method: Literal[
        "deterministic", "openai_independent", "reconciled", "ocr", "vision"
    ] = "reconciled"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    is_explicit: bool = True


class DiscrepancyItem(BaseModel):
    category: Literal[
        "missing_fields",
        "incorrect_field_values",
        "merged_projects",
        "merged_experiences",
        "missing_achievements",
        "incorrect_section_assignments",
        "incorrect_dates",
        "truncated_organization_names",
        "missing_technologies",
        "unsupported_skills",
        "duplicate_records",
        "incorrect_certification_grouping",
    ]
    section: str
    field_path: str
    deterministic_value: Any = None
    openai_value: Any = None
    resolution: str = ""
    human_verification_required: bool = False


class ReconciliationReport(BaseModel):
    discrepancies: List[DiscrepancyItem] = Field(default_factory=list)
    evidence_records: List[FieldEvidenceRecord] = Field(default_factory=list)
    human_verification_required: List[Dict[str, Any]] = Field(default_factory=list)
    summary_counts: Dict[str, int] = Field(default_factory=dict)


class ReconciliationResult(BaseModel):
    reconciled_json: ResumeJSONSchema
    report: ReconciliationReport


class ResumeReconciler:
    """
    Compares deterministic ResumeJSONSchema vs OpenAI IndependentExtractionPayload
    against the original resume text and produces an evidence-backed reconciled
    ResumeJSONSchema + internal audit report.
    """

    @staticmethod
    def _dedupe_list_ci(items: List[str]) -> List[str]:
        seen = set()
        out: List[str] = []
        for it in items:
            s = str(it).strip()
            if s and s.lower() not in seen:
                seen.add(s.lower())
                out.append(s)
        return out

    @staticmethod
    def _is_summary_like_achievement(
        ach_title: str, ach_desc: Optional[str], summary: Optional[str]
    ) -> bool:
        if not summary:
            return False
        s_norm = _norm_text(summary)
        t_norm = _norm_text(ach_title)
        d_norm = _norm_text(ach_desc)
        if t_norm and len(t_norm) > 25 and (t_norm in s_norm or s_norm in t_norm):
            return True
        if d_norm and len(d_norm) > 25 and (d_norm in s_norm or s_norm in d_norm):
            return True
        s_tokens = _token_set(summary)
        a_tokens = _token_set(f"{ach_title} {ach_desc or ''}")
        if len(a_tokens) >= 6 and s_tokens:
            overlap = len(a_tokens & s_tokens) / len(a_tokens)
            if overlap >= 0.75:
                return True
        return False

    def reconcile(
        self,
        deterministic: ResumeJSONSchema,
        openai_payload: IndependentExtractionPayload,
        original_text: str,
        page_texts: Optional[List[str]] = None,
        is_ocr: bool = False,
    ) -> ReconciliationResult:
        openai_json = independent_payload_to_target_json(openai_payload)
        discrepancies: List[DiscrepancyItem] = []
        evidence: List[FieldEvidenceRecord] = []
        human_review: List[Dict[str, Any]] = []

        def add_evidence(
            path: str,
            val: Any,
            method: Literal[
                "deterministic", "openai_independent", "reconciled", "ocr", "vision"
            ],
            src_hint: Optional[str] = None,
            page_hint: Optional[int] = None,
            conf: float = 0.9,
            explicit: bool = True,
        ) -> None:
            if val is None or val == "" or val == []:
                return
            check_str = src_hint or (val if isinstance(val, str) else None)
            supported, pg, snip, score = (
                verify_text_support(check_str, original_text, page_texts)
                if check_str
                else (True, page_hint, None, conf)
            )
            evidence.append(
                FieldEvidenceRecord(
                    field_path=path,
                    value=val,
                    source_text=snip or src_hint,
                    page_number=page_hint or pg,
                    extraction_method="ocr" if is_ocr and method == "deterministic" else method,
                    confidence=round(min(1.0, max(conf, score)), 3) if supported else 0.3,
                    is_explicit=explicit and supported,
                )
            )

        def pick_scalar(
            path: str,
            section: str,
            det_val: Optional[str],
            ai_val: Optional[str],
            ai_ev_text: Optional[str] = None,
            ai_page: Optional[int] = None,
            prefer_longer_verified: bool = False,
        ) -> Optional[str]:
            det_ok, det_pg, _, det_score = verify_text_support(det_val, original_text, page_texts)
            ai_ok, ai_pg, _, ai_score = verify_text_support(ai_val, original_text, page_texts)

            if det_val and not ai_val:
                if det_ok:
                    add_evidence(path, det_val, "deterministic", det_val, det_pg, det_score)
                    return det_val
                human_review.append({"field_path": path, "reason": "unverified_deterministic_value", "value": det_val})
                return None

            if ai_val and not det_val:
                if ai_ok:
                    discrepancies.append(
                        DiscrepancyItem(
                            category="missing_fields",
                            section=section,
                            field_path=path,
                            deterministic_value=None,
                            openai_value=ai_val,
                            resolution="adopted_openai_verified",
                        )
                    )
                    add_evidence(path, ai_val, "openai_independent", ai_ev_text or ai_val, ai_page or ai_pg, ai_score)
                    return ai_val
                human_review.append({"field_path": path, "reason": "unverified_openai_value", "value": ai_val})
                return None

            if not det_val and not ai_val:
                return None

            if _norm_text(det_val) == _norm_text(ai_val):
                chosen = ai_val if len(str(ai_val)) >= len(str(det_val)) else det_val
                add_evidence(path, chosen, "reconciled", chosen, ai_page or det_pg or ai_pg, 1.0)
                return chosen

            # Both present but differ
            if prefer_longer_verified and det_ok and ai_ok:
                if _norm_text(det_val) in _norm_text(ai_val) and len(str(ai_val)) > len(str(det_val)):
                    discrepancies.append(
                        DiscrepancyItem(
                            category="truncated_organization_names",
                            section=section,
                            field_path=path,
                            deterministic_value=det_val,
                            openai_value=ai_val,
                            resolution="adopted_full_name_from_openai",
                        )
                    )
                    add_evidence(path, ai_val, "reconciled", ai_ev_text or ai_val, ai_page or ai_pg, ai_score)
                    return ai_val

            if ai_ok and not det_ok:
                discrepancies.append(
                    DiscrepancyItem(
                        category="incorrect_field_values",
                        section=section,
                        field_path=path,
                        deterministic_value=det_val,
                        openai_value=ai_val,
                        resolution="adopted_openai_verified",
                    )
                )
                add_evidence(path, ai_val, "openai_independent", ai_ev_text or ai_val, ai_page or ai_pg, ai_score)
                return ai_val

            if det_ok and not ai_ok:
                discrepancies.append(
                    DiscrepancyItem(
                        category="incorrect_field_values",
                        section=section,
                        field_path=path,
                        deterministic_value=det_val,
                        openai_value=ai_val,
                        resolution="kept_deterministic_verified",
                    )
                )
                add_evidence(path, det_val, "deterministic", det_val, det_pg, det_score)
                return det_val

            # Both verified in text but differ -> prefer OpenAI if more complete, else flag review
            discrepancies.append(
                DiscrepancyItem(
                    category="incorrect_field_values",
                    section=section,
                    field_path=path,
                    deterministic_value=det_val,
                    openai_value=ai_val,
                    resolution="adopted_openai_complete" if len(str(ai_val)) > len(str(det_val)) else "kept_deterministic",
                    human_verification_required=True,
                )
            )
            human_review.append({
                "field_path": path,
                "reason": "conflicting_verified_values",
                "deterministic": det_val,
                "openai": ai_val,
            })
            chosen = ai_val if len(str(ai_val)) > len(str(det_val)) else det_val
            add_evidence(path, chosen, "reconciled", chosen, ai_page or ai_pg or det_pg, 0.8)
            return chosen

        # -----------------------------------------------------------------
        # 1. Profile Reconciliation
        # -----------------------------------------------------------------
        p_ev = openai_payload.profile.evidence
        rec_profile = ProfileTargetSchema(
            full_name=pick_scalar(
                "profile.full_name", "profile",
                deterministic.profile.full_name, openai_json.profile.full_name,
                p_ev.source_text, p_ev.page_number,
            ),
            summary=pick_scalar(
                "profile.summary", "profile",
                deterministic.profile.summary, openai_json.profile.summary,
                p_ev.source_text, p_ev.page_number, prefer_longer_verified=True,
            ),
            contact=ContactDetailsSchema(
                email=pick_scalar(
                    "profile.contact.email", "profile",
                    deterministic.profile.contact.email, openai_json.profile.contact.email,
                    p_ev.source_text, p_ev.page_number,
                ),
                phone=pick_scalar(
                    "profile.contact.phone", "profile",
                    deterministic.profile.contact.phone, openai_json.profile.contact.phone,
                    p_ev.source_text, p_ev.page_number,
                ),
                location=pick_scalar(
                    "profile.contact.location", "profile",
                    deterministic.profile.contact.location, openai_json.profile.contact.location,
                    p_ev.source_text, p_ev.page_number,
                ),
            ),
            links=LinksSchema(
                github=pick_scalar(
                    "profile.links.github", "profile",
                    deterministic.profile.links.github, openai_json.profile.links.github,
                    p_ev.source_text, p_ev.page_number,
                ),
                linkedin=pick_scalar(
                    "profile.links.linkedin", "profile",
                    deterministic.profile.links.linkedin, openai_json.profile.links.linkedin,
                    p_ev.source_text, p_ev.page_number,
                ),
                portfolio=pick_scalar(
                    "profile.links.portfolio", "profile",
                    deterministic.profile.links.portfolio, openai_json.profile.links.portfolio,
                    p_ev.source_text, p_ev.page_number,
                ),
            ),
        )

        # -----------------------------------------------------------------
        # 2. Education Reconciliation
        # -----------------------------------------------------------------
        det_entries = deterministic.education.entries
        ai_entries = openai_json.education.entries
        rec_edu_entries: List[EducationEntrySchema] = []
        max_edu = max(len(det_entries), len(ai_entries))
        for i in range(max_edu):
            d_e = det_entries[i] if i < len(det_entries) else None
            a_e = ai_entries[i] if i < len(ai_entries) else None
            a_ev = openai_payload.education[i].evidence if i < len(openai_payload.education) else None
            if d_e and a_e:
                inst = pick_scalar(
                    f"education.entries[{i}].institution", "education",
                    d_e.institution, a_e.institution,
                    a_ev.source_text if a_ev else None, a_ev.page_number if a_ev else None,
                    prefer_longer_verified=True,
                )
                deg = pick_scalar(
                    f"education.entries[{i}].degree", "education",
                    d_e.degree, a_e.degree,
                    a_ev.source_text if a_ev else None, a_ev.page_number if a_ev else None,
                )
                course = pick_scalar(
                    f"education.entries[{i}].course", "education",
                    d_e.course, a_e.course,
                    a_ev.source_text if a_ev else None, a_ev.page_number if a_ev else None,
                )
                spec = pick_scalar(
                    f"education.entries[{i}].specialization", "education",
                    d_e.specialization, a_e.specialization,
                    a_ev.source_text if a_ev else None, a_ev.page_number if a_ev else None,
                )
                if d_e.start_year != a_e.start_year or d_e.end_year != a_e.end_year:
                    discrepancies.append(
                        DiscrepancyItem(
                            category="incorrect_dates",
                            section="education",
                            field_path=f"education.entries[{i}].years",
                            deterministic_value=f"{d_e.start_year}-{d_e.end_year}",
                            openai_value=f"{a_e.start_year}-{a_e.end_year}",
                            resolution="reconciled_years",
                        )
                    )
                rec_edu_entries.append(
                    EducationEntrySchema(
                        institution=inst,
                        degree=deg,
                        course=course,
                        specialization=spec,
                        start_year=a_e.start_year if a_e.start_year is not None else d_e.start_year,
                        end_year=a_e.end_year if a_e.end_year is not None else d_e.end_year,
                        graduation_year=a_e.graduation_year or a_e.end_year or d_e.graduation_year,
                        cgpa=a_e.cgpa if a_e.cgpa is not None else d_e.cgpa,
                        percentage=a_e.percentage if a_e.percentage is not None else d_e.percentage,
                        backlogs=a_e.backlogs if a_e.backlogs is not None else d_e.backlogs,
                    )
                )
            elif a_e:
                rec_edu_entries.append(a_e)
                add_evidence(
                    f"education.entries[{i}]", a_e.institution, "openai_independent",
                    a_ev.source_text if a_ev else a_e.institution, a_ev.page_number if a_ev else None,
                )
            elif d_e:
                rec_edu_entries.append(d_e)
                add_evidence(f"education.entries[{i}]", d_e.institution, "deterministic", d_e.institution)

        rec_degree = DegreeSchema(
            institution=pick_scalar(
                "education.degree.institution", "education",
                deterministic.education.degree.institution, openai_json.education.degree.institution,
                prefer_longer_verified=True,
            ),
            Course=pick_scalar(
                "education.degree.Course", "education",
                deterministic.education.degree.Course, openai_json.education.degree.Course,
            ),
            specialization=pick_scalar(
                "education.degree.specialization", "education",
                deterministic.education.degree.specialization, openai_json.education.degree.specialization,
            ),
            start_year=openai_json.education.degree.start_year if openai_json.education.degree.start_year is not None else deterministic.education.degree.start_year,
            end_year=openai_json.education.degree.end_year if openai_json.education.degree.end_year is not None else deterministic.education.degree.end_year,
            cgpa=openai_json.education.degree.cgpa if openai_json.education.degree.cgpa is not None else deterministic.education.degree.cgpa,
            backlogs=openai_json.education.degree.backlogs if openai_json.education.degree.backlogs is not None else deterministic.education.degree.backlogs,
        )
        rec_schooling = SchoolingSchema(
            class_10_percentage=openai_json.education.schooling.class_10_percentage if openai_json.education.schooling.class_10_percentage is not None else deterministic.education.schooling.class_10_percentage,
            class_12_percentage=openai_json.education.schooling.class_12_percentage if openai_json.education.schooling.class_12_percentage is not None else deterministic.education.schooling.class_12_percentage,
            class_10_school=openai_json.education.schooling.class_10_school or deterministic.education.schooling.class_10_school,
            class_12_school=openai_json.education.schooling.class_12_school or deterministic.education.schooling.class_12_school,
            class_10_year=openai_json.education.schooling.class_10_year or deterministic.education.schooling.class_10_year,
            class_12_year=openai_json.education.schooling.class_12_year or deterministic.education.schooling.class_12_year,
        )
        rec_education = EducationTargetSchema(
            degree=rec_degree, schooling=rec_schooling, entries=rec_edu_entries
        )

        # -----------------------------------------------------------------
        # 3. Technical Skills Reconciliation (filter unsupported skills)
        # -----------------------------------------------------------------
        verified_skills: List[str] = []
        seen_sk = set()
        for sk in list(deterministic.technical_skills.skills) + list(openai_json.technical_skills.skills):
            sk_clean = str(sk).strip()
            if not sk_clean or sk_clean.lower() in seen_sk:
                continue
            supported, pg, _, sc = verify_text_support(sk_clean, original_text, page_texts)
            if supported:
                seen_sk.add(sk_clean.lower())
                verified_skills.append(sk_clean)
                add_evidence(f"technical_skills.skills[{sk_clean}]", sk_clean, "reconciled", sk_clean, pg, sc)
            else:
                discrepancies.append(
                    DiscrepancyItem(
                        category="unsupported_skills",
                        section="technical_skills",
                        field_path=f"technical_skills.skills[{sk_clean}]",
                        deterministic_value=sk_clean if sk_clean in deterministic.technical_skills.skills else None,
                        openai_value=sk_clean if sk_clean in openai_json.technical_skills.skills else None,
                        resolution="removed_unsupported_skill",
                    )
                )

        # Preserve existing categories structure (deterministic + OpenAI verified)
        merged_cats: Dict[str, List[str]] = {}
        verified_lower = {s.lower() for s in verified_skills}
        for src_cats in (deterministic.technical_skills.categories, openai_json.technical_skills.categories):
            for cat_name, cat_skills in src_cats.items():
                bucket = merged_cats.setdefault(cat_name, [])
                bucket_lower = {b.lower() for b in bucket}
                for cs in cat_skills:
                    if cs.lower() in verified_lower and cs.lower() not in bucket_lower:
                        bucket.append(cs)
                        bucket_lower.add(cs.lower())
        merged_cats = {k: v for k, v in merged_cats.items() if v}

        rec_skills = TechnicalSkillsTargetSchema(
            skills=verified_skills,
            categories=merged_cats,
        )

        # -----------------------------------------------------------------
        # 4. Projects Reconciliation (detect merged projects, missing tech/URLs)
        # -----------------------------------------------------------------
        if len(deterministic.projects) < len(openai_json.projects):
            discrepancies.append(
                DiscrepancyItem(
                    category="merged_projects",
                    section="projects",
                    field_path="projects",
                    deterministic_value=len(deterministic.projects),
                    openai_value=len(openai_json.projects),
                    resolution="adopted_openai_split_projects",
                )
            )

        rec_projects: List[ProjectTargetItem] = []
        seen_proj_names = set()
        source_projects = openai_json.projects if len(openai_json.projects) >= len(deterministic.projects) else deterministic.projects
        for idx, pr in enumerate(source_projects):
            p_name = (pr.name or "").strip()
            if p_name and p_name.lower() in seen_proj_names:
                discrepancies.append(
                    DiscrepancyItem(
                        category="duplicate_records",
                        section="projects",
                        field_path=f"projects[{idx}]",
                        deterministic_value=p_name,
                        openai_value=p_name,
                        resolution="removed_duplicate_project",
                    )
                )
                continue
            if p_name:
                seen_proj_names.add(p_name.lower())

            # Enrich from deterministic if matching project exists
            det_match = next(
                (d for d in deterministic.projects if d.name and p_name and _norm_text(d.name) == _norm_text(p_name)),
                None,
            )
            ai_match = next(
                (a for a in openai_json.projects if a.name and p_name and _norm_text(a.name) == _norm_text(p_name)),
                None,
            )
            techs = self._dedupe_list_ci(
                (ai_match.technologies if ai_match else pr.technologies)
                + (det_match.technologies if det_match else [])
            )
            # Filter technologies to those supported in text
            verified_techs = [
                t for t in techs if verify_text_support(t, original_text, page_texts)[0]
            ]
            if det_match and len(verified_techs) > len(det_match.technologies):
                discrepancies.append(
                    DiscrepancyItem(
                        category="missing_technologies",
                        section="projects",
                        field_path=f"projects[{idx}].technologies",
                        deterministic_value=det_match.technologies,
                        openai_value=verified_techs,
                        resolution="enriched_verified_technologies",
                    )
                )

            url_val = (ai_match.url if ai_match else None) or (det_match.url if det_match else None) or pr.url
            if url_val and not verify_text_support(url_val, original_text, page_texts)[0]:
                url_val = None

            proj_item = ProjectTargetItem(
                name=pr.name,
                subtitle=pr.subtitle or (det_match.subtitle if det_match else None),
                role=pr.role or (det_match.role if det_match else None),
                description=pr.description or (det_match.description if det_match else None),
                problem_statement=pr.problem_statement or (det_match.problem_statement if det_match else None),
                technologies=verified_techs,
                features=pr.features or (det_match.features if det_match else []),
                implementation_details=pr.implementation_details or (det_match.implementation_details if det_match else []),
                contributions=pr.contributions or (det_match.contributions if det_match else []),
                achievements=pr.achievements or (det_match.achievements if det_match else []),
                url=url_val,
            )
            rec_projects.append(proj_item)
            ev_obj = openai_payload.projects[idx].evidence if idx < len(openai_payload.projects) else None
            add_evidence(
                f"projects[{idx}]", proj_item.name, "reconciled",
                ev_obj.source_text if ev_obj else proj_item.name,
                ev_obj.page_number if ev_obj else None,
            )

        # -----------------------------------------------------------------
        # 5. Experience Reconciliation (detect merged, missing resp, absorbed ach)
        # -----------------------------------------------------------------
        if len(deterministic.experience) < len(openai_json.experience):
            discrepancies.append(
                DiscrepancyItem(
                    category="merged_experiences",
                    section="experience",
                    field_path="experience",
                    deterministic_value=len(deterministic.experience),
                    openai_value=len(openai_json.experience),
                    resolution="adopted_openai_split_experiences",
                )
            )

        rec_experience: List[ExperienceTargetItem] = []
        seen_exp_keys = set()
        source_exp = openai_json.experience if len(openai_json.experience) >= len(deterministic.experience) else deterministic.experience
        for idx, ex in enumerate(source_exp):
            exp_key = (_norm_text(ex.company or ex.organization), _norm_text(ex.role))
            if exp_key != ("", "") and exp_key in seen_exp_keys:
                discrepancies.append(
                    DiscrepancyItem(
                        category="duplicate_records",
                        section="experience",
                        field_path=f"experience[{idx}]",
                        deterministic_value=ex.company,
                        openai_value=ex.company,
                        resolution="removed_duplicate_experience",
                    )
                )
                continue
            seen_exp_keys.add(exp_key)

            det_match = next(
                (
                    d for d in deterministic.experience
                    if _norm_text(d.company or d.organization) == _norm_text(ex.company or ex.organization)
                ),
                None,
            )
            if det_match and not det_match.responsibilities and ex.responsibilities:
                discrepancies.append(
                    DiscrepancyItem(
                        category="missing_fields",
                        section="experience",
                        field_path=f"experience[{idx}].responsibilities",
                        deterministic_value=[],
                        openai_value=ex.responsibilities,
                        resolution="restored_missing_responsibilities",
                    )
                )

            techs = self._dedupe_list_ci(
                list(ex.technologies) + (list(det_match.technologies) if det_match else [])
            )
            verified_techs = [
                t for t in techs if verify_text_support(t, original_text, page_texts)[0]
            ]

            exp_item = ExperienceTargetItem(
                company=ex.company or (det_match.company if det_match else None),
                organization=ex.organization or ex.company or (det_match.organization if det_match else None),
                role=ex.role or (det_match.role if det_match else None),
                employment_type=ex.employment_type or (det_match.employment_type if det_match else None),
                start_date=ex.start_date or (det_match.start_date if det_match else None),
                end_date=ex.end_date or (det_match.end_date if det_match else None),
                description=ex.description or (det_match.description if det_match else None),
                responsibilities=ex.responsibilities or (det_match.responsibilities if det_match else []),
                technologies=verified_techs,
                achievements=ex.achievements or (det_match.achievements if det_match else []),
            )
            rec_experience.append(exp_item)
            ev_obj = openai_payload.experience[idx].evidence if idx < len(openai_payload.experience) else None
            add_evidence(
                f"experience[{idx}]", exp_item.company, "reconciled",
                ev_obj.source_text if ev_obj else exp_item.company,
                ev_obj.page_number if ev_obj else None,
            )

        # -----------------------------------------------------------------
        # 6. Achievements Reconciliation (filter summary-in-achievements, dedupe)
        # -----------------------------------------------------------------
        rec_achievements: List[AchievementDetail] = []
        seen_ach = set()
        for ach in list(openai_json.achievements) + list(deterministic.achievements):
            if self._is_summary_like_achievement(ach.title, ach.description, rec_profile.summary):
                discrepancies.append(
                    DiscrepancyItem(
                        category="incorrect_section_assignments",
                        section="achievements",
                        field_path="achievements",
                        deterministic_value=ach.title,
                        openai_value=None,
                        resolution="removed_summary_from_achievements",
                    )
                )
                continue
            key = _norm_text(ach.title)
            if not key or key in seen_ach:
                continue
            if verify_text_support(ach.title, original_text, page_texts)[0]:
                seen_ach.add(key)
                rec_achievements.append(ach)
                add_evidence(f"achievements[{len(rec_achievements) - 1}]", ach.title, "reconciled", ach.title)

        if len(deterministic.achievements) < len(rec_achievements):
            discrepancies.append(
                DiscrepancyItem(
                    category="missing_achievements",
                    section="achievements",
                    field_path="achievements",
                    deterministic_value=len(deterministic.achievements),
                    openai_value=len(rec_achievements),
                    resolution="restored_verified_achievements",
                )
            )

        # -----------------------------------------------------------------
        # 7. Certifications Reconciliation
        # -----------------------------------------------------------------
        if len(deterministic.certifications) != len(openai_json.certifications):
            discrepancies.append(
                DiscrepancyItem(
                    category="incorrect_certification_grouping",
                    section="certifications",
                    field_path="certifications",
                    deterministic_value=len(deterministic.certifications),
                    openai_value=len(openai_json.certifications),
                    resolution="adopted_openai_verified_certifications",
                )
            )

        rec_certs: List[CertificationTargetItem] = []
        seen_certs = set()
        source_certs = openai_json.certifications if openai_json.certifications else deterministic.certifications
        for idx, ce in enumerate(source_certs):
            ck = _norm_text(ce.name)
            if not ck or ck in seen_certs:
                continue
            if verify_text_support(ce.name, original_text, page_texts)[0]:
                seen_certs.add(ck)
                rec_certs.append(ce)
                ev_obj = openai_payload.certifications[idx].evidence if idx < len(openai_payload.certifications) else None
                add_evidence(
                    f"certifications[{len(rec_certs) - 1}]", ce.name, "reconciled",
                    ev_obj.source_text if ev_obj else ce.name,
                    ev_obj.page_number if ev_obj else None,
                )

        # Add any ambiguous fields flagged by OpenAI
        for amb in openai_payload.ambiguous_fields:
            human_review.append({
                "field_path": amb.field_path,
                "reason": amb.reason,
                "source_snippet": amb.source_snippet,
                "page_number": amb.page_number,
            })

        summary_counts: Dict[str, int] = {}
        for d in discrepancies:
            summary_counts[d.category] = summary_counts.get(d.category, 0) + 1

        reconciled_json = ResumeJSONSchema(
            profile=rec_profile,
            education=rec_education,
            technical_skills=rec_skills,
            projects=rec_projects,
            experience=rec_experience,
            achievements=rec_achievements,
            certifications=rec_certs,
        )

        return ReconciliationResult(
            reconciled_json=reconciled_json,
            report=ReconciliationReport(
                discrepancies=discrepancies,
                evidence_records=evidence,
                human_verification_required=human_review,
                summary_counts=summary_counts,
            ),
        )
