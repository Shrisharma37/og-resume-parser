"""
src/evaluation/accuracy_evaluator.py
Evaluates parsed ResumeJSONSchema outputs against a manually verified
ground-truth ResumeJSONSchema dataset and original source text.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple
from pydantic import BaseModel, Field

from src.ai.reconciler import verify_text_support
from src.schemas import ResumeJSONSchema

_WS_RE = re.compile(r"\s+")

EXPECTED_TOP_LEVEL_KEYS = {
    "profile",
    "education",
    "technical_skills",
    "projects",
    "experience",
    "achievements",
    "certifications",
}


def _norm(val: Any) -> str:
    if val is None:
        return ""
    return _WS_RE.sub(" ", str(val)).strip().lower()


def _token_similarity(a: Any, b: Any) -> float:
    na, nb = _norm(a), _norm(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ta = set(re.findall(r"[a-z0-9]+", na))
    tb = set(re.findall(r"[a-z0-9]+", nb))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


class SectionAccuracy(BaseModel):
    section: str
    field_accuracy: float = 0.0
    matched_fields: int = 0
    total_fields: int = 0
    record_precision: Optional[float] = None
    record_recall: Optional[float] = None
    record_f1: Optional[float] = None


class EvaluationMetrics(BaseModel):
    field_level_accuracy: float = 0.0
    record_level_precision: float = 0.0
    record_level_recall: float = 0.0
    f1_score: float = 0.0
    section_level_accuracy: Dict[str, SectionAccuracy] = Field(default_factory=dict)
    unsupported_extraction_rate: float = 0.0
    schema_compliance: bool = False
    schema_errors: List[str] = Field(default_factory=list)
    mismatches: List[Dict[str, Any]] = Field(default_factory=list)


def check_schema_compliance(candidate: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate strict adherence to ResumeJSONSchema."""
    errors: List[str] = []
    if not isinstance(candidate, dict):
        return False, ["Top-level payload is not a JSON object."]

    keys = set(candidate.keys())
    if keys != EXPECTED_TOP_LEVEL_KEYS:
        missing = sorted(EXPECTED_TOP_LEVEL_KEYS - keys)
        extra = sorted(keys - EXPECTED_TOP_LEVEL_KEYS)
        if missing:
            errors.append(f"Missing top-level keys: {missing}")
        if extra:
            errors.append(f"Unexpected top-level keys: {extra}")

    try:
        ResumeJSONSchema.model_validate(candidate)
    except Exception as exc:
        errors.append(f"Pydantic schema validation failed: {exc}")

    return len(errors) == 0, errors


def _compare_scalar_fields(
    section: str,
    prefix: str,
    pred: Dict[str, Any],
    gt: Dict[str, Any],
    fields: List[str],
    mismatches: List[Dict[str, Any]],
) -> Tuple[int, int]:
    matched = 0
    total = 0
    for f in fields:
        gt_val = gt.get(f)
        pred_val = pred.get(f)
        if gt_val is None and pred_val is None:
            continue
        total += 1
        if isinstance(gt_val, (int, float)) and isinstance(pred_val, (int, float)):
            ok = abs(float(gt_val) - float(pred_val)) < 1e-4
        else:
            ok = _norm(gt_val) == _norm(pred_val)
        if ok:
            matched += 1
        else:
            mismatches.append({
                "section": section,
                "field": f"{prefix}.{f}",
                "expected": gt_val,
                "actual": pred_val,
            })
    return matched, total


def _match_records(
    pred_items: List[Dict[str, Any]],
    gt_items: List[Dict[str, Any]],
    key_fn,
) -> Tuple[List[Tuple[int, int]], Set[int], Set[int]]:
    """Greedy best-match pairing between predicted and ground-truth records."""
    pairs: List[Tuple[int, int]] = []
    used_pred: Set[int] = set()
    used_gt: Set[int] = set()

    scored: List[Tuple[float, int, int]] = []
    for pi, p in enumerate(pred_items):
        pk = key_fn(p)
        for gi, g in enumerate(gt_items):
            gk = key_fn(g)
            sim = _token_similarity(pk, gk)
            if sim >= 0.45:
                scored.append((sim, pi, gi))

    scored.sort(reverse=True, key=lambda x: x[0])
    for _, pi, gi in scored:
        if pi not in used_pred and gi not in used_gt:
            pairs.append((pi, gi))
            used_pred.add(pi)
            used_gt.add(gi)

    return pairs, used_pred, used_gt


def evaluate_against_ground_truth(
    predicted: Dict[str, Any],
    ground_truth: Dict[str, Any],
    original_text: Optional[str] = None,
) -> EvaluationMetrics:
    """
    Compare `predicted` (ResumeJSONSchema dict) against manually verified `ground_truth`.
    """
    schema_ok, schema_errs = check_schema_compliance(predicted)
    mismatches: List[Dict[str, Any]] = []
    section_stats: Dict[str, SectionAccuracy] = {}

    total_fields = 0
    matched_fields = 0
    total_tp = 0
    total_pred_records = 0
    total_gt_records = 0

    # 1. Profile
    p_pred = predicted.get("profile", {}) or {}
    p_gt = ground_truth.get("profile", {}) or {}
    pm, pt = _compare_scalar_fields("profile", "profile", p_pred, p_gt, ["full_name", "summary"], mismatches)
    cm, ct = _compare_scalar_fields(
        "profile", "profile.contact", p_pred.get("contact", {}) or {}, p_gt.get("contact", {}) or {},
        ["email", "phone", "location"], mismatches,
    )
    lm, lt = _compare_scalar_fields(
        "profile", "profile.links", p_pred.get("links", {}) or {}, p_gt.get("links", {}) or {},
        ["github", "linkedin", "portfolio"], mismatches,
    )
    prof_m, prof_t = pm + cm + lm, pt + ct + lt
    section_stats["profile"] = SectionAccuracy(
        section="profile",
        field_accuracy=round(prof_m / prof_t, 4) if prof_t else 1.0,
        matched_fields=prof_m,
        total_fields=prof_t,
    )
    matched_fields += prof_m
    total_fields += prof_t

    # 2. Education
    e_pred = (predicted.get("education", {}) or {}).get("entries", []) or []
    e_gt = (ground_truth.get("education", {}) or {}).get("entries", []) or []
    e_pairs, _, _ = _match_records(e_pred, e_gt, lambda x: f"{x.get('institution','')} {x.get('degree','')}")
    em, et = 0, 0
    for pi, gi in e_pairs:
        m, t = _compare_scalar_fields(
            "education", f"education.entries[{gi}]", e_pred[pi], e_gt[gi],
            ["institution", "degree", "course", "specialization", "start_year", "end_year", "cgpa", "percentage"],
            mismatches,
        )
        em += m
        et += t
    # Penalize missed or extra education entries
    for gi, g in enumerate(e_gt):
        if all(pair[1] != gi for pair in e_pairs):
            et += 4
            mismatches.append({"section": "education", "field": f"education.entries[{gi}]", "expected": g.get("institution"), "actual": None})
    ep = len(e_pairs) / len(e_pred) if e_pred else (1.0 if not e_gt else 0.0)
    er = len(e_pairs) / len(e_gt) if e_gt else (1.0 if not e_pred else 0.0)
    ef1 = (2 * ep * er / (ep + er)) if (ep + er) > 0 else 0.0
    section_stats["education"] = SectionAccuracy(
        section="education",
        field_accuracy=round(em / et, 4) if et else 1.0,
        matched_fields=em,
        total_fields=et,
        record_precision=round(ep, 4),
        record_recall=round(er, 4),
        record_f1=round(ef1, 4),
    )
    matched_fields += em
    total_fields += et
    total_tp += len(e_pairs)
    total_pred_records += len(e_pred)
    total_gt_records += len(e_gt)

    # 3. Technical Skills
    ts_pred = {_norm(s) for s in ((predicted.get("technical_skills", {}) or {}).get("skills", []) or []) if _norm(s)}
    ts_gt = {_norm(s) for s in ((ground_truth.get("technical_skills", {}) or {}).get("skills", []) or []) if _norm(s)}
    ts_tp = len(ts_pred & ts_gt)
    ts_p = ts_tp / len(ts_pred) if ts_pred else (1.0 if not ts_gt else 0.0)
    ts_r = ts_tp / len(ts_gt) if ts_gt else (1.0 if not ts_pred else 0.0)
    ts_f1 = (2 * ts_p * ts_r / (ts_p + ts_r)) if (ts_p + ts_r) > 0 else 0.0
    section_stats["technical_skills"] = SectionAccuracy(
        section="technical_skills",
        field_accuracy=round(ts_r, 4),
        matched_fields=ts_tp,
        total_fields=len(ts_gt),
        record_precision=round(ts_p, 4),
        record_recall=round(ts_r, 4),
        record_f1=round(ts_f1, 4),
    )
    matched_fields += ts_tp
    total_fields += len(ts_gt)

    # 4. Projects
    pr_pred = predicted.get("projects", []) or []
    pr_gt = ground_truth.get("projects", []) or []
    pr_pairs, _, _ = _match_records(pr_pred, pr_gt, lambda x: x.get("name") or "")
    prm, prt = 0, 0
    for pi, gi in pr_pairs:
        m, t = _compare_scalar_fields(
            "projects", f"projects[{gi}]", pr_pred[pi], pr_gt[gi],
            ["name", "subtitle", "role", "url"], mismatches,
        )
        prm += m
        prt += t
        gt_techs = {_norm(x) for x in (pr_gt[gi].get("technologies") or []) if _norm(x)}
        pd_techs = {_norm(x) for x in (pr_pred[pi].get("technologies") or []) if _norm(x)}
        if gt_techs:
            prt += len(gt_techs)
            prm += len(gt_techs & pd_techs)
    for gi, g in enumerate(pr_gt):
        if all(pair[1] != gi for pair in pr_pairs):
            prt += 2
            mismatches.append({"section": "projects", "field": f"projects[{gi}]", "expected": g.get("name"), "actual": None})
    pr_p = len(pr_pairs) / len(pr_pred) if pr_pred else (1.0 if not pr_gt else 0.0)
    pr_r = len(pr_pairs) / len(pr_gt) if pr_gt else (1.0 if not pr_pred else 0.0)
    pr_f1 = (2 * pr_p * pr_r / (pr_p + pr_r)) if (pr_p + pr_r) > 0 else 0.0
    section_stats["projects"] = SectionAccuracy(
        section="projects",
        field_accuracy=round(prm / prt, 4) if prt else 1.0,
        matched_fields=prm,
        total_fields=prt,
        record_precision=round(pr_p, 4),
        record_recall=round(pr_r, 4),
        record_f1=round(pr_f1, 4),
    )
    matched_fields += prm
    total_fields += prt
    total_tp += len(pr_pairs)
    total_pred_records += len(pr_pred)
    total_gt_records += len(pr_gt)

    # 5. Experience
    ex_pred = predicted.get("experience", []) or []
    ex_gt = ground_truth.get("experience", []) or []
    ex_pairs, _, _ = _match_records(ex_pred, ex_gt, lambda x: f"{x.get('company') or x.get('organization') or ''} {x.get('role') or ''}")
    exm, ext = 0, 0
    for pi, gi in ex_pairs:
        m, t = _compare_scalar_fields(
            "experience", f"experience[{gi}]", ex_pred[pi], ex_gt[gi],
            ["company", "organization", "role", "start_date", "end_date"], mismatches,
        )
        exm += m
        ext += t
    for gi, g in enumerate(ex_gt):
        if all(pair[1] != gi for pair in ex_pairs):
            ext += 3
            mismatches.append({"section": "experience", "field": f"experience[{gi}]", "expected": g.get("company"), "actual": None})
    ex_p = len(ex_pairs) / len(ex_pred) if ex_pred else (1.0 if not ex_gt else 0.0)
    ex_r = len(ex_pairs) / len(ex_gt) if ex_gt else (1.0 if not ex_pred else 0.0)
    ex_f1 = (2 * ex_p * ex_r / (ex_p + ex_r)) if (ex_p + ex_r) > 0 else 0.0
    section_stats["experience"] = SectionAccuracy(
        section="experience",
        field_accuracy=round(exm / ext, 4) if ext else 1.0,
        matched_fields=exm,
        total_fields=ext,
        record_precision=round(ex_p, 4),
        record_recall=round(ex_r, 4),
        record_f1=round(ex_f1, 4),
    )
    matched_fields += exm
    total_fields += ext
    total_tp += len(ex_pairs)
    total_pred_records += len(ex_pred)
    total_gt_records += len(ex_gt)

    # 6. Achievements
    ac_pred = predicted.get("achievements", []) or []
    ac_gt = ground_truth.get("achievements", []) or []
    ac_pairs, _, _ = _match_records(ac_pred, ac_gt, lambda x: x.get("title") or "")
    ac_p = len(ac_pairs) / len(ac_pred) if ac_pred else (1.0 if not ac_gt else 0.0)
    ac_r = len(ac_pairs) / len(ac_gt) if ac_gt else (1.0 if not ac_pred else 0.0)
    ac_f1 = (2 * ac_p * ac_r / (ac_p + ac_r)) if (ac_p + ac_r) > 0 else 0.0
    section_stats["achievements"] = SectionAccuracy(
        section="achievements",
        field_accuracy=round(ac_r, 4),
        matched_fields=len(ac_pairs),
        total_fields=len(ac_gt),
        record_precision=round(ac_p, 4),
        record_recall=round(ac_r, 4),
        record_f1=round(ac_f1, 4),
    )
    matched_fields += len(ac_pairs)
    total_fields += len(ac_gt)
    total_tp += len(ac_pairs)
    total_pred_records += len(ac_pred)
    total_gt_records += len(ac_gt)

    # 7. Certifications
    ce_pred = predicted.get("certifications", []) or []
    ce_gt = ground_truth.get("certifications", []) or []
    ce_pairs, _, _ = _match_records(ce_pred, ce_gt, lambda x: x.get("name") or "")
    ce_p = len(ce_pairs) / len(ce_pred) if ce_pred else (1.0 if not ce_gt else 0.0)
    ce_r = len(ce_pairs) / len(ce_gt) if ce_gt else (1.0 if not ce_pred else 0.0)
    ce_f1 = (2 * ce_p * ce_r / (ce_p + ce_r)) if (ce_p + ce_r) > 0 else 0.0
    section_stats["certifications"] = SectionAccuracy(
        section="certifications",
        field_accuracy=round(ce_r, 4),
        matched_fields=len(ce_pairs),
        total_fields=len(ce_gt),
        record_precision=round(ce_p, 4),
        record_recall=round(ce_r, 4),
        record_f1=round(ce_f1, 4),
    )
    matched_fields += len(ce_pairs)
    total_fields += len(ce_gt)
    total_tp += len(ce_pairs)
    total_pred_records += len(ce_pred)
    total_gt_records += len(ce_gt)

    # Unsupported extraction rate
    unsupported_count = 0
    checked_count = 0
    if original_text:
        for sk in ((predicted.get("technical_skills", {}) or {}).get("skills", []) or []):
            checked_count += 1
            if not verify_text_support(sk, original_text)[0]:
                unsupported_count += 1
        for pr in pr_pred:
            if pr.get("name"):
                checked_count += 1
                if not verify_text_support(pr["name"], original_text)[0]:
                    unsupported_count += 1
        for ex in ex_pred:
            comp = ex.get("company") or ex.get("organization")
            if comp:
                checked_count += 1
                if not verify_text_support(comp, original_text)[0]:
                    unsupported_count += 1
        for ac in ac_pred:
            if ac.get("title"):
                checked_count += 1
                if not verify_text_support(ac["title"], original_text)[0]:
                    unsupported_count += 1
        for ce in ce_pred:
            if ce.get("name"):
                checked_count += 1
                if not verify_text_support(ce["name"], original_text)[0]:
                    unsupported_count += 1

    rec_p = total_tp / total_pred_records if total_pred_records else (1.0 if not total_gt_records else 0.0)
    rec_r = total_tp / total_gt_records if total_gt_records else (1.0 if not total_pred_records else 0.0)
    rec_f1 = (2 * rec_p * rec_r / (rec_p + rec_r)) if (rec_p + rec_r) > 0 else 0.0

    return EvaluationMetrics(
        field_level_accuracy=round(matched_fields / total_fields, 4) if total_fields else 1.0,
        record_level_precision=round(rec_p, 4),
        record_level_recall=round(rec_r, 4),
        f1_score=round(rec_f1, 4),
        section_level_accuracy=section_stats,
        unsupported_extraction_rate=round(unsupported_count / checked_count, 4) if checked_count else 0.0,
        schema_compliance=schema_ok,
        schema_errors=schema_errs,
        mismatches=mismatches,
    )
