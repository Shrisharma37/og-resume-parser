"""
scripts/run_real_world_eval.py
Phase 1 Real-World Resume Parser Evaluation Runner.

Evaluates ResumeParserOrchestrator independently in LOCAL_FAST and HYBRID_ACCURATE
modes across digital PDFs, DOCX files, and scanned PDFs without modifying production
parser logic, schemas, MongoDB models, or existing scripts/evaluate_accuracy.py.

IMPORTANT:
- Synthetic benchmark scores validate the evaluation framework and parser mechanics ONLY.
  Do not report synthetic scores as real-world accuracy.
- Scanned PDFs are NEVER skipped when Tesseract OCR is unavailable; OCR-unavailable
  outcomes are reported in their own bucket separate from OCR successes and genuine parse failures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters.legacy_resume_adapter import LegacyResumeAdapter
from src.ai.repair_planner import RepairPlanner
from src.extractors.image_extractor import find_tesseract_binary
from src.orchestrator import ProcessingMode, ResumeParserOrchestrator
from src.parsers.skills_constants import CANONICAL_SKILL_MAP

SCHEMA_PATH = REPO_ROOT / "benchmark" / "ground_truth.schema.json"

_NEGATION_RE = re.compile(
    r"\b(?:without\s+using|never\s+used|did\s+not\s+use|didn't\s+use|not\s+used?|no\s+experience\s+(?:with|in)|excluding)\b",
    re.IGNORECASE,
)
_ASPIRATIONAL_RE = re.compile(
    r"\b(?:planning\s+to\s+learn|eager\s+to\s+learn|interested\s+in\s+learning|currently\s+learning|want\s+to\s+learn|hope\s+to\s+learn|learning\s+basics)\b",
    re.IGNORECASE,
)
_HEDGE_RE = re.compile(r"\b[a-z0-9.+#/-]+-related\b|\bfamiliar\s+with\b", re.IGNORECASE)
_LABEL_C_RE = re.compile(r"\b(?:project|section|grade|part|track|tier|option)\s+c\b", re.IGNORECASE)

# Contextual activity evidence patterns matching Niyukti's semantic skill inference scope
_API_DEV_SEMANTIC_RE = re.compile(
    r"\b(?:backed\s+by|powered\s+by|served\s+(?:by|via)|built|created|developed|implemented|designed|exposed|architected)\b"
    r"[^.;\n]{0,40}\b(?:(?:rest(?:ful)?|http|web|backend)\s+|[a-z0-9.+#-]+\s+)?apis?\b",
    re.IGNORECASE,
)
_CONTEXTUAL_SUPPORT_CUES: Dict[str, Tuple[str, ...]] = {
    "api development": ("endpoint", "rest api", "restful", "api service", "api gateway", "graphql api", "webhook"),
    "authentication": ("authentication", "login", "signup", "sign-up", "role-based access", "rbac", "oauth", "jwt", "session auth"),
    "unit testing": ("unit test", "unit testing", "pytest", "jest", "unittest", "test suite", "integration test"),
    "database management": ("postgresql", "mysql", "mongodb", "sqlite", "schema migration", "database migration", "sql query"),
}

_DEGREE_SYNONYMS: Dict[str, Set[str]] = {
    "btech": {"btech", "b.tech", "bachelor of technology", "be", "b.e", "bachelor of engineering"},
    "bs": {"bs", "b.s", "bsc", "b.sc", "bachelor of science", "bachelor of technology", "btech"},
    "be": {"be", "b.e", "bachelor of engineering", "btech", "b.tech"},
    "mtech": {"mtech", "m.tech", "master of technology", "me", "m.e"},
    "ms": {"ms", "m.s", "msc", "m.sc", "master of science"},
    "class_12": {"class xii", "class 12", "xii", "higher secondary", "higher secondary class xii", "high school diploma"},
    "class_10": {"class x", "class 10", "x", "secondary", "secondary school class x"},
}


def _norm_ws(text: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _norm_lower(text: Optional[str]) -> str:
    return _norm_ws(text).lower()


def _norm_alpha(text: Optional[str]) -> str:
    return re.sub(r"[^\w\s]", " ", _norm_lower(text)).strip()


def _digits_only(text: Optional[str]) -> str:
    return re.sub(r"\D", "", text or "")


def _canonical_skill_key(name: str) -> str:
    low = _norm_lower(name)
    if not low:
        return ""
    return CANONICAL_SKILL_MAP.get(low, name.strip()).lower()


def _canonical_skill_display(name: str) -> str:
    low = _norm_lower(name)
    return CANONICAL_SKILL_MAP.get(low, name.strip())


def _redact_email(email: Optional[str]) -> Optional[str]:
    if not email or "@" not in email:
        return email
    local, domain = email.split("@", 1)
    prefix = local[:1] if local else "*"
    return f"{prefix}***@{domain}"


def _redact_phone(phone: Optional[str]) -> Optional[str]:
    if not phone:
        return phone
    digits = _digits_only(phone)
    if len(digits) < 4:
        return "***"
    return f"***{digits[-4:]}"


def _format_report_value(field_name: str, value: Any, redact_pii: bool) -> Any:
    if not redact_pii or value is None:
        return value
    if "email" in field_name and isinstance(value, str):
        return _redact_email(value)
    if "phone" in field_name and isinstance(value, str):
        return _redact_phone(value)
    if "full_name" in field_name and isinstance(value, str):
        parts = value.split()
        return " ".join(f"{p[0]}***" for p in parts if p)
    return _scrub_contact_in_text(str(value)) if isinstance(value, str) else value


def _scrub_contact_in_text(text: str) -> str:
    cleaned = re.sub(
        r"\b([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b",
        r"\1***@\2",
        text,
    )
    cleaned = re.sub(
        r"(?<!\w)(?:\+?\d{1,3}[-.\s]?)?\(?\d{3,5}\)?[-.\s]?\d{3,5}[-.\s]?(\d{4})(?!\w)",
        r"***\1",
        cleaned,
    )
    return cleaned


def validate_ground_truth_record(gt: Dict[str, Any], path: Path) -> List[str]:
    """Validates basic structural compliance against ground_truth.schema.json requirements."""
    errors: List[str] = []
    required_top = [
        "sample_id", "resume_path", "file_type", "layout_type",
        "is_synthetic", "verified_by", "verified_at",
        "profile", "education", "experience", "projects", "skills",
    ]
    for key in required_top:
        if key not in gt:
            errors.append(f"{path.name}: missing required key '{key}'")

    if gt.get("file_type") not in {"pdf", "docx", "scanned_pdf"}:
        errors.append(f"{path.name}: invalid file_type '{gt.get('file_type')}'")

    prof = gt.get("profile")
    if isinstance(prof, dict):
        for pf in ("full_name", "email", "phone"):
            if pf not in prof:
                errors.append(f"{path.name}: profile missing required key '{pf}'")
    else:
        errors.append(f"{path.name}: profile must be an object")

    skills = gt.get("skills")
    if isinstance(skills, dict):
        for sk in ("technical_skills", "non_technical_skills", "forbidden_skills"):
            if sk not in skills or not isinstance(skills.get(sk), list):
                errors.append(f"{path.name}: skills.{sk} must be a list")
    else:
        errors.append(f"{path.name}: skills must be an object")

    resume_rel = gt.get("resume_path")
    if resume_rel and not (REPO_ROOT / resume_rel).exists():
        errors.append(f"{path.name}: resume_path does not exist: {resume_rel}")

    return errors


def load_ground_truth_split(split: str, gt_dir: Optional[Path] = None) -> Tuple[List[Dict[str, Any]], List[str]]:
    base = gt_dir or (REPO_ROOT / "benchmark" / "ground_truth" / split)
    if not base.exists():
        return [], [f"Ground-truth directory does not exist: {base}"]

    records: List[Dict[str, Any]] = []
    schema_errors: List[str] = []
    for json_path in sorted(base.glob("*.json")):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            schema_errors.append(f"{json_path.name}: invalid JSON ({exc})")
            continue
        errs = validate_ground_truth_record(data, json_path)
        schema_errors.extend(errs)
        records.append(data)
    return records, schema_errors


def _phone_matches(ext_phone: Optional[str], gt_phone: str) -> bool:
    ext_d = _digits_only(ext_phone)
    gt_d = _digits_only(gt_phone)
    if not ext_d or not gt_d:
        return False
    if ext_d == gt_d:
        return True
    # Allow matching last 10 digits when both share national number and differ only by formatting/leading +1/+91
    if len(ext_d) >= 10 and len(gt_d) >= 10 and ext_d[-10:] == gt_d[-10:]:
        # Check country prefix compatibility if both have >10 digits
        if len(ext_d) > 10 and len(gt_d) > 10:
            return ext_d[:-10] == gt_d[:-10]
        return True
    return False


def _degree_matches(ext_deg: Optional[str], ext_spec: Optional[str], gt_deg: Optional[str], gt_spec: Optional[str]) -> bool:
    if not gt_deg:
        return True
    e_combined = _norm_lower(f"{ext_deg or ''} {ext_spec or ''}")
    g_deg_norm = _norm_lower(gt_deg)
    g_clean = re.sub(r"[^\w\s]", "", g_deg_norm).replace(" ", "")

    if g_deg_norm in e_combined or e_combined in g_deg_norm:
        return True

    for group in _DEGREE_SYNONYMS.values():
        norm_group = {re.sub(r"[^\w\s]", "", item).replace(" ", "") for item in group}
        if g_clean in norm_group:
            ext_deg_clean = re.sub(r"[^\w\s]", "", _norm_lower(ext_deg)).replace(" ", "")
            ext_comb_clean = re.sub(r"[^\w\s]", "", e_combined).replace(" ", "")
            if any(tok in ext_deg_clean or tok in ext_comb_clean for tok in norm_group):
                return True
    return False


def _match_education(
    ext_items: List[Dict[str, Any]], gt_items: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """1-to-1 greedy bipartite matching; empty vs empty is NEVER counted as a match."""
    matched_gt: Set[int] = set()
    matched_ext: Set[int] = set()
    matches: List[Tuple[int, int]] = []

    for ei, ext in enumerate(ext_items):
        e_inst_tokens = set(_norm_alpha(ext.get("institution")).split())
        e_deg = ext.get("degree") or ext.get("original_degree")
        e_spec = ext.get("field_of_study") or ext.get("specialization")
        for gi, gt in enumerate(gt_items):
            if gi in matched_gt:
                continue
            g_inst_tokens = set(_norm_alpha(gt.get("institution")).split())
            inst_ok = False
            if e_inst_tokens and g_inst_tokens:
                overlap = len(e_inst_tokens & g_inst_tokens)
                inst_ok = overlap >= min(len(e_inst_tokens), len(g_inst_tokens)) or overlap >= 2
                # Acronym check (e.g., VTU vs Visvesvaraya Technological University)
                if not inst_ok:
                    e_acro = "".join(w[0] for w in _norm_alpha(ext.get("institution")).split() if w not in {"of", "and", "the", "for"})
                    g_acro = "".join(w[0] for w in _norm_alpha(gt.get("institution")).split() if w not in {"of", "and", "the", "for"})
                    if e_acro and g_acro and (e_acro in g_inst_tokens or g_acro in e_inst_tokens):
                        inst_ok = True
            deg_ok = _degree_matches(e_deg, e_spec, gt.get("degree"), gt.get("field_of_study"))
            if inst_ok and deg_ok:
                matched_gt.add(gi)
                matched_ext.add(ei)
                matches.append((ei, gi))
                break

    tp = len(matches)
    fp = len(ext_items) - tp
    fn = len(gt_items) - tp
    return {"tp": tp, "fp": fp, "fn": fn, "matches": matches, "matched_ext": matched_ext, "matched_gt": matched_gt}


def _match_experience(
    ext_items: List[Dict[str, Any]], gt_items: List[Dict[str, Any]]
) -> Dict[str, Any]:
    matched_gt: Set[int] = set()
    matched_ext: Set[int] = set()
    matches: List[Tuple[int, int]] = []

    for ei, ext in enumerate(ext_items):
        e_comp = _norm_alpha(ext.get("company"))
        e_role = _norm_alpha(ext.get("role"))
        for gi, gt in enumerate(gt_items):
            if gi in matched_gt:
                continue
            g_comp = _norm_alpha(gt.get("company"))
            g_role = _norm_alpha(gt.get("role"))

            comp_ok = (
                (not g_comp and not e_comp)
                or (bool(e_comp and g_comp) and (e_comp in g_comp or g_comp in e_comp))
            )
            role_tokens_e = set(e_role.split())
            role_tokens_g = set(g_role.split())
            role_ok = bool(role_tokens_e and role_tokens_g) and (
                e_role == g_role
                or e_role in g_role
                or g_role in e_role
                or len(role_tokens_e & role_tokens_g) >= max(1, min(len(role_tokens_e), len(role_tokens_g)))
            )

            if comp_ok and role_ok:
                matched_gt.add(gi)
                matched_ext.add(ei)
                matches.append((ei, gi))
                break

    tp = len(matches)
    return {
        "tp": tp,
        "fp": len(ext_items) - tp,
        "fn": len(gt_items) - tp,
        "matches": matches,
        "matched_ext": matched_ext,
        "matched_gt": matched_gt,
    }


def _match_projects(
    ext_items: List[Dict[str, Any]], gt_items: List[Dict[str, Any]]
) -> Dict[str, Any]:
    matched_gt: Set[int] = set()
    matched_ext: Set[int] = set()
    matches: List[Tuple[int, int]] = []

    def _title_base(t: Optional[str]) -> str:
        raw = re.split(r"\s*[—|–-]\s*", t or "", maxsplit=1)[0]
        return _norm_alpha(raw)

    for ei, ext in enumerate(ext_items):
        e_title = _norm_alpha(ext.get("title") or ext.get("name"))
        e_base = _title_base(ext.get("title") or ext.get("name"))
        for gi, gt in enumerate(gt_items):
            if gi in matched_gt:
                continue
            g_title = _norm_alpha(gt.get("title"))
            g_base = _title_base(gt.get("title"))

            title_ok = False
            if e_title and g_title:
                if e_title == g_title or e_title in g_title or g_title in e_title:
                    title_ok = True
                elif e_base and g_base and (e_base == g_base or e_base in g_base or g_base in e_base):
                    title_ok = True
            if title_ok:
                matched_gt.add(gi)
                matched_ext.add(ei)
                matches.append((ei, gi))
                break

    tp = len(matches)
    return {
        "tp": tp,
        "fp": len(ext_items) - tp,
        "fn": len(gt_items) - tp,
        "matches": matches,
        "matched_ext": matched_ext,
        "matched_gt": matched_gt,
    }


def _collect_skill_aliases(canonical_skill: str) -> Set[str]:
    target_key = _canonical_skill_key(canonical_skill)
    aliases = {target_key, _norm_lower(canonical_skill)}
    for alias, mapped in CANONICAL_SKILL_MAP.items():
        if _norm_lower(mapped) == target_key:
            aliases.add(_norm_lower(alias))
    return {a for a in aliases if a}


def _snippet_supports_skill(
    skill_name: str,
    snippet: str,
    match_type: str = "explicit",
    entity_title: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Distinguishes traceability from actual semantic support.
    Returns (is_semantically_supported, reason).
    """
    if not snippet or not snippet.strip():
        return False, "empty_evidence_snippet"

    low_snip = _norm_lower(snippet)
    canon_key = _canonical_skill_key(skill_name)
    aliases = _collect_skill_aliases(skill_name)

    def _alias_spans(target_text: str) -> List[Tuple[int, int]]:
        spans: List[Tuple[int, int]] = []
        for a in aliases:
            pat = rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])" if len(a) <= 2 else re.escape(a)
            for m in re.finditer(pat, target_text):
                spans.append((m.start(), m.end()))
        return spans

    # Check negation scoped strictly around the target skill/alias or contextual cue
    neg_matches = list(_NEGATION_RE.finditer(low_snip))
    if neg_matches:
        target_spans = _alias_spans(low_snip)
        if not target_spans and canon_key in _CONTEXTUAL_SUPPORT_CUES:
            for cue in _CONTEXTUAL_SUPPORT_CUES[canon_key]:
                for m in re.finditer(re.escape(cue), low_snip):
                    target_spans.append((m.start(), m.end()))
        for nm in neg_matches:
            # Clause bounded by punctuation/conjunction after negation
            tail = low_snip[nm.end():]
            clause_end = len(low_snip)
            delim = re.search(r"[.;,\n]|\band\b|\bwhile\b|\bbut\b", tail)
            if delim:
                clause_end = nm.end() + delim.start()
            for s_pos, e_pos in target_spans:
                if nm.end() <= s_pos < clause_end:
                    return False, "negated_context_in_evidence"

    # Check aspirational phrasing scoped strictly after the aspirational verb phrase
    asp_matches = list(_ASPIRATIONAL_RE.finditer(low_snip))
    if asp_matches:
        target_spans = _alias_spans(low_snip)
        for am in asp_matches:
            tail = low_snip[am.end():]
            clause_end = len(low_snip)
            delim = re.search(r"[.;\n]", tail)
            if delim:
                clause_end = am.end() + delim.start()
            for s_pos, _ in target_spans:
                if am.end() <= s_pos < clause_end:
                    return False, "aspirational_context_in_evidence"

    if _HEDGE_RE.search(snippet):
        # Reject hedged mention like "Docker-related workflows" or "familiar with X"
        for hm in _HEDGE_RE.finditer(low_snip):
            tail = low_snip[hm.start():]
            clause_end = hm.start() + (re.search(r"[.;\n]", tail).start() if re.search(r"[.;\n]", tail) else len(tail))
            for s_pos, e_pos in _alias_spans(low_snip):
                if hm.start() <= s_pos < clause_end:
                    return False, "ambiguous_hedged_evidence"
            # Check contextual "-related" prefix match directly
            if any(a in hm.group(0) for a in aliases):
                return False, "ambiguous_hedged_evidence"

    if entity_title and low_snip == _norm_lower(entity_title):
        return False, "title_only_without_body_evidence"

    if canon_key == "c" and _LABEL_C_RE.search(snippet):
        # Reject Project C / Section C unless standalone C programming token appears outside label
        cleaned = _LABEL_C_RE.sub(" ", snippet)
        if not re.search(r"\bC\b", cleaned):
            return False, "label_token_false_positive"

    for alias in aliases:
        if len(alias) <= 2:
            if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", low_snip):
                return True, "explicit_or_alias_match"
        else:
            if alias in low_snip:
                return True, "explicit_or_alias_match"

    # Contextual/semantic activity check
    if match_type in ("semantic", "contextual") or canon_key in _CONTEXTUAL_SUPPORT_CUES:
        cues = _CONTEXTUAL_SUPPORT_CUES.get(canon_key, ())
        if any(cue in low_snip for cue in cues):
            return True, "semantic_activity_support"
        if canon_key == "api development" and _API_DEV_SEMANTIC_RE.search(snippet):
            return True, "semantic_activity_support"

    return False, "snippet_does_not_support_skill"


def _snippet_supports_scalar_value(field_path: str, extracted_value: Any, snippet: str) -> Tuple[bool, str]:
    """Checks whether the attached provenance snippet actually contains/supports the claimed scalar value."""
    if not snippet or not snippet.strip():
        return False, "empty_evidence_snippet"
    if extracted_value is None:
        return True, "absent"

    if "phone" in field_path:
        ext_d = _digits_only(str(extracted_value))
        snip_d = _digits_only(snippet)
        if ext_d and ext_d in snip_d or (len(ext_d) >= 10 and ext_d[-10:] in snip_d):
            return True, "phone_supported"
        return False, "phone_not_in_evidence"

    # URL scheme/www normalization equivalence (preserving domain + path requirement)
    if field_path.endswith("_url") or re.match(r"^https?://", str(extracted_value).strip(), re.IGNORECASE):
        raw_val_url = str(extracted_value).strip().lower().rstrip("/")
        bare_val_url = re.sub(r"^https?://(?:www\.)?", "", raw_val_url)
        raw_snip_norm = _norm_lower(snippet)
        if raw_val_url and (raw_val_url in raw_snip_norm or (bare_val_url and bare_val_url in raw_snip_norm)):
            return True, "url_in_evidence"
        return False, "url_not_supported_by_evidence"

    norm_val = _norm_alpha(str(extracted_value))
    norm_snip = _norm_alpha(snippet)
    if not norm_val:
        return True, "empty"
    if norm_val in norm_snip:
        return True, "value_in_evidence"

    val_tokens = [t for t in norm_val.split() if len(t) >= 2]
    if val_tokens and all(t in norm_snip for t in val_tokens):
        return True, "tokens_in_evidence"
    return False, "value_not_supported_by_evidence"


def evaluate_evidence_grounding(
    parsed_dict: Dict[str, Any],
    source_text: str,
) -> Dict[str, Any]:
    """
    Evaluates every evidence claim produced by the parser on two independent axes:
      1. Traceability: snippet is present and traces back to source text (and owning entity).
      2. Semantic Support: that specific snippet non-negatedly, non-aspirationally supports the extracted claim.
    """
    norm_source = _norm_lower(source_text)
    checks: List[Dict[str, Any]] = []

    # A. Provenance entries (profile, education, experience, projects)
    provenance = parsed_dict.get("metadata", {}).get("provenance") or []
    for item in provenance:
        fp = item.get("field_path", "")
        val = item.get("value")
        snippet = item.get("evidence_snippet") or ""
        if val is None or val == "" or not (
            fp.startswith("profile.")
            or fp.endswith(".institution")
            or fp.endswith(".company")
            or fp.endswith(".role")
            or fp.endswith(".title")
        ):
            continue

        traceable = bool(snippet.strip()) and (_norm_lower(snippet) in norm_source)
        sem_ok, sem_reason = _snippet_supports_scalar_value(fp, val, snippet)
        checks.append({
            "target": fp,
            "value": str(val),
            "snippet": snippet[:160],
            "traceable": traceable,
            "semantically_supports": sem_ok,
            "grounded": traceable and sem_ok,
            "reason": sem_reason if not (traceable and sem_ok) else "grounded",
        })

    # B. Skills section evidence
    tech_skills = parsed_dict.get("technical_skills", {})
    skill_details = tech_skills.get("skill_details") or []
    skill_ev_map = tech_skills.get("skill_evidence") or {}
    if skill_details:
        for sd in skill_details:
            cname = sd.get("canonical_name", "")
            ev_list = sd.get("evidence") or []
            snippet = ev_list[0].get("text", "") if ev_list else skill_ev_map.get(cname, "")
            mtype = ev_list[0].get("match_type", sd.get("match_type", "explicit")) if ev_list else sd.get("match_type", "explicit")
            traceable = bool(snippet.strip()) and (_norm_lower(snippet) in norm_source)
            sem_ok, sem_reason = _snippet_supports_skill(cname, snippet, match_type=mtype)
            checks.append({
                "target": f"skills.{cname}",
                "value": cname,
                "snippet": snippet[:160],
                "traceable": traceable,
                "semantically_supports": sem_ok,
                "grounded": traceable and sem_ok,
                "reason": sem_reason if not (traceable and sem_ok) else "grounded",
            })
    else:
        for cname in tech_skills.get("technologies") or []:
            snippet = skill_ev_map.get(cname, "")
            traceable = bool(snippet.strip()) and (_norm_lower(snippet) in norm_source)
            sem_ok, sem_reason = _snippet_supports_skill(cname, snippet)
            checks.append({
                "target": f"skills.{cname}",
                "value": cname,
                "snippet": snippet[:160],
                "traceable": traceable,
                "semantically_supports": sem_ok,
                "grounded": traceable and sem_ok,
                "reason": sem_reason if not (traceable and sem_ok) else "grounded",
            })

    # C. Per-project & per-experience technology evidence (entity-scoped)
    for section_key in ("projects", "experience"):
        for idx, entity in enumerate(parsed_dict.get(section_key) or []):
            entity_title = entity.get("title") or entity.get("name") or entity.get("role") or ""
            entity_corpus = _norm_lower(
                "\n".join(filter(None, [entity.get("source_evidence"), entity.get("description")]))
            )
            ev_map = entity.get("technology_evidence") or {}
            for tech in entity.get("technologies") or []:
                ev_entries = ev_map.get(tech) or []
                if ev_entries:
                    snippet = ev_entries[0].get("text", "")
                    mtype = ev_entries[0].get("match_type", "explicit")
                else:
                    snippet = ""
                    mtype = "explicit"
                traceable = bool(snippet.strip()) and bool(entity_corpus) and (_norm_lower(snippet) in norm_source) and (_norm_lower(snippet) in entity_corpus)
                sem_ok, sem_reason = _snippet_supports_skill(
                    tech,
                    snippet,
                    match_type=mtype,
                    entity_title=entity_title if section_key == "projects" else None,
                )
                checks.append({
                    "target": f"{section_key}[{idx}].{tech}",
                    "value": tech,
                    "snippet": snippet[:160],
                    "traceable": traceable,
                    "semantically_supports": sem_ok,
                    "grounded": traceable and sem_ok,
                    "reason": sem_reason if not (traceable and sem_ok) else "grounded",
                })

    total = len(checks)
    traceable_count = sum(1 for c in checks if c["traceable"])
    semantic_count = sum(1 for c in checks if c["semantically_supports"])
    grounded_count = sum(1 for c in checks if c["grounded"])

    return {
        "total_checks": total,
        "traceable_count": traceable_count,
        "semantic_support_count": semantic_count,
        "grounded_count": grounded_count,
        "traceability_accuracy": round(traceable_count / total, 4) if total else None,
        "semantic_support_accuracy": round(semantic_count / total, 4) if total else None,
        "grounding_accuracy": round(grounded_count / total, 4) if total else None,
        "checks": checks,
    }


def _collect_all_extracted_technical_skills(parsed_dict: Dict[str, Any]) -> Dict[str, str]:
    """Returns canonical_key -> display_name across Skills, Projects, and Experience."""
    found: Dict[str, str] = {}
    for sk in parsed_dict.get("technical_skills", {}).get("technologies") or []:
        ck = _canonical_skill_key(sk)
        if ck:
            found.setdefault(ck, _canonical_skill_display(sk))
    for p in parsed_dict.get("projects") or []:
        for sk in p.get("technologies") or []:
            ck = _canonical_skill_key(sk)
            if ck:
                found.setdefault(ck, _canonical_skill_display(sk))
    for e in parsed_dict.get("experience") or []:
        for sk in e.get("technologies") or []:
            ck = _canonical_skill_key(sk)
            if ck:
                found.setdefault(ck, _canonical_skill_display(sk))
    return found


def evaluate_single_resume(
    gt: Dict[str, Any],
    mode: ProcessingMode,
    redact_pii: bool = False,
    orchestrator: Optional[ResumeParserOrchestrator] = None,
) -> Dict[str, Any]:
    sample_id = gt["sample_id"]
    resume_path = REPO_ROOT / gt["resume_path"]
    file_type = gt["file_type"]
    requires_ocr = bool(gt.get("expected_ocr", {}).get("requires_ocr", file_type == "scanned_pdf"))

    orchestrator = orchestrator or ResumeParserOrchestrator(default_mode=mode)
    ai_client_available = (
        bool(orchestrator.repair_client and orchestrator.repair_client.is_available())
        if mode == ProcessingMode.HYBRID_ACCURATE
        else False
    )
    tesseract_path = find_tesseract_binary()

    row: Dict[str, Any] = {
        "sample_id": sample_id,
        "file_type": file_type,
        "layout_type": gt.get("layout_type"),
        "is_synthetic": gt.get("is_synthetic", True),
        "requires_ocr": requires_ocr,
        "tesseract_available": tesseract_path is not None,
        "parse_outcome": None,
        "ocr_status": "not_required" if not requires_ocr else "pending",
        "error_message": None,
        "latency_ms": 0.0,
        "ai_telemetry": {
            "ai_client_available": ai_client_available,
            "planned_repair_targets": 0,
            "ai_invoked": False,
            "ai_used": False,
            "ai_repairs_accepted": 0,
            "ai_repairs_rejected": 0,
            "ai_error": None,
            "ai_status": "not_applicable_local_fast" if mode == ProcessingMode.LOCAL_FAST else "pending",
        },
        "field_comparisons": [],
        "entity_metrics": {},
        "skill_metrics": {},
        "unsupported_skill_extraction": {"unsupported_skills": [], "count": 0, "extracted_count": 0, "rate": None},
        "forbidden_skill_leakage": {"leaked": [], "leaked_count": 0, "total_traps": len(gt.get("skills", {}).get("forbidden_skills") or []), "rate": None},
        "evidence_grounding": {},
        "missing_abstention": {"correctly_abstained": 0, "false_fabrications": []},
    }

    t0 = time.perf_counter()
    try:
        file_bytes = resume_path.read_bytes()
        extracted_raw = orchestrator.extract_document_data(file_bytes, resume_path.name)
        parsed_out, metrics = orchestrator.parse(file_bytes, resume_path.name, mode=mode)
        row["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    except Exception as exc:
        row["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        err_str = str(exc)
        is_ocr_gap = requires_ocr and (
            tesseract_path is None
            or "no readable text" in err_str.lower()
            or "tesseract" in err_str.lower()
        )
        if is_ocr_gap:
            row["parse_outcome"] = "ocr_unavailable"
            row["ocr_status"] = "ocr_unavailable"
            row["error_message"] = err_str
            if mode == ProcessingMode.HYBRID_ACCURATE:
                row["ai_telemetry"]["ai_status"] = "skipped_ocr_unavailable"
            # Add field comparison rows documenting OCR unavailability accurately
            for fld in ("full_name", "email", "phone"):
                exp_v = gt["profile"].get(fld)
                if exp_v is not None:
                    row["field_comparisons"].append({
                        "sample_id": sample_id,
                        "field": f"profile.{fld}",
                        "expected": _format_report_value(fld, exp_v, redact_pii),
                        "extracted": None,
                        "status": "incorrect",
                        "error_category": "ocr_unavailable",
                        "evidence": "Scanned PDF has no text layer and Tesseract OCR is unavailable.",
                    })
            return row

        row["parse_outcome"] = "genuine_parsing_failure"
        if requires_ocr:
            row["ocr_status"] = "ocr_failed"
        if mode == ProcessingMode.HYBRID_ACCURATE:
            row["ai_telemetry"]["ai_status"] = "skipped_parse_failure"
        row["error_message"] = err_str
        for fld in ("full_name", "email", "phone"):
            exp_v = gt["profile"].get(fld)
            if exp_v is not None:
                row["field_comparisons"].append({
                    "sample_id": sample_id,
                    "field": f"profile.{fld}",
                    "expected": _format_report_value(fld, exp_v, redact_pii),
                    "extracted": None,
                    "status": "incorrect",
                    "error_category": "fatal_parse_error",
                    "evidence": err_str[:160],
                })
        return row

    row["parse_outcome"] = "success"
    if requires_ocr:
        row["ocr_status"] = "ocr_succeeded" if parsed_out.metadata.ocr_applied else "ocr_not_applied"

    parsed_dict = parsed_out.model_dump()
    source_text = extracted_raw.get("text", "") or ""
    audit_trail = parsed_out.metadata.ai_audit_trail or []

    planned_targets_count = 0
    if mode == ProcessingMode.HYBRID_ACCURATE:
        canon_snapshot = LegacyResumeAdapter.to_canonical(parsed_out)
        plan_req = RepairPlanner.plan_repairs(
            canon_snapshot,
            source_text,
            parsed_out.metadata.unresolved_blocks,
        )
        remaining_targets = len(plan_req.targets) if plan_req and plan_req.targets else 0
        planned_targets_count = max(remaining_targets, len(audit_trail))

    if mode == ProcessingMode.LOCAL_FAST:
        ai_status = "not_applicable_local_fast"
    elif metrics.get("ai_error"):
        ai_status = "ai_invocation_failed"
    elif metrics.get("ai_invoked"):
        ai_status = "ai_invoked"
    elif not ai_client_available:
        ai_status = "ai_client_unavailable"
    elif planned_targets_count == 0:
        ai_status = "ai_no_targets_needed"
    else:
        ai_status = "ai_not_invoked"

    row["ai_telemetry"] = {
        "ai_client_available": ai_client_available,
        "planned_repair_targets": planned_targets_count,
        "ai_invoked": bool(metrics.get("ai_invoked")),
        "ai_used": bool(parsed_out.metadata.ai_used),
        "ai_repairs_accepted": sum(1 for a in audit_trail if a.get("status") == "accepted"),
        "ai_repairs_rejected": sum(1 for a in audit_trail if a.get("status") == "rejected"),
        "ai_error": metrics.get("ai_error"),
        "ai_status": ai_status,
    }
    provenance_map = {
        p.get("field_path"): p
        for p in (parsed_dict.get("metadata", {}).get("provenance") or [])
    }

    # 1. Profile Fields (Name, Email, Phone) - Missing fields NEVER counted as extraction successes
    ext_prof = parsed_dict.get("profile", {})
    gt_prof = gt.get("profile", {})

    for fld in ("full_name", "email", "phone"):
        exp_val = gt_prof.get(fld)
        ext_val = ext_prof.get(fld)
        prov = provenance_map.get(f"profile.{fld}", {})
        ev_snip = (prov.get("evidence_snippet") or "")[:140]

        if exp_val is None:
            if ext_val is None:
                row["missing_abstention"]["correctly_abstained"] += 1
                row["field_comparisons"].append({
                    "sample_id": sample_id,
                    "field": f"profile.{fld}",
                    "expected": None,
                    "extracted": None,
                    "status": "absent_correctly_abstained",
                    "error_category": None,
                    "evidence": "(not counted as extraction success)",
                })
            else:
                row["missing_abstention"]["false_fabrications"].append(f"profile.{fld}")
                row["field_comparisons"].append({
                    "sample_id": sample_id,
                    "field": f"profile.{fld}",
                    "expected": None,
                    "extracted": _format_report_value(fld, ext_val, redact_pii),
                    "status": "incorrect",
                    "error_category": "unexpected_fabrication_on_missing",
                    "evidence": ev_snip or "no evidence",
                })
            continue

        if fld == "full_name":
            ok = ext_val is not None and _norm_lower(ext_val) == _norm_lower(exp_val)
        elif fld == "email":
            ok = ext_val is not None and _norm_lower(ext_val) == _norm_lower(exp_val)
        else:
            ok = ext_val is not None and _phone_matches(ext_val, exp_val)

        err_cat = None if ok else ("missed_field" if ext_val is None else "value_mismatch")
        row["field_comparisons"].append({
            "sample_id": sample_id,
            "field": f"profile.{fld}",
            "expected": _format_report_value(fld, exp_val, redact_pii),
            "extracted": _format_report_value(fld, ext_val, redact_pii),
            "status": "correct" if ok else "incorrect",
            "error_category": err_cat,
            "evidence": _format_report_value(fld, ev_snip, redact_pii) if redact_pii else ev_snip,
        })

    # 2. Education, Experience, Projects (Bipartite 1-to-1 matching)
    edu_match = _match_education(parsed_dict.get("education") or [], gt.get("education") or [])
    exp_match = _match_experience(parsed_dict.get("experience") or [], gt.get("experience") or [])
    proj_match = _match_projects(parsed_dict.get("projects") or [], gt.get("projects") or [])

    if not gt.get("education") and not parsed_dict.get("education"):
        row["missing_abstention"]["correctly_abstained"] += 1
    if not gt.get("experience") and not parsed_dict.get("experience"):
        row["missing_abstention"]["correctly_abstained"] += 1
    if not gt.get("projects") and not parsed_dict.get("projects"):
        row["missing_abstention"]["correctly_abstained"] += 1

    row["entity_metrics"] = {
        "education": {"tp": edu_match["tp"], "fp": edu_match["fp"], "fn": edu_match["fn"], "gt_count": len(gt.get("education") or []), "ext_count": len(parsed_dict.get("education") or [])},
        "experience": {"tp": exp_match["tp"], "fp": exp_match["fp"], "fn": exp_match["fn"], "gt_count": len(gt.get("experience") or []), "ext_count": len(parsed_dict.get("experience") or [])},
        "projects": {"tp": proj_match["tp"], "fp": proj_match["fp"], "fn": proj_match["fn"], "gt_count": len(gt.get("projects") or []), "ext_count": len(parsed_dict.get("projects") or [])},
    }

    # Add comparison rows for Education, Experience, Projects misses/extras
    for gi, g_edu in enumerate(gt.get("education") or []):
        matched_e = next((ei for ei, gidx in edu_match["matches"] if gidx == gi), None)
        ext_e = (parsed_dict.get("education") or [])[matched_e] if matched_e is not None else None
        ev_str = ((provenance_map.get(f"education[{matched_e}].institution") or {}).get("evidence_snippet") or "")[:140] if matched_e is not None else ""
        row["field_comparisons"].append({
            "sample_id": sample_id,
            "field": f"education[{gi}]",
            "expected": f"{g_edu.get('degree') or ''} @ {g_edu.get('institution') or ''}".strip(),
            "extracted": f"{ext_e.get('degree') or ''} @ {ext_e.get('institution') or ''}".strip() if ext_e else None,
            "status": "correct" if matched_e is not None else "incorrect",
            "error_category": None if matched_e is not None else "missed_entity",
            "evidence": ev_str or (ext_e.get("source_evidence") or "")[:140] if ext_e else "",
        })
    for ei, ext_e in enumerate(parsed_dict.get("education") or []):
        if ei not in edu_match["matched_ext"]:
            row["field_comparisons"].append({
                "sample_id": sample_id,
                "field": f"education_extra[{ei}]",
                "expected": None,
                "extracted": f"{ext_e.get('degree') or ''} @ {ext_e.get('institution') or ''}".strip(),
                "status": "incorrect",
                "error_category": "false_positive_entity",
                "evidence": (ext_e.get("source_evidence") or "")[:140],
            })

    for gi, g_exp in enumerate(gt.get("experience") or []):
        matched_e = next((ei for ei, gidx in exp_match["matches"] if gidx == gi), None)
        ext_x = (parsed_dict.get("experience") or [])[matched_e] if matched_e is not None else None
        row["field_comparisons"].append({
            "sample_id": sample_id,
            "field": f"experience[{gi}]",
            "expected": f"{g_exp.get('role') or ''} @ {g_exp.get('company') or 'N/A'}".strip(),
            "extracted": f"{ext_x.get('role') or ''} @ {ext_x.get('company') or 'N/A'}".strip() if ext_x else None,
            "status": "correct" if matched_e is not None else "incorrect",
            "error_category": None if matched_e is not None else "missed_entity",
            "evidence": (ext_x.get("source_evidence") or "")[:140] if ext_x else "",
        })
    for ei, ext_x in enumerate(parsed_dict.get("experience") or []):
        if ei not in exp_match["matched_ext"]:
            row["field_comparisons"].append({
                "sample_id": sample_id,
                "field": f"experience_extra[{ei}]",
                "expected": None,
                "extracted": f"{ext_x.get('role') or ''} @ {ext_x.get('company') or 'N/A'}".strip(),
                "status": "incorrect",
                "error_category": "false_positive_entity",
                "evidence": (ext_x.get("source_evidence") or "")[:140],
            })

    for gi, g_proj in enumerate(gt.get("projects") or []):
        matched_e = next((ei for ei, gidx in proj_match["matches"] if gidx == gi), None)
        ext_p = (parsed_dict.get("projects") or [])[matched_e] if matched_e is not None else None
        row["field_comparisons"].append({
            "sample_id": sample_id,
            "field": f"projects[{gi}]",
            "expected": g_proj.get("title"),
            "extracted": (ext_p.get("title") or ext_p.get("name")) if ext_p else None,
            "status": "correct" if matched_e is not None else "incorrect",
            "error_category": None if matched_e is not None else "missed_entity",
            "evidence": (ext_p.get("source_evidence") or "")[:140] if ext_p else "",
        })
    for ei, ext_p in enumerate(parsed_dict.get("projects") or []):
        if ei not in proj_match["matched_ext"]:
            row["field_comparisons"].append({
                "sample_id": sample_id,
                "field": f"projects_extra[{ei}]",
                "expected": None,
                "extracted": ext_p.get("title") or ext_p.get("name"),
                "status": "incorrect",
                "error_category": "false_positive_entity",
                "evidence": (ext_p.get("source_evidence") or "")[:140],
            })

    # 3. Skills Evaluation (Technical separated from Non-Technical; Forbidden checked strictly)
    gt_skills_block = gt.get("skills", {})
    gt_tech_map = {_canonical_skill_key(s): _canonical_skill_display(s) for s in (gt_skills_block.get("technical_skills") or []) if _canonical_skill_key(s)}
    gt_nontech_map = {_canonical_skill_key(s): s for s in (gt_skills_block.get("non_technical_skills") or []) if _canonical_skill_key(s)}
    ext_tech_map = _collect_all_extracted_technical_skills(parsed_dict)

    tech_tp_keys = set(ext_tech_map) & set(gt_tech_map)
    tech_fp_keys = set(ext_tech_map) - set(gt_tech_map)
    tech_fn_keys = set(gt_tech_map) - set(ext_tech_map)

    nontech_matched = set(ext_tech_map) & set(gt_nontech_map)
    row["skill_metrics"] = {
        "tp": len(tech_tp_keys),
        "fp": len(tech_fp_keys),
        "fn": len(tech_fn_keys),
        "matched": sorted(gt_tech_map[k] for k in tech_tp_keys),
        "false_positives": sorted(ext_tech_map[k] for k in tech_fp_keys),
        "missed": sorted(gt_tech_map[k] for k in tech_fn_keys),
        "non_technical_expected": len(gt_nontech_map),
        "non_technical_matched_in_skills": sorted(gt_nontech_map[k] for k in nontech_matched),
    }

    # 4. Evidence Grounding Evaluation
    grounding = evaluate_evidence_grounding(parsed_dict, source_text)
    if redact_pii:
        for chk in grounding["checks"]:
            chk["snippet"] = _scrub_contact_in_text(chk["snippet"])
            if chk["target"].startswith("profile."):
                chk["value"] = str(_format_report_value(chk["target"], chk["value"], True))
    row["evidence_grounding"] = grounding

    # 5. Unsupported Skill Extraction Rate & Forbidden Skill Leakage Rate
    # Phrase & component tokens inside explicit non-technical skills (e.g. "Agile Scrum" -> "agile", "scrum")
    gt_nontech_token_keys: Set[str] = set(gt_nontech_map.keys())
    for raw_nt in gt_skills_block.get("non_technical_skills") or []:
        for tok in re.findall(r"[A-Za-z0-9.+#/-]+", raw_nt):
            tk = _canonical_skill_key(tok)
            if len(tk) >= 3:
                gt_nontech_token_keys.add(tk)

    forbidden_entries = gt_skills_block.get("forbidden_skills") or []
    forbidden_map = {_canonical_skill_key(f["skill"]): f for f in forbidden_entries if _canonical_skill_key(f.get("skill", ""))}

    ungrounded_skill_keys = {
        _canonical_skill_key(c["value"])
        for c in grounding["checks"]
        if (c["target"].startswith("skills.") or "]." in c["target"]) and not c["grounded"]
    }
    unsupported_extracted: List[Dict[str, str]] = []
    forbidden_leaked: List[Dict[str, str]] = []
    for k, disp in sorted(ext_tech_map.items()):
        if k in forbidden_map:
            entry = {
                "skill": disp,
                "reason": f"forbidden_{forbidden_map[k]['reason']}",
                "mention_text": str(forbidden_map[k].get("mention_text") or ""),
            }
            unsupported_extracted.append(entry)
            forbidden_leaked.append(entry)
        elif k in ungrounded_skill_keys:
            unsupported_extracted.append({
                "skill": disp,
                "reason": "ungrounded_evidence",
                "mention_text": "",
            })
        elif k in tech_fp_keys and k not in gt_nontech_token_keys:
            unsupported_extracted.append({
                "skill": disp,
                "reason": "ungrounded_or_unexpected_skill",
                "mention_text": "",
            })

    total_traps = len(forbidden_map)
    row["unsupported_skill_extraction"] = {
        "unsupported_skills": unsupported_extracted,
        "count": len(unsupported_extracted),
        "extracted_count": len(ext_tech_map),
        "rate": round(len(unsupported_extracted) / len(ext_tech_map), 4) if ext_tech_map else None,
    }
    row["forbidden_skill_leakage"] = {
        "leaked": forbidden_leaked,
        "leaked_count": len(forbidden_leaked),
        "total_traps": total_traps,
        "rate": round(len(forbidden_leaked) / total_traps, 4) if total_traps else None,
    }

    # Record skill & evidence comparison rows concisely
    if tech_fn_keys or tech_fp_keys or unsupported_extracted:
        row["field_comparisons"].append({
            "sample_id": sample_id,
            "field": "skills.technical",
            "expected": sorted(gt_tech_map.values()),
            "extracted": sorted(ext_tech_map.values()),
            "status": "incorrect",
            "error_category": "skill_mismatch_or_unsupported",
            "evidence": f"missed={sorted(gt_tech_map[k] for k in tech_fn_keys)}, extra={sorted(ext_tech_map[k] for k in tech_fp_keys)}, unsupported={[u['skill'] + ':' + u['reason'] for u in unsupported_extracted]}",
        })
    else:
        row["field_comparisons"].append({
            "sample_id": sample_id,
            "field": "skills.technical",
            "expected": sorted(gt_tech_map.values()),
            "extracted": sorted(ext_tech_map.values()),
            "status": "correct",
            "error_category": None,
            "evidence": f"All {len(tech_tp_keys)} skills verified with grounded evidence.",
        })

    for bad_ev in [c for c in grounding["checks"] if not c["grounded"]]:
        row["field_comparisons"].append({
            "sample_id": sample_id,
            "field": f"evidence.{bad_ev['target']}",
            "expected": "traceable + semantically supportive snippet",
            "extracted": bad_ev["snippet"] or "<empty>",
            "status": "incorrect",
            "error_category": f"evidence_{bad_ev['reason']}",
            "evidence": f"traceable={bad_ev['traceable']}, semantic={bad_ev['semantically_supports']}",
        })

    return row


def aggregate_mode_results(rows: List[Dict[str, Any]], split: str, mode: ProcessingMode) -> Dict[str, Any]:
    total = len(rows)
    parsed_ok = sum(1 for r in rows if r["parse_outcome"] == "success")
    ocr_ok = sum(1 for r in rows if r["ocr_status"] == "ocr_succeeded")
    ocr_unavail = sum(1 for r in rows if r["parse_outcome"] == "ocr_unavailable")
    genuine_fail = sum(1 for r in rows if r["parse_outcome"] == "genuine_parsing_failure")
    non_ocr_rows = [r for r in rows if not r["requires_ocr"]]
    non_ocr_ok = sum(1 for r in non_ocr_rows if r["parse_outcome"] == "success")

    def _scalar_acc(field_key: str) -> Optional[Dict[str, Any]]:
        relevant = [
            c
            for r in rows
            if r["parse_outcome"] != "ocr_unavailable"
            for c in r["field_comparisons"]
            if c["field"] == field_key and c["status"] in ("correct", "incorrect") and c["expected"] is not None
        ]
        if not relevant:
            return None
        correct = sum(1 for c in relevant if c["status"] == "correct")
        return {"accuracy": round(correct / len(relevant), 4), "correct": correct, "total_expected": len(relevant)}

    def _prf1(tp: int, fp: int, fn: int) -> Dict[str, Any]:
        p = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
        r = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
        if p is None or r is None:
            f1 = None
        else:
            f1 = round((2 * p * r / (p + r)) if (p + r) > 0 else 0.0, 4)
        return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}

    success_rows = [r for r in rows if r["parse_outcome"] == "success"]
    edu_tp = sum(r["entity_metrics"]["education"]["tp"] for r in success_rows)
    edu_fp = sum(r["entity_metrics"]["education"]["fp"] for r in success_rows)
    edu_fn = sum(r["entity_metrics"]["education"]["fn"] for r in success_rows)

    exp_tp = sum(r["entity_metrics"]["experience"]["tp"] for r in success_rows)
    exp_fp = sum(r["entity_metrics"]["experience"]["fp"] for r in success_rows)
    exp_fn = sum(r["entity_metrics"]["experience"]["fn"] for r in success_rows)

    proj_tp = sum(r["entity_metrics"]["projects"]["tp"] for r in success_rows)
    proj_fp = sum(r["entity_metrics"]["projects"]["fp"] for r in success_rows)
    proj_fn = sum(r["entity_metrics"]["projects"]["fn"] for r in success_rows)

    sk_tp = sum(r["skill_metrics"]["tp"] for r in success_rows)
    sk_fp = sum(r["skill_metrics"]["fp"] for r in success_rows)
    sk_fn = sum(r["skill_metrics"]["fn"] for r in success_rows)

    unsup_count = sum(r["unsupported_skill_extraction"]["count"] for r in success_rows)
    total_ext_skills = sum(r["unsupported_skill_extraction"]["extracted_count"] for r in success_rows)
    forbidden_leaked_count = sum(r["forbidden_skill_leakage"]["leaked_count"] for r in success_rows)
    total_forbidden_traps = sum(r["forbidden_skill_leakage"]["total_traps"] for r in success_rows)
    total_dataset_traps = sum(r["forbidden_skill_leakage"].get("total_traps", 0) for r in rows)
    excluded_ocr_traps = sum(
        r["forbidden_skill_leakage"].get("total_traps", 0)
        for r in rows
        if r["parse_outcome"] == "ocr_unavailable"
    )

    ev_total = sum(r["evidence_grounding"]["total_checks"] for r in success_rows)
    ev_trace = sum(r["evidence_grounding"]["traceable_count"] for r in success_rows)
    ev_sem = sum(r["evidence_grounding"]["semantic_support_count"] for r in success_rows)
    ev_grounded = sum(r["evidence_grounding"]["grounded_count"] for r in success_rows)

    abstained = sum(r["missing_abstention"]["correctly_abstained"] for r in success_rows)
    false_fabs = [f for r in success_rows for f in r["missing_abstention"]["false_fabrications"]]

    ai_client_avail = any(r["ai_telemetry"].get("ai_client_available") for r in rows)
    planned_targets_total = sum(r["ai_telemetry"].get("planned_repair_targets", 0) for r in rows)
    ai_invoked = sum(1 for r in rows if r["ai_telemetry"]["ai_invoked"])
    ai_used = sum(1 for r in rows if r["ai_telemetry"]["ai_used"])
    ai_acc = sum(r["ai_telemetry"]["ai_repairs_accepted"] for r in rows)
    ai_rej = sum(r["ai_telemetry"]["ai_repairs_rejected"] for r in rows)
    ai_errs = [{"sample_id": r["sample_id"], "ai_error": r["ai_telemetry"]["ai_error"]} for r in rows if r["ai_telemetry"]["ai_error"]]

    if mode == ProcessingMode.LOCAL_FAST:
        ai_exec_status = "not_applicable_local_fast"
    elif ai_errs:
        ai_exec_status = "ai_invocation_failed"
    elif ai_invoked > 0:
        ai_exec_status = "ai_invoked"
    elif not ai_client_avail:
        ai_exec_status = "ai_client_unavailable"
    elif planned_targets_total == 0:
        ai_exec_status = "ai_no_targets_needed"
    else:
        ai_exec_status = "ai_not_invoked"

    return {
        "benchmark_scope": "synthetic_framework_validation" if split == "synthetic" else "real_anonymized_evaluation",
        "warning": (
            "SYNTHETIC FRAMEWORK VALIDATION ONLY — Do not interpret synthetic scores as real-world parsing accuracy."
            if split == "synthetic"
            else "Real anonymized evaluation report."
        ),
        "mode": mode.value,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tesseract_available": find_tesseract_binary() is not None,
        "counts": {
            "total_resumes": total,
            "parsed_successfully": parsed_ok,
            "non_ocr_resumes": len(non_ocr_rows),
            "non_ocr_parsed_successfully": non_ocr_ok,
            "ocr_succeeded": ocr_ok,
            "ocr_unavailable": ocr_unavail,
            "genuine_parsing_failures": genuine_fail,
        },
        "metrics": {
            "overall_parsing_success_rate": round(parsed_ok / total, 4) if total else 0.0,
            "non_ocr_parsing_success_rate": round(non_ocr_ok / len(non_ocr_rows), 4) if non_ocr_rows else None,
            "name_extraction_accuracy": _scalar_acc("profile.full_name"),
            "email_extraction_accuracy": _scalar_acc("profile.email"),
            "phone_extraction_accuracy": _scalar_acc("profile.phone"),
            "education": _prf1(edu_tp, edu_fp, edu_fn),
            "experience": _prf1(exp_tp, exp_fp, exp_fn),
            "projects": _prf1(proj_tp, proj_fp, proj_fn),
            "skills": _prf1(sk_tp, sk_fp, sk_fn),
            "unsupported_skill_extraction_rate": {
                "rate": round(unsup_count / total_ext_skills, 4) if total_ext_skills else None,
                "unsupported_extracted_skills": unsup_count,
                "total_extracted_skills": total_ext_skills,
            },
            "forbidden_skill_leakage_rate": {
                "rate": round(forbidden_leaked_count / total_forbidden_traps, 4) if total_forbidden_traps else None,
                "leaked_count": forbidden_leaked_count,
                "total_forbidden_traps": total_forbidden_traps,
                "total_dataset_traps": total_dataset_traps,
                "excluded_ocr_unavailable_traps": excluded_ocr_traps,
            },
            "evidence_grounding": {
                "traceability_accuracy": round(ev_trace / ev_total, 4) if ev_total else None,
                "semantic_support_accuracy": round(ev_sem / ev_total, 4) if ev_total else None,
                "combined_grounding_accuracy": round(ev_grounded / ev_total, 4) if ev_total else None,
                "traceable_count": ev_trace,
                "semantic_support_count": ev_sem,
                "grounded_count": ev_grounded,
                "total_checks": ev_total,
            },
            "missing_info_abstention": {
                "correctly_abstained_absent_units": abstained,
                "false_fabrications_on_missing": false_fabs,
            },
        },
        "ai_telemetry_summary": {
            "ai_client_available": ai_client_avail,
            "execution_status": ai_exec_status,
            "planned_repair_targets": planned_targets_total,
            "ai_invoked_resumes": ai_invoked,
            "ai_used_resumes": ai_used,
            "ai_repairs_accepted": ai_acc,
            "ai_repairs_rejected": ai_rej,
            "ai_errors_count": len(ai_errs),
            "ai_errors": ai_errs,
        },
        "per_resume": rows,
    }


def _pct(val: Optional[float]) -> str:
    return f"{val * 100:.1f}%" if val is not None else "N/A"


def render_markdown_report(summary: Dict[str, Any]) -> str:
    m = summary["metrics"]
    c = summary["counts"]
    ai = summary["ai_telemetry_summary"]
    lines: List[str] = [
        f"# Niyukti Resume Parser Evaluation Report — Mode: `{summary['mode']}`",
        "",
        f"> **SCOPE NOTICE:** {summary['warning']}",
        "",
        f"- **Generated:** `{summary['generated_at']}`",
        f"- **Processing Mode:** `{summary['mode']}`",
        f"- **Tesseract OCR Available:** `{summary['tesseract_available']}`",
        f"- **AI Execution Status:** `{ai['execution_status']}` (`ai_client_available={ai['ai_client_available']}`, `planned_repair_targets={ai['planned_repair_targets']}`, `ai_invoked_resumes={ai['ai_invoked_resumes']}`)",
        "",
    ]

    if summary["mode"] == "hybrid_accurate" and ai["execution_status"] == "ai_client_unavailable":
        lines.extend([
            f"> **AI FALLBACK NOTICE:** `OpenAIRepairClient` is unavailable (missing `OPENAI_API_KEY` or SDK client). `{ai['planned_repair_targets']}` planned repair targets across parsed resumes were NOT submitted to an LLM, so these numbers reflect deterministic local fallback only — not live AI repair.",
            "",
        ])

    lines.extend([
        "## 1. Execution & OCR Summary",
        "",
        "| Bucket | Count |",
        "|---|---:|",
        f"| Total Resumes Evaluated | {c['total_resumes']} |",
        f"| Parsed Successfully | {c['parsed_successfully']} |",
        f"| Non-OCR Resumes Parsed | {c['non_ocr_parsed_successfully']} / {c['non_ocr_resumes']} |",
        f"| Scanned PDFs — OCR Succeeded | {c['ocr_succeeded']} |",
        f"| Scanned PDFs — OCR Unavailable | {c['ocr_unavailable']} |",
        f"| Genuine Parsing Failures | {c['genuine_parsing_failures']} |",
        "",
        "## 2. Accuracy, Precision, Recall & Grounding Metrics",
        "",
        "| Metric | Score | Details |",
        "|---|---:|---|",
        f"| Overall Parsing Success Rate | {_pct(m['overall_parsing_success_rate'])} | {c['parsed_successfully']} / {c['total_resumes']} resumes |",
        f"| Digital (Non-OCR) Parsing Success Rate | {_pct(m['non_ocr_parsing_success_rate'])} | {c['non_ocr_parsed_successfully']} / {c['non_ocr_resumes']} digital resumes |",
        f"| Name Extraction Accuracy | {_pct(m['name_extraction_accuracy']['accuracy'] if m['name_extraction_accuracy'] else None)} | {m['name_extraction_accuracy']['correct']}/{m['name_extraction_accuracy']['total_expected']} (OCR-unavailable & missing excluded) |" if m["name_extraction_accuracy"] else "| Name Extraction Accuracy | N/A | 0 expected |",
        f"| Email Extraction Accuracy | {_pct(m['email_extraction_accuracy']['accuracy'] if m['email_extraction_accuracy'] else None)} | {m['email_extraction_accuracy']['correct']}/{m['email_extraction_accuracy']['total_expected']} (OCR-unavailable & missing excluded) |" if m["email_extraction_accuracy"] else "| Email Extraction Accuracy | N/A | 0 expected |",
        f"| Phone Extraction Accuracy | {_pct(m['phone_extraction_accuracy']['accuracy'] if m['phone_extraction_accuracy'] else None)} | {m['phone_extraction_accuracy']['correct']}/{m['phone_extraction_accuracy']['total_expected']} (OCR-unavailable & missing excluded) |" if m["phone_extraction_accuracy"] else "| Phone Extraction Accuracy | N/A | 0 expected |",
        f"| Education Precision / Recall | {_pct(m['education']['precision'])} / {_pct(m['education']['recall'])} | TP={m['education']['tp']}, FP={m['education']['fp']}, FN={m['education']['fn']} |",
        f"| Experience Precision / Recall | {_pct(m['experience']['precision'])} / {_pct(m['experience']['recall'])} | TP={m['experience']['tp']}, FP={m['experience']['fp']}, FN={m['experience']['fn']} |",
        f"| Project Precision / Recall | {_pct(m['projects']['precision'])} / {_pct(m['projects']['recall'])} | TP={m['projects']['tp']}, FP={m['projects']['fp']}, FN={m['projects']['fn']} |",
        f"| Skill Precision / Recall / F1 | {_pct(m['skills']['precision'])} / {_pct(m['skills']['recall'])} / {_pct(m['skills']['f1'])} | TP={m['skills']['tp']}, FP={m['skills']['fp']}, FN={m['skills']['fn']} |",
        f"| Unsupported Skill Extraction Rate | {_pct(m['unsupported_skill_extraction_rate']['rate'])} | {m['unsupported_skill_extraction_rate']['unsupported_extracted_skills']} / {m['unsupported_skill_extraction_rate']['total_extracted_skills']} extracted skills |",
        f"| Forbidden Skill Leakage Rate | {_pct(m['forbidden_skill_leakage_rate']['rate'])} | {m['forbidden_skill_leakage_rate']['leaked_count']} / {m['forbidden_skill_leakage_rate']['total_forbidden_traps']} parsed traps ({m['forbidden_skill_leakage_rate']['total_dataset_traps']} in full dataset; {m['forbidden_skill_leakage_rate']['excluded_ocr_unavailable_traps']} in OCR-unavailable) |",
        f"| Evidence Traceability Accuracy | {_pct(m['evidence_grounding']['traceability_accuracy'])} | {m['evidence_grounding']['traceable_count']} / {m['evidence_grounding']['total_checks']} claims traceable |",
        f"| Evidence Semantic Support Accuracy | {_pct(m['evidence_grounding']['semantic_support_accuracy'])} | {m['evidence_grounding']['semantic_support_count']} / {m['evidence_grounding']['total_checks']} snippets semantically supportive |",
        f"| Combined Evidence-Grounding Accuracy | {_pct(m['evidence_grounding']['combined_grounding_accuracy'])} | {m['evidence_grounding']['grounded_count']} / {m['evidence_grounding']['total_checks']} traceable + supported |",
        "",
        "## 3. Missing Info & AI Repair Telemetry",
        "",
        f"- **Correctly Abstained Absent Units (not counted in extraction accuracy):** `{m['missing_info_abstention']['correctly_abstained_absent_units']}`",
        f"- **False Fabrications on Missing Fields:** `{m['missing_info_abstention']['false_fabrications_on_missing'] or 'None'}`",
        f"- **AI Client Available:** `{ai['ai_client_available']}`",
        f"- **AI Execution Status:** `{ai['execution_status']}`",
        f"- **Planned Repair Targets vs Executed:** `{ai['planned_repair_targets']} planned` / `{ai['ai_invoked_resumes']} resumes invoked` (`{ai['ai_used_resumes']} applied`)",
        f"- **AI Repairs Accepted / Rejected:** `{ai['ai_repairs_accepted']} accepted` / `{ai['ai_repairs_rejected']} rejected`",
        f"- **AI Invocation Errors:** `{ai['ai_errors_count']}`",
        "",
        "## 4. Per-Resume Breakdown",
        "",
        "| Sample ID | Format / Layout | Outcome | OCR Status | Skills F1 | Grounding | AI Status / Error |",
        "|---|---|---|---|---:|---:|---|",
    ])

    for r in summary["per_resume"]:
        sm = r.get("skill_metrics") or {}
        if sm and r["parse_outcome"] == "success":
            tp, fp, fn = sm["tp"], sm["fp"], sm["fn"]
            p = (tp / (tp + fp)) if (tp + fp) else None
            rec = (tp / (tp + fn)) if (tp + fn) else None
            sf1 = f"{(2 * p * rec / (p + rec) if (p + rec) else 0.0) * 100:.1f}%" if (p is not None and rec is not None) else "N/A"
            gr = _pct((r.get("evidence_grounding") or {}).get("grounding_accuracy"))
        else:
            sf1 = "N/A"
            gr = "N/A"
        ai_col = r["ai_telemetry"].get("ai_error") or f"{r['ai_telemetry'].get('ai_status', '-')} (plan={r['ai_telemetry'].get('planned_repair_targets', 0)})"
        lines.append(
            f"| `{r['sample_id']}` | `{r['file_type']}` / `{r['layout_type']}` | `{r['parse_outcome']}` | `{r['ocr_status']}` | {sf1} | {gr} | {ai_col} |"
        )

    lines.extend([
        "",
        "## 5. Field & Evidence Audit Details (Errors, Absences & Diagnostics)",
        "",
        "| Sample ID | Field / Entity | Expected Value | Extracted Value | Status | Error Category | Source Evidence |",
        "|---|---|---|---|---|---|---|",
    ])

    def _cell(v: Any) -> str:
        s = "-" if v is None else str(v)
        return s.replace("|", "/").replace("\n", " ")[:120]

    for r in summary["per_resume"]:
        for comp in r["field_comparisons"]:
            lines.append(
                f"| `{comp['sample_id']}` | `{comp['field']}` | {_cell(comp['expected'])} | {_cell(comp['extracted'])} | `{comp['status']}` | `{comp['error_category'] or '-'}` | {_cell(comp['evidence'])} |"
            )

    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    split: str,
    mode: ProcessingMode,
    gt_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    out_prefix: Optional[str] = None,
    redact_pii: Optional[bool] = None,
) -> Tuple[Dict[str, Any], Path, Path]:
    records, schema_errors = load_ground_truth_split(split, gt_dir=gt_dir)
    if schema_errors:
        raise ValueError("Ground-truth validation failed:\n  - " + "\n  - ".join(schema_errors))
    if not records:
        raise ValueError(f"No ground-truth JSON records found for split '{split}'.")

    effective_redact = redact_pii if redact_pii is not None else (split != "synthetic")
    rows = [evaluate_single_resume(gt, mode=mode, redact_pii=effective_redact) for gt in records]
    summary = aggregate_mode_results(rows, split=split, mode=mode)

    reports_dir = out_dir or (REPO_ROOT / "benchmark" / "reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_prefix or (
        "synthetic_evaluation_report" if split == "synthetic" else "real_evaluation_report"
    )
    json_path = reports_dir / f"{prefix}_{mode.value}.json"
    md_path = reports_dir / f"{prefix}_{mode.value}.md"

    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(summary), encoding="utf-8")
    return summary, json_path, md_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Niyukti Phase 1 Real-World & Synthetic Benchmark Evaluator")
    parser.add_argument("--split", choices=["synthetic", "real_anonymized"], default="synthetic")
    parser.add_argument("--mode", choices=["LOCAL_FAST", "HYBRID_ACCURATE", "both"], default="both")
    parser.add_argument("--gt-dir", type=str, default=None, help="Optional custom ground-truth JSON directory")
    parser.add_argument("--out-dir", type=str, default=None, help="Optional custom reports directory")
    parser.add_argument("--out-prefix", type=str, default=None, help="Report filename prefix")
    parser.add_argument("--validate-only", action="store_true", help="Validate ground-truth JSONs without running parser")
    parser.add_argument("--redact-pii", action="store_true", help="Mask contact values in generated reports")
    args = parser.parse_args()

    gt_dir = Path(args.gt_dir) if args.gt_dir else None
    out_dir = Path(args.out_dir) if args.out_dir else None

    records, errors = load_ground_truth_split(args.split, gt_dir=gt_dir)
    if errors:
        print("Ground-truth schema errors:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 2
    if args.validate_only:
        print(f"Validated {len(records)} ground-truth JSON files in split '{args.split}' cleanly.")
        return 0

    modes_to_run = (
        [ProcessingMode.LOCAL_FAST, ProcessingMode.HYBRID_ACCURATE]
        if args.mode == "both"
        else [ProcessingMode(args.mode.lower())]
    )

    for mode in modes_to_run:
        summary, json_path, md_path = run_evaluation(
            split=args.split,
            mode=mode,
            gt_dir=gt_dir,
            out_dir=out_dir,
            out_prefix=args.out_prefix,
            redact_pii=True if args.redact_pii else None,
        )
        c = summary["counts"]
        m = summary["metrics"]
        print(
            f"[{args.split} | {mode.value}] Success={m['overall_parsing_success_rate']*100:.1f}% "
            f"(Non-OCR={_pct(m['non_ocr_parsing_success_rate'])}, OCR-Unavail={c['ocr_unavailable']}, Fail={c['genuine_parsing_failures']}) | "
            f"Skills F1={_pct(m['skills']['f1'])} | Grounding={_pct(m['evidence_grounding']['combined_grounding_accuracy'])} | "
            f"Reports -> {md_path.relative_to(REPO_ROOT)}, {json_path.relative_to(REPO_ROOT)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
