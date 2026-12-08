"""
src/candidate_resolver.py
Deterministic Candidate Identity Resolver and multi-resume aggregator.
Resolves and merges multiple resume submissions for an individual candidate
using stable contact signals (email, phone, LinkedIn).

Flow Role:
    database.MongoDBClient.upload_resume(sync_candidate=True)
      -> Finds existing Candidate via normalized email / phone / LinkedIn
      -> Updates via merge_resume_into_candidate() (or creates new Candidate)
      -> Links resume_ids, file_hashes, skills, and deduplicated histories.
"""

from __future__ import annotations

import hashlib
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Union

from src.adapters.legacy_resume_adapter import LegacyResumeAdapter
from src.domain_models import (
    Candidate,
    CanonicalResume,
    Contact,
    Education,
    Experience,
    Profile,
    Project,
)
from src.schemas import ResumeOutput

logger = logging.getLogger(__name__)


# =========================================================================
# SECTION 1: Contact Normalization & Identifier Extraction Helpers
# =========================================================================
def _normalize_email(email: Optional[str]) -> Optional[str]:
    """Clean and lower-case email."""
    if not email or not isinstance(email, str):
        return None
    cleaned = email.strip().lower()
    return cleaned if "@" in cleaned and "." in cleaned else None


def _normalize_phone(phone: Optional[str]) -> Optional[str]:
    """Extract standard digits for phone comparison."""
    if not phone or not isinstance(phone, str):
        return None
    # Keep digits and leading +
    digits = re.sub(r"[^\d+]", "", phone.strip())
    raw_digits = re.sub(r"\D", "", digits)
    if len(raw_digits) < 7:
        return None
    return digits


def _normalize_linkedin(url: Optional[str]) -> Optional[str]:
    """Extract canonical LinkedIn profile identifier or clean URL."""
    if not url or not isinstance(url, str):
        return None
    cleaned = url.strip().lower()
    cleaned = re.sub(r"^https?://", "", cleaned)
    cleaned = re.sub(r"^www\.", "", cleaned)
    cleaned = cleaned.rstrip("/")
    # Strip query parameters and anchors
    cleaned = cleaned.split("?")[0].split("#")[0]
    return cleaned if "linkedin.com" in cleaned else None


def extract_candidate_identifiers(data: Any) -> Dict[str, Optional[str]]:
    """
    Extracts contact and profile identifier fields across dict, ResumeOutput,
    CanonicalResume, or Profile instances.
    """
    identifiers: Dict[str, Optional[str]] = {
        "full_name": None,
        "email": None,
        "phone": None,
        "location": None,
        "linkedin_url": None,
    }

    if data is None:
        return identifiers

    # 1. CanonicalResume
    if isinstance(data, CanonicalResume):
        identifiers["full_name"] = data.profile.full_name
        identifiers["email"] = str(data.profile.contact.email) if data.profile.contact.email else None
        identifiers["phone"] = data.profile.contact.phone_e164 or data.profile.contact.phone_raw
        identifiers["location"] = data.profile.contact.location
        identifiers["linkedin_url"] = str(data.profile.contact.linkedin_url) if data.profile.contact.linkedin_url else None
        return identifiers

    # 2. ResumeOutput
    if isinstance(data, ResumeOutput):
        identifiers["full_name"] = data.profile.full_name
        identifiers["email"] = data.profile.email
        identifiers["phone"] = data.profile.phone
        identifiers["location"] = data.profile.location
        identifiers["linkedin_url"] = data.profile.linkedin_url
        return identifiers

    # 3. Profile (canonical)
    if isinstance(data, Profile):
        identifiers["full_name"] = data.full_name
        identifiers["email"] = str(data.contact.email) if data.contact.email else None
        identifiers["phone"] = data.contact.phone_e164 or data.contact.phone_raw
        identifiers["location"] = data.contact.location
        identifiers["linkedin_url"] = str(data.contact.linkedin_url) if data.contact.linkedin_url else None
        return identifiers

    # 4. Dictionary
    if isinstance(data, dict):
        # Look for nested profile
        profile_dict = data.get("profile") if isinstance(data.get("profile"), dict) else data

        identifiers["full_name"] = profile_dict.get("full_name")

        # Contact sub-dictionary (canonical dict) or flat fields (legacy dict)
        contact_dict = profile_dict.get("contact") if isinstance(profile_dict.get("contact"), dict) else {}
        identifiers["email"] = contact_dict.get("email") or profile_dict.get("email")
        identifiers["phone"] = (
            contact_dict.get("phone_e164")
            or contact_dict.get("phone_raw")
            or profile_dict.get("phone")
        )
        identifiers["location"] = contact_dict.get("location") or profile_dict.get("location")
        identifiers["linkedin_url"] = (
            contact_dict.get("linkedin_url")
            or profile_dict.get("linkedin_url")
        )

    return identifiers


def generate_candidate_id(
    data: Any,
    file_hash: Optional[str] = None,
) -> str:
    """
    Generates a deterministic candidate ID using a prioritized hierarchy of stable signals:
    1. Normalized email -> 'cand_email_<sha256[:16]>'
    2. Normalized phone -> 'cand_phone_<sha256[:16]>'
    3. Normalized LinkedIn handle -> 'cand_linkedin_<sha256[:16]>'
    4. Full name + location -> 'cand_name_<sha256[:16]>'
    5. Fallback -> 'cand_anon_<hash[:16]>'
    """
    identifiers = extract_candidate_identifiers(data)

    # 1. Primary: Email
    norm_email = _normalize_email(identifiers.get("email"))
    if norm_email:
        h = hashlib.sha256(norm_email.encode("utf-8")).hexdigest()[:16]
        return f"cand_email_{h}"

    # 2. Secondary: Phone
    norm_phone = _normalize_phone(identifiers.get("phone"))
    if norm_phone:
        h = hashlib.sha256(norm_phone.encode("utf-8")).hexdigest()[:16]
        return f"cand_phone_{h}"

    # 3. Tertiary: LinkedIn
    norm_linkedin = _normalize_linkedin(identifiers.get("linkedin_url"))
    if norm_linkedin:
        h = hashlib.sha256(norm_linkedin.encode("utf-8")).hexdigest()[:16]
        return f"cand_linkedin_{h}"

    # 4. Quaternary: Name + location
    full_name = identifiers.get("full_name")
    if full_name and isinstance(full_name, str) and full_name.strip():
        norm_name = re.sub(r"\s+", " ", full_name.lower().strip())
        norm_loc = (identifiers.get("location") or "").lower().strip()
        key = f"{norm_name}|{norm_loc}"
        if file_hash:
            key += f"|{file_hash}"
        h = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        return f"cand_name_{h}"

    # 5. Anonymous fallback
    if file_hash:
        h = hashlib.sha256(file_hash.encode("utf-8")).hexdigest()[:16]
        return f"cand_anon_{h}"

    # High-entropy random fallback if completely blank
    import uuid
    return f"cand_anon_{uuid.uuid4().hex[:16]}"


def _to_canonical_resume(resume_data: Union[Dict[str, Any], ResumeOutput, CanonicalResume]) -> CanonicalResume:
    """Helper to ensure a CanonicalResume representation."""
    if isinstance(resume_data, CanonicalResume):
        return resume_data
    if isinstance(resume_data, ResumeOutput):
        return LegacyResumeAdapter.to_canonical(resume_data)
    if isinstance(resume_data, dict):
        return LegacyResumeAdapter.to_canonical(resume_data)
    raise TypeError(f"Unsupported resume data type: {type(resume_data).__name__}")


def build_candidate_from_resume(
    resume_data: Union[Dict[str, Any], ResumeOutput, CanonicalResume],
    resume_id: str,
) -> Candidate:
    """
    Constructs a new Candidate entity from a parsed resume document and its database ID.
    """
    canonical = _to_canonical_resume(resume_data)

    file_hash: Optional[str] = None
    if isinstance(resume_data, dict):
        file_hash = resume_data.get("metadata", {}).get("file_hash")
    elif hasattr(resume_data, "metadata") and hasattr(resume_data.metadata, "file_hash"):
        file_hash = getattr(resume_data.metadata, "file_hash", None)
    elif isinstance(canonical.metadata, dict):
        file_hash = canonical.metadata.get("file_hash")

    candidate_id = generate_candidate_id(canonical, file_hash=file_hash)
    now_iso = datetime.now(timezone.utc).isoformat()

    # Aggregate skill names
    skill_names: List[str] = []
    seen_skills: Set[str] = set()
    for s in canonical.skills:
        name = s.canonical_name.strip()
        if name and name.lower() not in seen_skills:
            seen_skills.add(name.lower())
            skill_names.append(name)

    file_hashes = [file_hash] if file_hash else []

    return Candidate(
        candidate_id=candidate_id,
        primary_profile=canonical.profile,
        aggregated_skills=skill_names,
        education_history=list(canonical.education),
        experience_history=list(canonical.experience),
        project_history=list(canonical.projects),
        resume_ids=[str(resume_id)] if resume_id else [],
        latest_resume_id=str(resume_id) if resume_id else None,
        file_hashes=file_hashes,
        created_at=now_iso,
        updated_at=now_iso,
    )


# =========================================================================
# SECTION 2: Candidate Matching & Multi-Resume Merge into Canonical History
# =========================================================================
def merge_resume_into_candidate(
    candidate: Union[Candidate, Dict[str, Any]],
    new_resume: Union[Dict[str, Any], ResumeOutput, CanonicalResume],
    new_resume_id: str,
) -> Candidate:
    """
    Merges a new resume into an existing candidate record, updating skills,
    histories, and file associations while preserving candidate identity and creation date.
    """
    if isinstance(candidate, dict):
        # Strip internal MongoDB _id if present
        clean_cand = {k: v for k, v in candidate.items() if k != "_id"}
        target_candidate = Candidate.model_validate(clean_cand)
    elif isinstance(candidate, Candidate):
        target_candidate = candidate
    else:
        raise TypeError(f"Invalid candidate type: {type(candidate).__name__}")

    canonical = _to_canonical_resume(new_resume)

    # 1. Update resume ID tracking
    new_id_str = str(new_resume_id) if new_resume_id else ""
    if new_id_str and new_id_str not in target_candidate.resume_ids:
        target_candidate.resume_ids.append(new_id_str)
    if new_id_str:
        target_candidate.latest_resume_id = new_id_str

    # 2. Update file hash tracking
    new_hash: Optional[str] = None
    if isinstance(new_resume, dict):
        new_hash = new_resume.get("metadata", {}).get("file_hash")
    elif hasattr(new_resume, "metadata") and hasattr(new_resume.metadata, "file_hash"):
        new_hash = getattr(new_resume.metadata, "file_hash", None)
    elif isinstance(canonical.metadata, dict):
        new_hash = canonical.metadata.get("file_hash")

    if new_hash and new_hash not in target_candidate.file_hashes:
        target_candidate.file_hashes.append(new_hash)

    # 3. Enrich primary profile with any missing fields
    old_prof = target_candidate.primary_profile
    new_prof = canonical.profile

    if not old_prof.full_name and new_prof.full_name:
        old_prof.full_name = new_prof.full_name
    if not old_prof.summary and new_prof.summary:
        old_prof.summary = new_prof.summary

    old_contact = old_prof.contact
    new_contact = new_prof.contact

    if not old_contact.email and new_contact.email:
        old_contact.email = new_contact.email
    if not old_contact.phone_raw and (new_contact.phone_raw or new_contact.phone_e164):
        old_contact.phone_raw = new_contact.phone_raw
        old_contact.phone_e164 = new_contact.phone_e164
    if not old_contact.location and new_contact.location:
        old_contact.location = new_contact.location
    if not old_contact.linkedin_url and new_contact.linkedin_url:
        old_contact.linkedin_url = new_contact.linkedin_url
    if not old_contact.github_url and new_contact.github_url:
        old_contact.github_url = new_contact.github_url
    if not old_contact.portfolio_url and new_contact.portfolio_url:
        old_contact.portfolio_url = new_contact.portfolio_url

    # 4. Merge skills deduplicating case-insensitively
    existing_skills_lower = {s.lower() for s in target_candidate.aggregated_skills}
    for s in canonical.skills:
        name = s.canonical_name.strip()
        if name and name.lower() not in existing_skills_lower:
            existing_skills_lower.add(name.lower())
            target_candidate.aggregated_skills.append(name)

    # 5. Merge Education (deduplicate by institution + degree + end_date)
    existing_edu_keys = {
        (
            (e.institution or "").strip().lower(),
            (e.degree or "").strip().lower(),
            (e.end_date or "").strip().lower(),
        )
        for e in target_candidate.education_history
    }
    for edu in canonical.education:
        key = (
            (edu.institution or "").strip().lower(),
            (edu.degree or "").strip().lower(),
            (edu.end_date or "").strip().lower(),
        )
        if key not in existing_edu_keys and (edu.institution or edu.degree):
            existing_edu_keys.add(key)
            target_candidate.education_history.append(edu)

    # 6. Merge Experience (deduplicate by company + role + start_date)
    existing_exp_keys = {
        (
            (exp.company or "").strip().lower(),
            (exp.role or "").strip().lower(),
            (exp.start_date or "").strip().lower(),
        )
        for exp in target_candidate.experience_history
    }
    for exp in canonical.experience:
        key = (
            (exp.company or "").strip().lower(),
            (exp.role or "").strip().lower(),
            (exp.start_date or "").strip().lower(),
        )
        if key not in existing_exp_keys and (exp.company or exp.role):
            existing_exp_keys.add(key)
            target_candidate.experience_history.append(exp)

    # 7. Merge Projects (deduplicate by title)
    existing_proj_keys = {
        (p.title or "").strip().lower()
        for p in target_candidate.project_history
        if p.title
    }
    for proj in canonical.projects:
        title_key = (proj.title or "").strip().lower()
        if title_key and title_key not in existing_proj_keys:
            existing_proj_keys.add(title_key)
            target_candidate.project_history.append(proj)

    # 8. Update timestamp
    target_candidate.updated_at = datetime.now(timezone.utc).isoformat()
    return target_candidate
