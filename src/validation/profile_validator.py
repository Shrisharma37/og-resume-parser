"""
src/validation/profile_validator.py
Centralized formatting normalization and strict validation for candidate profile fields:
  - Unicode-aware regex/character validation for candidate full_name
  - Hostname + profile-path validation for LinkedIn profile URLs
  - Strict hostname (github.com / www.github.com) + username-path validation for GitHub URLs

Extraction, normalization, and validation are kept strictly separated:
  - Invalid values are flagged with reasons and never silently guessed or replaced.
  - Format-valid social URLs confirm syntax/domain only, never live account existence.

Flow Role:
    Single shared validation authority imported by heuristic_parser (extraction guard),
    repair_validator (AI patch check), data_normalizer, and resume_validator (Layer 2).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

from pydantic import HttpUrl, TypeAdapter, ValidationError

_URL_ADAPTER = TypeAdapter(HttpUrl)

_SEPARATORS = {" ", "'", "\u2019", "-"}
_LINKEDIN_HOST_RE = re.compile(r"^(?:(?:www|[a-z]{2,3})\.)?linkedin\.com$", re.IGNORECASE)
_LINKEDIN_PROFILE_PATH_RE = re.compile(
    r"^/(?:in/[A-Za-z0-9][A-Za-z0-9._~%-]{1,100}|pub/[A-Za-z0-9][A-Za-z0-9._~%/-]{1,100}|profile/[A-Za-z0-9][A-Za-z0-9._~%-]{1,100})$",
    re.IGNORECASE,
)
_GITHUB_HOSTS = {"github.com", "www.github.com"}
_GITHUB_USERNAME_RE = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$"
)
_GITHUB_RESERVED_PATHS = {
    "about", "blog", "collections", "customer-stories", "enterprise", "events",
    "explore", "features", "issues", "join", "login", "marketplace",
    "notifications", "orgs", "pricing", "pulls", "readme", "search",
    "security", "settings", "signup", "sponsors", "team", "topics", "trending",
}
_URL_LIKE_NAME_RE = re.compile(
    r"(?:https?://|www\.|\b[a-z0-9-]+\.(?:com|org|net|io|in|edu|gov|dev|ai)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ProfileValidationResult:
    is_valid: bool
    normalized_value: Optional[str]
    original_value: Optional[str]
    reason: Optional[str] = None
    is_missing: bool = False


# =========================================================================
# SECTION 1: Candidate Name Normalization & Unicode Validation
# =========================================================================
def normalize_whitespace_name(name: Optional[str]) -> Optional[str]:
    """Trims outer spaces, collapses repeated spaces, and applies Unicode NFC normalization."""
    if name is None:
        return None
    cleaned = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(name)).strip())
    return cleaned or None


def _is_unicode_letter(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L")


def _is_unicode_mark(ch: str) -> bool:
    return unicodedata.category(ch).startswith("M")


def validate_full_name(name: Optional[str]) -> ProfileValidationResult:
    """
    Validates candidate full name using Unicode-letter rules equivalent to:
      ^[\\p{L}]+(?:[ '\\u2019-][\\p{L}]+)*$
    (including attached Unicode combining marks following a base letter).
    Rejects digits, emails, URLs, symbols, and malformed separator placement.
    Does not mutate or guess invalid names.
    """
    if name is None or not str(name).strip():
        return ProfileValidationResult(
            is_valid=True,
            is_missing=True,
            normalized_value=None,
            original_value=name,
        )

    orig = str(name)
    cleaned = normalize_whitespace_name(orig)
    if not cleaned:
        return ProfileValidationResult(
            is_valid=True,
            is_missing=True,
            normalized_value=None,
            original_value=orig,
        )

    if "@" in cleaned:
        return ProfileValidationResult(
            is_valid=False,
            normalized_value=None,
            original_value=orig,
            reason=f"Candidate name '{orig}' appears to be an email address or contains '@'",
        )

    if _URL_LIKE_NAME_RE.search(cleaned):
        return ProfileValidationResult(
            is_valid=False,
            normalized_value=None,
            original_value=orig,
            reason=f"Candidate name '{orig}' appears to contain a URL or domain",
        )

    if any(ch.isdigit() or unicodedata.category(ch).startswith("N") for ch in cleaned):
        return ProfileValidationResult(
            is_valid=False,
            normalized_value=None,
            original_value=orig,
            reason=f"Candidate name '{orig}' contains digits or numeric characters",
        )

    if len(cleaned) < 2 or len(cleaned) > 80:
        return ProfileValidationResult(
            is_valid=False,
            normalized_value=None,
            original_value=orig,
            reason=f"Candidate name '{orig}' length is outside valid bounds (2-80 chars)",
        )

    # State machine matching ^[\p{L}\p{M}]+(?:[ '\u2019-][\p{L}\p{M}]+)*$
    expect_letter = True
    has_base_letter = False
    for ch in cleaned:
        if _is_unicode_letter(ch):
            expect_letter = False
            has_base_letter = True
        elif _is_unicode_mark(ch):
            if expect_letter:
                return ProfileValidationResult(
                    is_valid=False,
                    normalized_value=None,
                    original_value=orig,
                    reason=f"Candidate name '{orig}' has a combining mark without a preceding letter",
                )
        elif ch in _SEPARATORS:
            if expect_letter:
                return ProfileValidationResult(
                    is_valid=False,
                    normalized_value=None,
                    original_value=orig,
                    reason=f"Candidate name '{orig}' has misplaced or consecutive separator '{ch}'",
                )
            expect_letter = True
        else:
            return ProfileValidationResult(
                is_valid=False,
                normalized_value=None,
                original_value=orig,
                reason=f"Candidate name '{orig}' contains invalid symbol '{ch}'",
            )

    if expect_letter or not has_base_letter:
        return ProfileValidationResult(
            is_valid=False,
            normalized_value=None,
            original_value=orig,
            reason=f"Candidate name '{orig}' cannot end with a separator or lack letters",
        )

    return ProfileValidationResult(
        is_valid=True,
        normalized_value=cleaned,
        original_value=orig,
    )


# =========================================================================
# SECTION 2: Social URL Preparation, LinkedIn & GitHub Path Validation
# =========================================================================
def _prepare_http_url(raw_url: str) -> tuple[Optional[str], Optional[str]]:
    """Checks basic URL safety/scheme and prepends https:// if scheme is omitted."""
    cleaned = raw_url.strip()
    if any(ch.isspace() for ch in cleaned):
        return None, "URL contains whitespace and is malformed"

    lower = cleaned.lower()
    if "://" in cleaned:
        if not lower.startswith(("http://", "https://")):
            return None, f"Unsupported URL scheme in '{raw_url}'"
        candidate = cleaned
    elif lower.startswith(("mailto:", "tel:", "javascript:", "data:", "file:")):
        return None, f"Unsupported URL scheme in '{raw_url}'"
    else:
        candidate = f"https://{cleaned}"

    return candidate, None


def validate_linkedin_url(url: Optional[str]) -> ProfileValidationResult:
    """
    Validates LinkedIn personal profile URL syntax and host, normalizing valid URLs
    to canonical HTTPS format. Does not verify live account existence.
    """
    if url is None or not str(url).strip():
        return ProfileValidationResult(
            is_valid=True,
            is_missing=True,
            normalized_value=None,
            original_value=url,
        )

    orig = str(url)
    candidate, prep_err = _prepare_http_url(orig)
    if prep_err or not candidate:
        return ProfileValidationResult(
            is_valid=False,
            normalized_value=None,
            original_value=orig,
            reason=prep_err or f"Malformed LinkedIn URL '{orig}'",
        )

    try:
        _URL_ADAPTER.validate_python(candidate)
        parsed = urlparse(candidate)
    except (ValidationError, ValueError):
        return ProfileValidationResult(
            is_valid=False,
            normalized_value=None,
            original_value=orig,
            reason=f"Malformed LinkedIn URL '{orig}'",
        )

    host = (parsed.hostname or "").lower()
    if not _LINKEDIN_HOST_RE.fullmatch(host):
        return ProfileValidationResult(
            is_valid=False,
            normalized_value=None,
            original_value=orig,
            reason=f"URL host '{host}' is not a valid LinkedIn domain",
        )

    clean_path = parsed.path.rstrip("/")
    if not clean_path or ".." in clean_path or not _LINKEDIN_PROFILE_PATH_RE.fullmatch(clean_path):
        return ProfileValidationResult(
            is_valid=False,
            normalized_value=None,
            original_value=orig,
            reason=f"LinkedIn URL '{orig}' must point to a valid profile path (/in/<handle> or /pub/<handle>)",
        )

    normalized = f"https://{host}{clean_path}"
    return ProfileValidationResult(
        is_valid=True,
        normalized_value=normalized,
        original_value=orig,
    )


def validate_github_url(url: Optional[str]) -> ProfileValidationResult:
    """
    Validates GitHub personal profile URL syntax, exact host (github.com or www.github.com),
    and single-segment username path (rejecting repository URLs).
    Does not verify live account existence.
    """
    if url is None or not str(url).strip():
        return ProfileValidationResult(
            is_valid=True,
            is_missing=True,
            normalized_value=None,
            original_value=url,
        )

    orig = str(url)
    candidate, prep_err = _prepare_http_url(orig)
    if prep_err or not candidate:
        return ProfileValidationResult(
            is_valid=False,
            normalized_value=None,
            original_value=orig,
            reason=prep_err or f"Malformed GitHub URL '{orig}'",
        )

    try:
        _URL_ADAPTER.validate_python(candidate)
        parsed = urlparse(candidate)
    except (ValidationError, ValueError):
        return ProfileValidationResult(
            is_valid=False,
            normalized_value=None,
            original_value=orig,
            reason=f"Malformed GitHub URL '{orig}'",
        )

    host = (parsed.hostname or "").lower()
    if host not in _GITHUB_HOSTS:
        return ProfileValidationResult(
            is_valid=False,
            normalized_value=None,
            original_value=orig,
            reason=f"URL host '{host}' must be exactly github.com or www.github.com",
        )

    segments = [seg for seg in parsed.path.strip("/").split("/") if seg]
    if not segments:
        return ProfileValidationResult(
            is_valid=False,
            normalized_value=None,
            original_value=orig,
            reason=f"GitHub URL '{orig}' is missing a username path",
        )

    if len(segments) > 1:
        return ProfileValidationResult(
            is_valid=False,
            normalized_value=None,
            original_value=orig,
            reason=f"GitHub URL '{orig}' appears to be a repository or sub-path rather than a personal profile",
        )

    username = segments[0]
    if username.lower() in _GITHUB_RESERVED_PATHS or not _GITHUB_USERNAME_RE.fullmatch(username):
        return ProfileValidationResult(
            is_valid=False,
            normalized_value=None,
            original_value=orig,
            reason=f"GitHub username '{username}' is invalid or reserved",
        )

    normalized = f"https://{host}/{username}"
    return ProfileValidationResult(
        is_valid=True,
        normalized_value=normalized,
        original_value=orig,
    )
