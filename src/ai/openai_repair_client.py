"""
src/ai/openai_repair_client.py
Structured AI repair client invoking OpenAI (gpt-4o-mini by default) for selective entity patching.
Applies retry with exponential backoff, strict JSON output, and safe failure handling
without logging sensitive tokens or full resumes.

Flow Role:
    RepairPlanner -> OpenAIRepairClient.repair(RepairRequest)
      -> Calls OpenAI Chat Completions (JSON mode, retries up to 2x)
      -> Validates output via RepairResponse schema -> Flows to RepairValidator.validate()
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Literal, Optional
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

from src.ai.repair_planner import RepairRequest

logger = logging.getLogger(__name__)

# =========================================================================
# SECTION 1: Backend Environment Loading & Secret Redaction
# Reads .env for dev without overriding Render/host env vars; masks keys in logs/errors.
# =========================================================================
# Load local .env for development without overriding host/Render environment variables
load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env", override=False)

_SECRET_PATTERNS = (
    re.compile(r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._-]{8,}", re.IGNORECASE),
    re.compile(r"(OPENAI_API_KEY\s*=\s*)(\S+)", re.IGNORECASE),
)


def normalize_api_key(raw_key: Optional[str]) -> Optional[str]:
    """Return stripped non-empty API key or None."""
    if not isinstance(raw_key, str):
        return None
    cleaned = raw_key.strip()
    return cleaned or None


def sanitize_secret_text(message: Optional[str]) -> str:
    """Redact API keys or bearer tokens from logs, metrics, and error messages."""
    if not message:
        return ""
    sanitized = str(message)
    sanitized = _SECRET_PATTERNS[0].sub("[REDACTED_API_KEY]", sanitized)
    sanitized = _SECRET_PATTERNS[1].sub(r"\1[REDACTED]", sanitized)
    sanitized = _SECRET_PATTERNS[2].sub(r"\1[REDACTED]", sanitized)
    return sanitized

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OpenAI = None  # type: ignore
    OPENAI_AVAILABLE = False

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


# =========================================================================
# SECTION 2: Strict Structured Patch Response Contracts
# =========================================================================
class FieldPatch(BaseModel):
    field: str
    value: str = ""
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str = ""
    reasoning: str = ""
    is_supported_by_source: bool = False


class EntityPatch(BaseModel):
    entity_type: Literal["profile", "education", "experience", "project", "skill"]
    entity_index: Optional[int] = None
    action: Literal["create", "update", "reject"] = "update"
    fields: List[FieldPatch] = Field(default_factory=list)


class UnresolvedItem(BaseModel):
    field: Optional[str] = None
    reason: Optional[str] = None
    snippet: Optional[str] = None


class RepairResponse(BaseModel):
    repair_id: str
    model_name: str = DEFAULT_OPENAI_MODEL
    patches: List[EntityPatch] = Field(default_factory=list)
    unresolved: List[UnresolvedItem] = Field(default_factory=list)
    tokens_prompt: int = 0
    tokens_completion: int = 0
    latency_ms: float = 0.0


# =========================================================================
# SECTION 3: OpenAI Transport Client, Backoff Retries & Prompt Builder
# Next -> RepairResponse passes into RepairValidator.validate().
# =========================================================================
class OpenAIRepairClient:
    """
    Executes selective field repair against OpenAI Chat Completions with structured JSON output and retries.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        client: Optional[Any] = None,
    ):
        self.api_key = normalize_api_key(api_key) or normalize_api_key(os.getenv("OPENAI_API_KEY"))
        self.model_name = (model_name or os.getenv("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL

        if client is not None:
            self.client = client
        elif OPENAI_AVAILABLE and self.api_key and OpenAI is not None:
            self.client = OpenAI(api_key=self.api_key)
        else:
            self.client = None

    def __repr__(self) -> str:
        return f"OpenAIRepairClient(model={self.model_name!r}, configured={self.is_available()})"

    def is_available(self) -> bool:
        return self.client is not None

    def repair(self, request: RepairRequest) -> RepairResponse:
        """
        Submits targeted repair targets to OpenAI and parses the structured JSON response.
        Retries up to 2 times on invalid JSON or transient API errors; fails safely on
        auth/rate-limit/timeout/malformed errors without crashing or inventing fields.
        """
        if not self.is_available():
            return RepairResponse(
                repair_id=request.repair_id,
                model_name=self.model_name,
                patches=[],
                unresolved=[
                    UnresolvedItem(
                        field="__ai_client__",
                        reason="OpenAI client unavailable: backend AI is not configured",
                    )
                ],
            )

        prompt = self._build_prompt(request)
        max_retries = 2
        last_error: Optional[Exception] = None
        t_start = time.perf_counter()

        for attempt in range(max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a strict resume verification and field repair assistant. "
                                "Return ONLY a valid JSON object matching the RepairResponse schema. "
                                "Never invent fields or values not supported verbatim by the Source Context."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.0,
                )

                raw_text: Optional[str] = None
                if hasattr(response, "choices") and response.choices:
                    raw_text = response.choices[0].message.content
                elif hasattr(response, "text"):
                    raw_text = response.text

                if not raw_text or not str(raw_text).strip():
                    raise ValueError("Empty response received from OpenAI")

                validated = RepairResponse.model_validate_json(str(raw_text))
                validated.repair_id = request.repair_id
                validated.model_name = self.model_name
                validated.latency_ms = round((time.perf_counter() - t_start) * 1000, 2)

                # Extract token usage telemetry if available
                usage = getattr(response, "usage", None)
                if usage:
                    validated.tokens_prompt = getattr(usage, "prompt_tokens", 0) or 0
                    validated.tokens_completion = getattr(usage, "completion_tokens", 0) or 0

                return validated

            except Exception as exc:
                last_error = exc
                err_msg = sanitize_secret_text(str(exc))
                err_low = err_msg.lower()
                logger.warning("OpenAI repair attempt %d failed: %s", attempt + 1, err_msg)

                # Do not retry permanent authentication / permission errors
                if any(
                    tok in err_low
                    for tok in ("401", "403", "invalid_api_key", "incorrect api key", "authentication", "permission_denied")
                ):
                    break

                if attempt < max_retries:
                    time.sleep(1.0 * (2 ** attempt))

        return RepairResponse(
            repair_id=request.repair_id,
            model_name=self.model_name,
            patches=[],
            unresolved=[
                UnresolvedItem(
                    field="__ai_client__",
                    reason=f"Repair failed safely: {type(last_error).__name__}: {sanitize_secret_text(str(last_error))}",
                )
            ],
            latency_ms=round((time.perf_counter() - t_start) * 1000, 2),
        )

    def _build_prompt(self, request: RepairRequest) -> str:
        """Builds a strict, bounded repair prompt with target instructions."""
        targets_summary: List[Dict[str, Any]] = []
        for t in request.targets:
            targets_summary.append({
                "entity_type": t.entity_type,
                "entity_index": t.entity_index,
                "fields": t.fields,
                "reason": t.reason,
                "current_value": t.current_value,
            })

        return f"""You are an expert resume verification and field repair assistant.
You are given a set of targeted damaged/missing fields and bounded source text.

CRITICAL INSTRUCTIONS:
1. Return valid JSON matching this exact top-level schema:
{{
  "repair_id": "{request.repair_id}",
  "patches": [
    {{
      "entity_type": "profile | education | experience | project | skill",
      "entity_index": 0,
      "action": "update | create | reject",
      "fields": [
        {{
          "field": "field_name",
          "value": "exact corrected value",
          "confidence": 0.95,
          "evidence": "exact substring from Source Context",
          "reasoning": "brief explanation",
          "is_supported_by_source": true
        }}
      ]
    }}
  ],
  "unresolved": []
}}
2. ONLY propose patches for the exact requested target fields and entity_index values.
3. Every value MUST be directly supported by text in the provided Source Context.
4. If the field is not present in the Source Context, do NOT guess or hallucinate. Mark is_supported_by_source=false.
5. Never return generic placeholders like 'Unknown Company', 'Untitled Project', 'N/A', or 'Not Specified'.
6. Set confidence between 0.0 and 1.0 reflecting how clear the text evidence is.
7. Copy the exact supporting substring into 'evidence'.

--- Targets To Repair ---
{json.dumps(targets_summary, indent=2)}

--- Source Context ---
{request.source_context}
"""


# Backward-compatibility alias
GeminiRepairClient = OpenAIRepairClient
