"""
src/ai/gemini_repair_client.py
Structured AI repair client invoking Gemini for selective entity patching.
Applies retry with exponential backoff, structured Pydantic schema generation,
and safe execution without logging sensitive tokens or full resumes.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field

from src.ai.repair_planner import RepairRequest

logger = logging.getLogger(__name__)

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    genai = None
    types = None
    GENAI_AVAILABLE = False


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
    patches: List[EntityPatch] = Field(default_factory=list)
    unresolved: List[UnresolvedItem] = Field(default_factory=list)
    tokens_prompt: int = 0
    tokens_completion: int = 0
    latency_ms: float = 0.0


class GeminiRepairClient:
    """
    Executes selective field repair against Gemini with structured JSON output and retries.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-2.5-flash",
        client: Optional[Any] = None,
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.model_name = model_name

        if client is not None:
            self.client = client
        elif GENAI_AVAILABLE and self.api_key and genai:
            self.client = genai.Client(api_key=self.api_key)
        else:
            self.client = None

    def is_available(self) -> bool:
        return self.client is not None

    def repair(self, request: RepairRequest) -> RepairResponse:
        """
        Submits targeted repair targets to Gemini and parses the structured response.
        Retries up to 2 times on invalid JSON or transient API errors, fails safely on
        auth/rate-limit/timeout/malformed errors without crashing or inventing fields.
        """
        if not self.is_available():
            return RepairResponse(
                repair_id=request.repair_id,
                patches=[],
                unresolved=[
                    UnresolvedItem(
                        field="__ai_client__",
                        reason="Gemini client unavailable or API key not configured",
                    )
                ],
            )

        prompt = self._build_prompt(request)
        max_retries = 2
        last_error: Optional[Exception] = None
        t_start = time.perf_counter()

        for attempt in range(max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=RepairResponse,
                        temperature=0.0,
                    ) if types else None,
                )

                raw_text = response.text if hasattr(response, "text") else str(response)
                if not raw_text or not str(raw_text).strip():
                    raise ValueError("Empty response received from Gemini")

                validated = RepairResponse.model_validate_json(raw_text)
                validated.repair_id = request.repair_id
                validated.latency_ms = round((time.perf_counter() - t_start) * 1000, 2)

                # Extract token usage telemetry if available
                if hasattr(response, "usage_metadata") and response.usage_metadata:
                    validated.tokens_prompt = getattr(response.usage_metadata, "prompt_token_count", 0) or 0
                    validated.tokens_completion = getattr(response.usage_metadata, "candidates_token_count", 0) or 0

                return validated

            except Exception as exc:
                last_error = exc
                err_msg = str(exc)
                err_low = err_msg.lower()
                logger.warning("Gemini repair attempt %d failed: %s", attempt + 1, err_msg)

                # Do not retry permanent authentication / permission errors
                if any(tok in err_low for tok in ("401", "403", "api key not valid", "permission_denied", "unauthenticated")):
                    break

                if attempt < max_retries:
                    time.sleep(1.0 * (2 ** attempt))

        # Exhausted retries or hit fatal error: fail safely without raising or leaking
        return RepairResponse(
            repair_id=request.repair_id,
            patches=[],
            unresolved=[
                UnresolvedItem(
                    field="__ai_client__",
                    reason=f"Repair failed safely: {type(last_error).__name__}: {str(last_error)}",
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
1. ONLY propose patches for the requested target fields.
2. Every value MUST be directly supported by text in the provided Source Context.
3. If the field is not present in the Source Context, do NOT guess or hallucinate. Mark is_supported_by_source=false.
4. Never return generic placeholders like 'Unknown Company', 'Untitled Project', 'N/A', or 'Not Specified'.
5. Set confidence between 0.0 and 1.0 reflecting how clear the text evidence is.
6. Copy the exact substring into 'evidence'.

--- Targets To Repair ---
{json.dumps(targets_summary, indent=2)}

--- Source Context ---
{request.source_context}
"""
