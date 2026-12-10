"""
src/ai/openai_extractor.py
Independent OpenAI resume extraction engine using the Responses API with
Structured Outputs (strict JSON Schema).

Analyzes the original resume text (with explicit page boundaries) and, for
scanned/low-density PDF pages, page images directly — never repairing
pre-existing heuristic JSON.
"""

from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Literal, Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from src.ai.openai_repair_client import (
    DEFAULT_OPENAI_MODEL,
    normalize_api_key,
    sanitize_secret_text,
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

logger = logging.getLogger(__name__)

load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env", override=False)

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OpenAI = None  # type: ignore
    OPENAI_AVAILABLE = False


# Pricing per 1M tokens (USD) for cost estimation
_MODEL_PRICING_PER_1M: Dict[str, Dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-4.1": {"input": 2.00, "output": 8.00},
    "gpt-5-mini": {"input": 0.25, "output": 2.00},
}


def estimate_token_cost_usd(
    model_name: str, input_tokens: int, output_tokens: int
) -> float:
    """Estimate API cost in USD from token counts and model pricing table."""
    base_model = (model_name or DEFAULT_OPENAI_MODEL).strip().lower()
    pricing = _MODEL_PRICING_PER_1M.get(base_model)
    if pricing is None:
        for key, val in _MODEL_PRICING_PER_1M.items():
            if base_model.startswith(key):
                pricing = val
                break
    if pricing is None:
        pricing = _MODEL_PRICING_PER_1M[DEFAULT_OPENAI_MODEL]
    cost = (input_tokens / 1_000_000.0) * pricing["input"] + (
        output_tokens / 1_000_000.0
    ) * pricing["output"]
    return round(cost, 6)


# =========================================================================
# Internal Evidence & Independent Extraction Models
# =========================================================================
class ExtractedEvidence(BaseModel):
    source_text: str = ""
    page_number: Optional[int] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    is_explicit: bool = True


class IndependentProfile(BaseModel):
    full_name: Optional[str] = None
    summary: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    github_url: Optional[str] = None
    linkedin_url: Optional[str] = None
    portfolio_url: Optional[str] = None
    evidence: ExtractedEvidence = Field(default_factory=ExtractedEvidence)


class IndependentEducationEntry(BaseModel):
    institution: Optional[str] = None
    degree: Optional[str] = None
    course: Optional[str] = None
    specialization: Optional[str] = None
    start_year: Optional[int] = None
    end_year: Optional[int] = None
    graduation_year: Optional[int] = None
    cgpa: Optional[float] = None
    percentage: Optional[float] = None
    backlogs: Optional[int] = None
    is_schooling_10: bool = False
    is_schooling_12: bool = False
    evidence: ExtractedEvidence = Field(default_factory=ExtractedEvidence)


class IndependentSkillCategory(BaseModel):
    category: str
    skills: List[str] = Field(default_factory=list)


class IndependentTechnicalSkills(BaseModel):
    skills: List[str] = Field(default_factory=list)
    categories: List[IndependentSkillCategory] = Field(default_factory=list)
    evidence: ExtractedEvidence = Field(default_factory=ExtractedEvidence)


class IndependentProject(BaseModel):
    name: Optional[str] = None
    subtitle: Optional[str] = None
    role: Optional[str] = None
    description: Optional[str] = None
    problem_statement: Optional[str] = None
    technologies: List[str] = Field(default_factory=list)
    features: List[str] = Field(default_factory=list)
    implementation_details: List[str] = Field(default_factory=list)
    contributions: List[str] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)
    url: Optional[str] = None
    evidence: ExtractedEvidence = Field(default_factory=ExtractedEvidence)


class IndependentExperience(BaseModel):
    company: Optional[str] = None
    organization: Optional[str] = None
    role: Optional[str] = None
    employment_type: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    description: Optional[str] = None
    responsibilities: List[str] = Field(default_factory=list)
    technologies: List[str] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)
    evidence: ExtractedEvidence = Field(default_factory=ExtractedEvidence)


class IndependentAchievement(BaseModel):
    title: str
    description: Optional[str] = None
    organization: Optional[str] = None
    position: Optional[str] = None
    score: Optional[str] = None
    year: Optional[int] = None
    associated_project: Optional[str] = None
    category: str = "general"
    raw: Optional[str] = None
    evidence: ExtractedEvidence = Field(default_factory=ExtractedEvidence)


class IndependentCertification(BaseModel):
    name: str
    issuing_organization: Optional[str] = None
    issue_date: Optional[str] = None
    year: Optional[int] = None
    expiration_date: Optional[str] = None
    credential_id: Optional[str] = None
    credential_url: Optional[str] = None
    skills: List[str] = Field(default_factory=list)
    evidence: ExtractedEvidence = Field(default_factory=ExtractedEvidence)


class AmbiguousFieldNote(BaseModel):
    field_path: str
    reason: str
    source_snippet: Optional[str] = None
    page_number: Optional[int] = None


class IndependentExtractionPayload(BaseModel):
    profile: IndependentProfile = Field(default_factory=IndependentProfile)
    education: List[IndependentEducationEntry] = Field(default_factory=list)
    technical_skills: IndependentTechnicalSkills = Field(default_factory=IndependentTechnicalSkills)
    projects: List[IndependentProject] = Field(default_factory=list)
    experience: List[IndependentExperience] = Field(default_factory=list)
    achievements: List[IndependentAchievement] = Field(default_factory=list)
    certifications: List[IndependentCertification] = Field(default_factory=list)
    ambiguous_fields: List[AmbiguousFieldNote] = Field(default_factory=list)


class OpenAIExtractionTelemetry(BaseModel):
    api_calls: int = 0
    model_name: str = DEFAULT_OPENAI_MODEL
    api_used: str = "responses"
    tokens_input: int = 0
    tokens_output: int = 0
    tokens_total: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    vision_pages_sent: List[int] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)


class OpenAIExtractionResult(BaseModel):
    payload: IndependentExtractionPayload = Field(default_factory=IndependentExtractionPayload)
    target_json: ResumeJSONSchema = Field(default_factory=ResumeJSONSchema)
    telemetry: OpenAIExtractionTelemetry = Field(default_factory=OpenAIExtractionTelemetry)
    success: bool = False


def _enforce_strict_json_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively convert a Pydantic JSON schema into OpenAI Structured Outputs
    strict-mode compatible JSON schema (additionalProperties: false, all properties required).
    """
    def _walk(node: Any, in_properties: bool = False) -> Any:
        if isinstance(node, list):
            return [_walk(x, in_properties=False) for x in node]
        if not isinstance(node, dict):
            return node

        out: Dict[str, Any] = {}
        for k, v in node.items():
            if not in_properties and k in ("default", "title"):
                continue
            out[k] = _walk(v, in_properties=(k == "properties"))

        # OpenAI strict mode forbids $ref having sibling keywords; unwrap if needed
        if "$ref" in out and len(out) > 1:
            ref_val = out["$ref"]
            out = {"$ref": ref_val}

        if not in_properties and out.get("type") == "object" and "properties" in out:
            out["additionalProperties"] = False
            out["required"] = list(out["properties"].keys())

        if "$defs" in out and isinstance(out["$defs"], dict):
            for def_name, def_schema in out["$defs"].items():
                out["$defs"][def_name] = _walk(def_schema, in_properties=False)

        return out

    return _walk(schema, in_properties=False)


_INDEPENDENT_EXTRACTION_SCHEMA = _enforce_strict_json_schema(
    IndependentExtractionPayload.model_json_schema()
)


def independent_payload_to_target_json(
    payload: IndependentExtractionPayload,
) -> ResumeJSONSchema:
    """Map IndependentExtractionPayload to the fixed non-negotiable ResumeJSONSchema."""
    p = payload.profile
    profile_out = ProfileTargetSchema(
        full_name=p.full_name,
        summary=p.summary,
        contact=ContactDetailsSchema(
            email=p.email,
            phone=p.phone,
            location=p.location,
        ),
        links=LinksSchema(
            github=p.github_url,
            linkedin=p.linkedin_url,
            portfolio=p.portfolio_url,
        ),
    )

    degree_out = DegreeSchema()
    schooling_out = SchoolingSchema()
    edu_entries: List[EducationEntrySchema] = []
    primary_selected = False

    for edu in payload.education:
        edu_entries.append(
            EducationEntrySchema(
                institution=edu.institution,
                degree=edu.degree,
                course=edu.course or edu.degree,
                specialization=edu.specialization,
                start_year=edu.start_year,
                end_year=edu.end_year,
                graduation_year=edu.graduation_year or edu.end_year,
                cgpa=edu.cgpa,
                percentage=edu.percentage,
                backlogs=edu.backlogs,
            )
        )
        if edu.is_schooling_10:
            if schooling_out.class_10_percentage is None:
                schooling_out.class_10_percentage = edu.percentage
                schooling_out.class_10_school = edu.institution
                schooling_out.class_10_year = edu.end_year or edu.graduation_year
        elif edu.is_schooling_12:
            if schooling_out.class_12_percentage is None:
                schooling_out.class_12_percentage = edu.percentage
                schooling_out.class_12_school = edu.institution
                schooling_out.class_12_year = edu.end_year or edu.graduation_year
        elif not primary_selected:
            degree_out = DegreeSchema(
                institution=edu.institution,
                Course=edu.course or edu.degree,
                specialization=edu.specialization,
                start_year=edu.start_year,
                end_year=edu.end_year,
                cgpa=edu.cgpa,
                backlogs=edu.backlogs,
            )
            primary_selected = True

    categories_dict: Dict[str, List[str]] = {}
    for cat_item in payload.technical_skills.categories:
        if cat_item.category and cat_item.skills:
            categories_dict[cat_item.category] = list(cat_item.skills)

    # Deduplicate skills preserving order
    seen_skills = set()
    skills_clean: List[str] = []
    for sk in payload.technical_skills.skills:
        s_clean = sk.strip()
        if s_clean and s_clean.lower() not in seen_skills:
            seen_skills.add(s_clean.lower())
            skills_clean.append(s_clean)

    tech_out = TechnicalSkillsTargetSchema(
        skills=skills_clean,
        categories=categories_dict,
    )

    projects_out = [
        ProjectTargetItem(
            name=pr.name,
            subtitle=pr.subtitle,
            role=pr.role,
            description=pr.description,
            problem_statement=pr.problem_statement,
            technologies=list(pr.technologies),
            features=list(pr.features),
            implementation_details=list(pr.implementation_details),
            contributions=list(pr.contributions),
            achievements=list(pr.achievements),
            url=pr.url,
        )
        for pr in payload.projects
    ]

    exp_out = [
        ExperienceTargetItem(
            company=ex.company or ex.organization,
            organization=ex.organization or ex.company,
            role=ex.role,
            employment_type=ex.employment_type,
            start_date=ex.start_date,
            end_date=ex.end_date,
            description=ex.description,
            responsibilities=list(ex.responsibilities),
            technologies=list(ex.technologies),
            achievements=list(ex.achievements),
        )
        for ex in payload.experience
    ]

    ach_out = [
        AchievementDetail(
            title=ac.title,
            description=ac.description,
            organization=ac.organization,
            position=ac.position,
            score=ac.score,
            year=ac.year,
            associated_project=ac.associated_project,
            category=ac.category or "general",
            raw=ac.raw,
        )
        for ac in payload.achievements
    ]

    certs_out = [
        CertificationTargetItem(
            name=ce.name,
            issuing_organization=ce.issuing_organization,
            issue_date=ce.issue_date,
            year=ce.year,
            expiration_date=ce.expiration_date,
            credential_id=ce.credential_id,
            credential_url=ce.credential_url,
            skills=list(ce.skills),
        )
        for ce in payload.certifications
    ]

    return ResumeJSONSchema(
        profile=profile_out,
        education=EducationTargetSchema(
            degree=degree_out,
            schooling=schooling_out,
            entries=edu_entries,
        ),
        technical_skills=tech_out,
        projects=projects_out,
        experience=exp_out,
        achievements=ach_out,
        certifications=certs_out,
    )


def format_page_bounded_text(
    raw_text: str,
    page_texts: Optional[List[str]] = None,
    hyperlinks: Optional[List[str]] = None,
) -> str:
    """Format extracted resume text with explicit --- PAGE N --- boundaries."""
    if page_texts:
        parts = [
            f"--- PAGE {idx + 1} ---\n{text.strip()}"
            for idx, text in enumerate(page_texts)
            if text and text.strip()
        ]
        formatted = "\n\n".join(parts)
    else:
        formatted = f"--- PAGE 1 ---\n{(raw_text or '').strip()}"

    if hyperlinks:
        links_block = "\n".join(sorted(set(hyperlinks)))
        if "Embedded Links:" not in formatted:
            formatted = f"{formatted}\n\n--- EMBEDDED HYPERLINKS ---\n{links_block}"
    return formatted


class OpenAIResumeExtractor:
    """
    Independent OpenAI resume extraction engine using Responses API + Structured Outputs.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        client: Optional[Any] = None,
        timeout_seconds: float = 60.0,
        max_output_tokens: int = 8192,
        max_retries: int = 2,
    ) -> None:
        self.api_key = normalize_api_key(api_key) or normalize_api_key(
            os.getenv("OPENAI_API_KEY")
        )
        self.model_name = (
            model_name or os.getenv("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
        ).strip() or DEFAULT_OPENAI_MODEL
        self.timeout_seconds = timeout_seconds
        self.max_output_tokens = max_output_tokens
        self.max_retries = max_retries

        if client is not None:
            self.client = client
        elif OPENAI_AVAILABLE and self.api_key and OpenAI is not None:
            self.client = OpenAI(api_key=self.api_key, timeout=self.timeout_seconds)
        else:
            self.client = None

    def __repr__(self) -> str:
        return (
            f"OpenAIResumeExtractor(model={self.model_name!r}, "
            f"configured={self.is_available()})"
        )

    def is_available(self) -> bool:
        return self.client is not None

    def extract_independent(
        self,
        raw_text: str,
        page_texts: Optional[List[str]] = None,
        hyperlinks: Optional[List[str]] = None,
        page_images: Optional[List[Dict[str, Any]]] = None,
    ) -> OpenAIExtractionResult:
        """
        Independently extract all resume sections from the original resume content
        using OpenAI Responses API + Structured Outputs.
        """
        telemetry = OpenAIExtractionTelemetry(model_name=self.model_name)
        if not self.is_available():
            telemetry.errors.append("OpenAI client is not configured.")
            return OpenAIExtractionResult(telemetry=telemetry, success=False)

        bounded_text = format_page_bounded_text(
            raw_text, page_texts=page_texts, hyperlinks=hyperlinks
        )

        system_instructions = (
            "You are an independent, high-precision resume extraction engine. "
            "Analyze the ORIGINAL resume content (with page boundaries and any attached page images) "
            "and extract every record accurately.\n\n"
            "STRICT RULES:\n"
            "1. Do NOT infer, invent, or guess any information not explicitly supported by the resume. "
            "If a field is missing or ambiguous, return null (and record it in ambiguous_fields if ambiguous).\n"
            "2. Preserve exact relationships between headings, titles, dates, organizations, technologies, "
            "URLs, and bullet points.\n"
            "3. Keep each project, experience, achievement, and certification as its own distinct record—never "
            "merge multiple projects or multiple experiences together.\n"
            "4. Never put a professional summary into achievements, and never absorb standalone achievements "
            "into experience responsibilities.\n"
            "5. Preserve full organization and institution names without truncation.\n"
            "6. For every record, populate `evidence` with the exact supporting source text snippet, "
            "1-based `page_number`, `confidence` (0.0-1.0), and `is_explicit` (true if directly stated)."
        )

        user_content: List[Dict[str, Any]] = [
            {
                "type": "input_text",
                "text": (
                    "Extract Profile, Education, Technical Skills, Projects, Experience, "
                    "Achievements, and Certifications independently from this original resume:\n\n"
                    f"{bounded_text}"
                ),
            }
        ]

        if page_images:
            for img in page_images:
                png_bytes = img.get("png_bytes")
                page_num = img.get("page_number")
                if png_bytes:
                    b64 = base64.b64encode(png_bytes).decode("ascii")
                    user_content.append(
                        {
                            "type": "input_image",
                            "image_url": f"data:image/png;base64,{b64}",
                        }
                    )
                    if isinstance(page_num, int):
                        telemetry.vision_pages_sent.append(page_num)

        t_start = time.perf_counter()
        last_error: Optional[str] = None

        for attempt in range(self.max_retries + 1):
            try:
                telemetry.api_calls += 1
                response = self.client.responses.create(
                    model=self.model_name,
                    instructions=system_instructions,
                    input=[{"role": "user", "content": user_content}],
                    max_output_tokens=self.max_output_tokens,
                    temperature=0.0,
                    text={
                        "format": {
                            "type": "json_schema",
                            "name": "independent_resume_extraction",
                            "strict": True,
                            "schema": _INDEPENDENT_EXTRACTION_SCHEMA,
                        }
                    },
                )

                usage = getattr(response, "usage", None)
                if usage is not None:
                    in_tok = int(getattr(usage, "input_tokens", 0) or 0)
                    out_tok = int(getattr(usage, "output_tokens", 0) or 0)
                    tot_tok = int(getattr(usage, "total_tokens", in_tok + out_tok) or (in_tok + out_tok))
                    telemetry.tokens_input += in_tok
                    telemetry.tokens_output += out_tok
                    telemetry.tokens_total += tot_tok

                raw_output = getattr(response, "output_text", None) or ""
                if not raw_output.strip():
                    raise ValueError("Empty response output_text from OpenAI Responses API.")

                payload = IndependentExtractionPayload.model_validate_json(raw_output)
                target_json = independent_payload_to_target_json(payload)

                telemetry.latency_ms = round((time.perf_counter() - t_start) * 1000, 2)
                telemetry.estimated_cost_usd = estimate_token_cost_usd(
                    self.model_name, telemetry.tokens_input, telemetry.tokens_output
                )
                return OpenAIExtractionResult(
                    payload=payload,
                    target_json=target_json,
                    telemetry=telemetry,
                    success=True,
                )
            except Exception as exc:
                last_error = sanitize_secret_text(str(exc))
                telemetry.errors.append(f"attempt_{attempt + 1}: {last_error}")
                logger.warning(
                    "OpenAI independent extraction attempt %d failed: %s",
                    attempt + 1,
                    last_error,
                )
                if attempt < self.max_retries:
                    time.sleep(min(2.0 ** attempt, 4.0))

        telemetry.latency_ms = round((time.perf_counter() - t_start) * 1000, 2)
        telemetry.estimated_cost_usd = estimate_token_cost_usd(
            self.model_name, telemetry.tokens_input, telemetry.tokens_output
        )
        return OpenAIExtractionResult(telemetry=telemetry, success=False)
