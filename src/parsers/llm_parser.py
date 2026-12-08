"""
src/parsers/llm_parser.py
Legacy/compatibility OpenAI parser used when explicit mock LLM instances are
injected in tests or direct targeted/full LLM extraction is called.
Standard production HYBRID_ACCURATE repair uses OpenAIRepairClient + RepairPlanner.
"""

import logging
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from src.ai.openai_repair_client import normalize_api_key, sanitize_secret_text
from src.schemas import Experience, Project, ResumeOutput

logger = logging.getLogger(__name__)

# Load local .env for development without overriding host/Render environment variables
load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env", override=False)

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OpenAI = None  # type: ignore
    OPENAI_AVAILABLE = False

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


class HybridAIOutput(BaseModel):
    linkedin_url: Optional[str] = None
    github_url: Optional[str] = None
    portfolio_url: Optional[str] = None
    summary: Optional[str] = None
    full_name: Optional[str] = None
    location: Optional[str] = None
    phone: Optional[str] = None
    experience: List[Experience] = Field(default_factory=list)
    projects: List[Project] = Field(default_factory=list)


class TargetedAIOutput(BaseModel):
    summary: Optional[str] = None
    location: Optional[str] = None
    experience: List[Experience] = Field(default_factory=list)
    projects: List[Project] = Field(default_factory=list)


class ResumeLLMParser:
    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        self.api_key = normalize_api_key(api_key) or normalize_api_key(os.getenv("OPENAI_API_KEY"))
        self.model_name = (model_name or os.getenv("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL
        if OPENAI_AVAILABLE and self.api_key and OpenAI is not None:
            self.client = OpenAI(api_key=self.api_key)
        else:
            self.client = None

    def __repr__(self) -> str:
        return f"ResumeLLMParser(model={self.model_name!r}, configured={self.is_available()})"

    def is_available(self) -> bool:
        return self.client is not None

    def _call_json_completion(self, prompt: str, temperature: float = 0.1) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise resume parsing assistant. Return ONLY valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
            temperature=temperature,
        )
        return response.choices[0].message.content or ""

    def parse_hybrid_entities(
        self,
        profile_text: str,
        experience_text: str,
        projects_text: str,
        missing_profile_fields: Optional[List[str]] = None,
    ) -> HybridAIOutput:
        """
        Targeted Hybrid AI Call:
        Extracts unstructured Experience & Projects, and resolves missing profile fields
        from the profile header text.
        """
        if not self.client:
            raise ValueError(
                "OpenAI client is not initialized. Backend OPENAI_API_KEY is not configured in server environment."
            )

        fields_guidance = ""
        if missing_profile_fields:
            fields_guidance = (
                f"CRITICAL: Look carefully in the Profile Header text to extract "
                f"these missing fields: {', '.join(missing_profile_fields)}."
            )

        prompt = f"""You are a high-speed resume entity extraction engine.
Extract structured entities strictly from the provided text blocks below into JSON.
{fields_guidance}

Extraction Schema:
- linkedin_url: Candidate's LinkedIn profile full URL (e.g. https://linkedin.com/in/...).
- github_url: Candidate's GitHub profile full URL (e.g. https://github.com/...).
- portfolio_url: Candidate's personal portfolio or website URL
- summary: Professional bio, career objective, or summary paragraph
- full_name: Candidate's full name
- location: Candidate's location (City, State, Country)
- phone: Candidate's phone number if and ONLY if explicitly written in the header.
- projects: list of {{ title, role, description, technologies: [], link }}
- experience: list of {{ company, role, experience_type, start_date, end_date, description, technologies: [] }}

--- Profile Header Text ---
{profile_text}

--- Projects Text ---
{projects_text}

--- Experience Text ---
{experience_text}
"""

        max_retries = 2
        for attempt in range(max_retries):
            try:
                raw_json = self._call_json_completion(prompt, temperature=0.1)
                return HybridAIOutput.model_validate_json(raw_json)
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(1.5)
                else:
                    raise e

    def parse_experience_and_projects(
        self, experience_text: str, projects_text: str
    ) -> Tuple[List[Experience], List[Project]]:
        result = self.parse_hybrid_entities("", experience_text, projects_text)
        return result.experience, result.projects

    def parse_resume_full(self, resume_text: str, metadata_defaults: dict) -> ResumeOutput:
        if not self.client:
            raise ValueError(
                "OpenAI client is not initialized. Backend OPENAI_API_KEY is not configured in server environment."
            )

        prompt = f"""You are an expert resume parsing engine.
Analyze the raw resume text below and extract all entities strictly into the specified JSON format.

JSON Schema requirements:
- profile: {{ full_name, email, phone, location, linkedin_url, github_url, portfolio_url, summary }}
- education: list of {{ institution, degree, field_of_study, start_date, end_date, grade_or_gpa }}
- technical_skills: {{ technologies: [] }}
- projects: list of {{ title, role, description, technologies: [], link }}
- experience: list of {{ company, role, experience_type, start_date, end_date, description, technologies: [] }}
- certifications: []
- achievements: []
- metadata:
    parser_version: "1.0"
    status: "completed"
    created_at: "{metadata_defaults.get('timestamp')}"
    parsed_at: "{metadata_defaults.get('timestamp')}"
    file_name: "{metadata_defaults.get('file_name')}"
    file_hash: "{metadata_defaults.get('file_hash')}"
    file_size_bytes: {metadata_defaults.get('file_size_bytes')}
    ai_called_for_projects_or_experience: true
    is_scanned_pdf: {str(metadata_defaults.get('is_scanned', False)).lower()}

--- Resume Raw Text ---
{resume_text}
"""

        raw_json = self._call_json_completion(prompt, temperature=0.1)
        return ResumeOutput.model_validate_json(raw_json)

    def parse_targeted_sections(self, targeted_payload: Dict[str, str]) -> Dict[str, Any]:
        if not self.client:
            return {}

        prompt = f"""You are an expert resume parsing engine. Extract structured data ONLY from the text provided below.
Return a valid JSON object matching this schema:
{{
  "summary": "string or null",
  "location": "City, State/Country or null",
  "experience": [
    {{
      "company": "Company Name",
      "role": "Job Title",
      "experience_type": "full_time | internship | virtual_internship | part_time | contract | freelance | volunteer",
      "start_date": "YYYY-MM or YYYY or null",
      "end_date": "YYYY-MM or YYYY or Present or null",
      "description": "Concise bullet summary string",
      "technologies": ["tech1", "tech2"]
    }}
  ],
  "projects": [
    {{
      "title": "Project Name",
      "role": "Role or null",
      "description": "Project overview",
      "technologies": ["tech1", "tech2"],
      "link": "url or null"
    }}
  ]
}}

--- Header / Profile Text ---
{targeted_payload.get('profile_text', '')}

--- Experience Text ---
{targeted_payload.get('experience_text', '')}

--- Projects Text ---
{targeted_payload.get('projects_text', '')}

--- Summary Text ---
{targeted_payload.get('summary_text', '')}

Only return pure JSON. Do not fabricate or invent facts not present in the text.
"""
        try:
            raw_json = self._call_json_completion(prompt, temperature=0.1)
            validated = TargetedAIOutput.model_validate_json(raw_json)
            return validated.model_dump()
        except Exception as e:
            logger.error("Error in parse_targeted_sections: %s", sanitize_secret_text(str(e)))
            return {}
