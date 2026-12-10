"""
Unit tests for OpenAIResumeExtractor (Responses API + Structured Outputs,
page boundaries, scanned PDF vision images, telemetry, and secret redaction).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from src.ai.openai_extractor import (
    IndependentExtractionPayload,
    OpenAIResumeExtractor,
    format_page_bounded_text,
)
from src.schemas import ResumeJSONSchema


def test_format_page_bounded_text_retains_pages_and_links():
    text = format_page_bounded_text(
        raw_text="ignored",
        page_texts=["Page one content", "Page two content"],
        hyperlinks=["https://github.com/example/repo"],
    )
    assert "--- PAGE 1 ---" in text
    assert "Page one content" in text
    assert "--- PAGE 2 ---" in text
    assert "Page two content" in text
    assert "--- EMBEDDED HYPERLINKS ---" in text
    assert "https://github.com/example/repo" in text


def test_independent_extractor_responses_api_and_vision_attachment():
    sample_payload = {
        "profile": {
            "full_name": "Jane Doe",
            "summary": "Backend engineer.",
            "email": "jane@example.com",
            "phone": "+1-555-0100",
            "location": "Austin, TX",
            "github_url": "https://github.com/janedoe",
            "linkedin_url": "https://linkedin.com/in/janedoe",
            "portfolio_url": None,
            "evidence": {
                "source_text": "Jane Doe | jane@example.com",
                "page_number": 1,
                "confidence": 0.99,
                "is_explicit": True,
            },
        },
        "education": [
            {
                "institution": "State University",
                "degree": "B.Tech",
                "course": "B.Tech",
                "specialization": "Computer Science",
                "start_year": 2020,
                "end_year": 2024,
                "graduation_year": 2024,
                "cgpa": 8.7,
                "percentage": None,
                "backlogs": None,
                "is_schooling_10": False,
                "is_schooling_12": False,
                "evidence": {
                    "source_text": "B.Tech Computer Science, State University, 2020-2024",
                    "page_number": 1,
                    "confidence": 0.95,
                    "is_explicit": True,
                },
            }
        ],
        "technical_skills": {
            "skills": ["Python", "FastAPI"],
            "categories": [
                {"category": "Languages", "skills": ["Python"]},
                {"category": "Frameworks", "skills": ["FastAPI"]},
            ],
            "evidence": {
                "source_text": "Skills: Python, FastAPI",
                "page_number": 1,
                "confidence": 0.98,
                "is_explicit": True,
            },
        },
        "projects": [
            {
                "name": "Alpha",
                "subtitle": None,
                "role": "Developer",
                "description": None,
                "problem_statement": "Automated parsing",
                "technologies": ["Python"],
                "features": ["PDF extraction"],
                "implementation_details": [],
                "contributions": [],
                "achievements": [],
                "url": "https://github.com/janedoe/alpha",
                "evidence": {
                    "source_text": "Alpha - Automated parsing",
                    "page_number": 1,
                    "confidence": 0.92,
                    "is_explicit": True,
                },
            }
        ],
        "experience": [],
        "achievements": [],
        "certifications": [],
        "ambiguous_fields": [],
    }

    captured_kwargs = {}

    class _MockResponses:
        @staticmethod
        def create(**kwargs):
            captured_kwargs.update(kwargs)
            return SimpleNamespace(
                output_text=json.dumps(sample_payload),
                usage=SimpleNamespace(input_tokens=500, output_tokens=200, total_tokens=700),
            )

    class _MockClient:
        responses = _MockResponses()

    extractor = OpenAIResumeExtractor(api_key="sk-test-1234567890", client=_MockClient())
    res = extractor.extract_independent(
        raw_text="Jane Doe",
        page_texts=["Jane Doe\njane@example.com"],
        page_images=[{"page_number": 1, "png_bytes": b"\x89PNG\r\n\x1a\n"}],
    )

    assert res.success is True
    assert res.telemetry.api_calls == 1
    assert res.telemetry.tokens_input == 500
    assert res.telemetry.tokens_output == 200
    assert res.telemetry.tokens_total == 700
    assert res.telemetry.estimated_cost_usd > 0
    assert res.telemetry.vision_pages_sent == [1]

    # Verify Responses API strict schema was passed
    assert captured_kwargs["text"]["format"]["type"] == "json_schema"
    assert captured_kwargs["text"]["format"]["strict"] is True
    assert any(c["type"] == "input_image" for c in captured_kwargs["input"][0]["content"])

    # Verify schema compliance of mapped output
    validated = ResumeJSONSchema.model_validate(res.target_json.model_dump())
    assert validated.profile.full_name == "Jane Doe"
    assert validated.technical_skills.categories == {
        "Languages": ["Python"],
        "Frameworks": ["FastAPI"],
    }


def test_independent_extractor_sanitizes_secrets_on_error():
    secret = "sk-proj-SecretKeyForErrorTest999"

    class _FailingResponses:
        @staticmethod
        def create(**kwargs):
            raise RuntimeError(f"Auth error with key {secret}")

    class _FailingClient:
        responses = _FailingResponses()

    extractor = OpenAIResumeExtractor(api_key=secret, client=_FailingClient(), max_retries=0)
    res = extractor.extract_independent("Sample resume text")

    assert res.success is False
    assert res.telemetry.api_calls == 1
    assert len(res.telemetry.errors) == 1
    assert secret not in res.telemetry.errors[0]
    assert "[REDACTED_API_KEY]" in res.telemetry.errors[0]
