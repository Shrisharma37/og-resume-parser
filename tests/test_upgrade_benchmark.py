"""
Comprehensive regression & benchmark suite for the upgraded Resume Intelligence Engine.
Tests all 12 required resume archetypes, schema compatibility (zero `description` keys),
evidence-based explicit/inferred skill extraction, OpenAI strict json_schema fallback,
file_hash caching, and measures real latency & accuracy metrics.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ai.openai_repair_client import OpenAIRepairClient
from src.ai.repair_planner import RepairRequest, RepairTarget
from src.database import MongoDBClient
from src.orchestrator import ProcessingMode, ResumeParserOrchestrator, _PARSED_RESULT_CACHE
from src.schemas import ResumeJSONSchema, to_target_resume_json


def _assert_no_description_keys(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        assert "description" not in obj, f"Forbidden 'description' key found at {path}"
        for k, v in obj.items():
            _assert_no_description_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_description_keys(item, f"{path}[{idx}]")


BENCHMARK_CASES: List[Dict[str, Any]] = [
    {
        "id": "01_single_col_fresher",
        "text": (
            "Riya Verma\nriya.verma@example.com | +91-9811122233 | https://github.com/riya\n\n"
            "Education\nB.Tech in Computer Science Engineering | Sep 2024 - Expected 2028\n"
            "Institute of Engineering and Technology, DAVV\nCGPA: 8.9/10\n\n"
            "Skills\nPython, Git, SQL\n\n"
            "Projects\nSmart Campus Portal\n• Built REST APIs with FastAPI and PostgreSQL.\n"
        ),
        "expected_projects": 1,
        "expected_experience": 0,
        "expected_skills": {"Python", "Git", "SQL", "FastAPI", "PostgreSQL", "API Development", "REST API"},
        "forbidden_skills": {"React", "AWS"},
    },
    {
        "id": "02_two_column_simulated",
        "text": (
            "Karan Mehta\nkaran@example.com | linkedin.com/in/karanm\n\n"
            "Technical Skills\nTypeScript, React, Node.js, Docker\n\n"
            "Experience\nFrontend Intern | PixelCraft Labs | Jun 2024 - Aug 2024\n"
            "• Built interactive analytics dashboard components in React.\n"
        ),
        "expected_projects": 0,
        "expected_experience": 1,
        "expected_skills": {"TypeScript", "React", "Node.js", "Docker", "Dashboard Development"},
        "forbidden_skills": {"MongoDB"},
    },
    {
        "id": "03_three_plus_projects",
        "text": (
            "Ananya Joshi\nananya@example.com\n\n"
            "Projects\n"
            "OrderHub | Python, FastAPI\n• Designed backend order processing service.\n\n"
            "CodeLint (2024)\n• Static code analyzer for Python repositories.\nGitHub: https://github.com/ananya/codelint\n\n"
            "Lead Scoring Engine\n• Trained XGBoost model for lead prioritization.\n"
        ),
        "expected_projects": 3,
        "expected_experience": 0,
        "expected_skills": {"Python", "FastAPI", "XGBoost"},
        "forbidden_skills": {"Kubernetes"},
    },
    {
        "id": "04_multiple_internships",
        "text": (
            "Vikram Patel\nvikram@example.com\n\n"
            "Experience\n"
            "Software Engineer Intern\nArchitect Solutions Inc\nMay 2024 - Aug 2024\n"
            "• Built microservices using Go and Docker.\n\n"
            "Backend Intern\nCloudScale Systems\nJan 2024 - Apr 2024\n"
            "• Managed Redis caching and PostgreSQL queries.\n"
        ),
        "expected_projects": 0,
        "expected_experience": 2,
        "expected_skills": {"Go", "Docker", "Redis", "PostgreSQL"},
        "forbidden_skills": {"Java"},
    },
    {
        "id": "05_achievements_leadership",
        "text": (
            "Neha Kapoor\nneha@example.com\n\n"
            "Experience\nTech Lead | Campus Dev Club | 2024 - 2025\n"
            "• Led a team of 6 developers to ship the college fest portal.\n\n"
            "Competitive Programming\n"
            "• Smart India Hackathon Winner (2024)\n"
            "• Codeforces Specialist (1450+)\n"
        ),
        "expected_projects": 0,
        "expected_experience": 1,
        "expected_skills": {"Team Leadership"},
        "forbidden_skills": {"TensorFlow"},
    },
    {
        "id": "06_table_education",
        "text": (
            "Siddharth Rao\nsid@example.com\n\n"
            "Education\n"
            "Year | Degree | Institute | Score\n"
            "2025 | B.Tech CSE | NIT Surathkal | 8.7 CGPA\n"
            "2021 | Class XII | Delhi Public School | 94.2%\n"
        ),
        "expected_projects": 0,
        "expected_experience": 0,
        "expected_skills": set(),
        "forbidden_skills": set(),
    },
    {
        "id": "07_scanned_pdf_ocr",
        "text": (
            "Priya Nair\npriya.nair@example.com\n\n"
            "Skills\nPython, Scikit-learn, Pandas\n"
        ),
        "is_scanned": True,
        "expected_projects": 0,
        "expected_experience": 0,
        "expected_skills": {"Python", "Scikit-Learn", "Pandas"},
        "forbidden_skills": set(),
    },
    {
        "id": "08_missing_dates",
        "text": (
            "Rohan Das\nrohan@example.com\n\n"
            "Projects\n"
            "Expense Tracker\n• Built personal finance tracker with SQLite.\n"
        ),
        "expected_projects": 1,
        "expected_experience": 0,
        "expected_skills": {"SQLite"},
        "forbidden_skills": {"React", "Python"},
    },
    {
        "id": "09_inferred_project_skills",
        "text": (
            "Meera Iyer\nmeera@example.com\n\n"
            "Projects\n"
            "Automated Ticketing System\n"
            "• Developed an attendance management application that allows students to mark attendance using QR codes, "
            "stores attendance records in MongoDB, and provides an admin dashboard.\n"
        ),
        "expected_projects": 1,
        "expected_experience": 0,
        "expected_skills": {
            "MongoDB",
            "QR Code Integration",
            "Database Management",
            "Attendance Management Systems",
            "Dashboard Development",
        },
        "forbidden_skills": {"Python", "React", "AWS"},
    },
    {
        "id": "10_negative_aspirational_skills",
        "text": (
            "Kabir Singh\nkabir@example.com\n\n"
            "Skills\nPython, SQL\n\n"
            "Projects\n"
            "CLI Notes\n"
            "• Built a note-taking CLI in Python without using Docker or Kubernetes.\n"
            "• Currently learning Rust and eager to learn Go.\n"
        ),
        "expected_projects": 1,
        "expected_experience": 0,
        "expected_skills": {"Python", "SQL"},
        "forbidden_skills": {"Docker", "Kubernetes", "Rust", "Go"},
    },
    {
        "id": "11_unbulleted_projects",
        "text": (
            "Devika Menon\ndevika@example.com\n\n"
            "Projects\n"
            "UrlShortener\nBuilt URL shortener with Redis.\n\n"
            "DocSearch\nImplemented full-text search with Elasticsearch.\n"
        ),
        "expected_projects": 2,
        "expected_experience": 0,
        "expected_skills": {"Redis", "Elasticsearch"},
        "forbidden_skills": set(),
    },
    {
        "id": "12_embedded_hyperlinks",
        "text": (
            "Arjun Kulkarni\narjun@example.com\n\n"
            "Projects\n"
            "Portfolio Site | https://github.com/arjun/portfolio\n"
            "• Built static portfolio with HTML and CSS.\n\n"
            "Embedded Links:\nhttps://github.com/arjun\nhttps://linkedin.com/in/arjunk\n"
        ),
        "expected_projects": 1,
        "expected_experience": 0,
        "expected_skills": {"HTML5", "CSS3"},
        "forbidden_skills": set(),
    },
]


def run_benchmark() -> Dict[str, Any]:
    _PARSED_RESULT_CACHE.clear()
    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.LOCAL_FAST)

    latencies_ms: List[float] = []
    proj_correct = 0
    exp_correct = 0
    schema_compliant = 0
    tp_skills = 0
    fp_skills = 0
    fn_skills = 0
    unsupported_hits = 0

    for case in BENCHMARK_CASES:
        raw_bytes = case["text"].encode("utf-8")
        orch.extract_document_data = MagicMock(
            return_value={
                "text": case["text"],
                "file_name": f"{case['id']}.pdf",
                "file_hash": hashlib.sha256(raw_bytes).hexdigest(),
                "file_size": len(raw_bytes),
                "is_scanned": case.get("is_scanned", False),
            }
        )
        t0 = time.perf_counter()
        out, _ = orch.parse(raw_bytes, f"{case['id']}.pdf", mode=ProcessingMode.LOCAL_FAST)
        latencies_ms.append((time.perf_counter() - t0) * 1000)

        target = to_target_resume_json(out)
        _assert_no_description_keys(target)
        ResumeJSONSchema.model_validate(target)
        schema_compliant += 1

        if len(target["projects"]) == case["expected_projects"]:
            proj_correct += 1
        if len(target["experience"]) == case["expected_experience"]:
            exp_correct += 1

        got_skills = set(target["technical_skills"]["skills"])
        exp_skills = case["expected_skills"]
        forb_skills = case["forbidden_skills"]

        tp_skills += len(got_skills & exp_skills)
        fn_skills += len(exp_skills - got_skills)
        fp_skills += len(got_skills & forb_skills)
        unsupported_hits += len(got_skills & forb_skills)

    # Verify file_hash cache hit
    t_cache = time.perf_counter()
    _, cache_metrics = orch.parse(
        BENCHMARK_CASES[0]["text"].encode("utf-8"),
        f"{BENCHMARK_CASES[0]['id']}.pdf",
        mode=ProcessingMode.LOCAL_FAST,
    )
    cache_ms = (time.perf_counter() - t_cache) * 1000
    assert cache_metrics.get("cache_hit") is True

    # Verify OpenAI strict json_schema fallback & cost tracking with mocked SDK client
    mock_openai = MagicMock()
    mock_choice = MagicMock()
    mock_choice.finish_reason = "stop"
    mock_choice.message.refusal = None
    mock_choice.message.content = json.dumps({
        "repair_id": "r1",
        "patches": [],
        "unresolved": [],
    })
    mock_resp = MagicMock()
    mock_resp.choices = [mock_choice]
    mock_resp.usage.prompt_tokens = 120
    mock_resp.usage.completion_tokens = 30
    mock_openai.chat.completions.create.return_value = mock_resp

    client = OpenAIRepairClient(api_key="sk-test-dummy", client=mock_openai)
    req = RepairRequest(
        repair_id="r1",
        targets=[RepairTarget(entity_type="profile", fields=["location"], reason="missing")],
        source_context="Indore, MP",
        original_text="Indore, MP",
    )
    r_out = client.repair(req)
    assert r_out.tokens_prompt == 120
    assert r_out.tokens_completion == 30
    call_kwargs = mock_openai.chat.completions.create.call_args.kwargs
    assert call_kwargs["response_format"]["type"] == "json_schema"
    assert call_kwargs["response_format"]["json_schema"]["strict"] is True

    # Verify MongoDB strip of description on write with mongomock
    import mongomock
    db_client = MongoDBClient(uri="mongodb://localhost:27017")
    db_client._client = mongomock.MongoClient()
    res = db_client.upload_resume(out, sync_candidate=True)
    assert res["success"] is True
    stored = db_client.collection.find_one({"metadata.file_hash": out.metadata.file_hash})
    assert stored is not None
    for p in stored.get("projects", []):
        assert "description" not in p

    precision = tp_skills / max(1, tp_skills + fp_skills)
    recall = tp_skills / max(1, tp_skills + fn_skills)
    sorted_lat = sorted(latencies_ms)
    p50 = statistics.median(sorted_lat)
    p95 = sorted_lat[int(0.95 * (len(sorted_lat) - 1))]

    report = {
        "total_cases": len(BENCHMARK_CASES),
        "schema_compliance_rate": round(schema_compliant / len(BENCHMARK_CASES), 4),
        "project_segmentation_accuracy": round(proj_correct / len(BENCHMARK_CASES), 4),
        "experience_segmentation_accuracy": round(exp_correct / len(BENCHMARK_CASES), 4),
        "skill_precision": round(precision, 4),
        "skill_recall": round(recall, 4),
        "unsupported_skill_hits": unsupported_hits,
        "avg_latency_ms": round(statistics.mean(latencies_ms), 2),
        "p50_latency_ms": round(p50, 2),
        "p95_latency_ms": round(p95, 2),
        "cache_hit_latency_ms": round(cache_ms, 2),
    }
    return report


def test_upgrade_benchmark():
    report = run_benchmark()
    assert report["schema_compliance_rate"] == 1.0
    assert report["project_segmentation_accuracy"] == 1.0
    assert report["experience_segmentation_accuracy"] == 1.0
    assert report["skill_precision"] == 1.0
    assert report["skill_recall"] == 1.0
    assert report["unsupported_skill_hits"] == 0


if __name__ == "__main__":
    rep = run_benchmark()
    print(json.dumps(rep, indent=2))
    test_upgrade_benchmark()
    print("ALL 12 BENCHMARK CASES & ASSERTIONS PASSED!")
