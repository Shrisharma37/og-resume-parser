"""
Regression tests for backend-only OpenAI API configuration, secret redaction,
safe fallback telemetry, and removal of frontend API key inputs.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from unittest.mock import patch

from dotenv import load_dotenv
from streamlit.testing.v1 import AppTest

from src.ai.openai_repair_client import OpenAIRepairClient, sanitize_secret_text
from src.ai.repair_planner import RepairRequest, RepairTarget
from src.orchestrator import ProcessingMode, ResumeParserOrchestrator


def test_dotenv_loads_without_overriding_host_environment(tmp_path, monkeypatch):
    """Local .env supplies OPENAI_API_KEY in dev while host env (e.g. Render) takes precedence."""
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text("OPENAI_API_KEY=sk-local-dotenv-test-key-12345\n", encoding="utf-8")

    # Local dev: OS env unset -> .env populates OPENAI_API_KEY
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    load_dotenv(dotenv_file, override=False)
    assert os.getenv("OPENAI_API_KEY") == "sk-local-dotenv-test-key-12345"

    # Production (Render): host OS env already set -> .env does NOT override it
    monkeypatch.setenv("OPENAI_API_KEY", "sk-render-prod-key-67890")
    load_dotenv(dotenv_file, override=False)
    assert os.getenv("OPENAI_API_KEY") == "sk-render-prod-key-67890"


def test_missing_or_blank_key_falls_back_cleanly_to_local_fast(monkeypatch):
    """Blank or missing OPENAI_API_KEY falls back deterministically without error or false AI status."""
    monkeypatch.setenv("OPENAI_API_KEY", "   \t\n ")
    orch = ResumeParserOrchestrator(default_mode=ProcessingMode.HYBRID_ACCURATE)

    status = orch.get_ai_config_status()
    assert status == {
        "ai_configured": False,
        "repair_client_ready": False,
        "llm_parser_ready": False,
        "effective_mode": "local_fast",
        "fallback_mode": "local_fast",
        "config_source": "backend_env",
    }

    sample_resume = (
        b"Jane Doe\n"
        b"jane.doe@example.com\n"
        b"SUMMARY\nBackend engineer.\n"
        b"EXPERIENCE\nIntern at Acme Corp\n"
        b"SKILLS\nPython, FastAPI\n"
    )
    output, metrics = orch.parse(sample_resume, "jane_doe.txt", mode=ProcessingMode.HYBRID_ACCURATE)

    assert metrics["mode"] == "hybrid_accurate"
    assert metrics["effective_mode"] == "local_fast"
    assert metrics["ai_configured"] is False
    assert metrics["ai_invoked"] is False
    assert metrics["ai_fallback_reason"] == "openai_api_key_not_configured"
    assert output.metadata.ai_called_for_projects_or_experience is False
    assert output.metadata.ai_used is False

    structured = metrics["structured_response"]
    assert structured["ai_status"] == {
        "ai_configured": False,
        "effective_mode": "local_fast",
        "ai_invoked": False,
        "ai_fallback_reason": "openai_api_key_not_configured",
    }


def test_configured_key_never_leaks_in_status_repr_or_outputs(monkeypatch):
    """Configured backend key enables AI status cleanly and never leaks into any serialized payload."""
    secret_key = "sk-proj-TestSecretKey9876543210"
    monkeypatch.setenv("OPENAI_API_KEY", f"  {secret_key}  ")

    class _DummyOpenAIClient:
        pass

    with (
        patch("src.ai.openai_repair_client.OpenAI", return_value=_DummyOpenAIClient()),
        patch("src.parsers.llm_parser.OpenAI", return_value=_DummyOpenAIClient()),
    ):
        orch = ResumeParserOrchestrator()

    status = orch.get_ai_config_status()
    assert status["ai_configured"] is True
    assert status["repair_client_ready"] is True
    assert status["llm_parser_ready"] is True
    assert status["effective_mode"] == "hybrid_accurate"

    # Repr and status must never contain the secret key
    assert secret_key not in json.dumps(status)
    assert secret_key not in repr(orch)
    assert secret_key not in repr(orch.repair_client)
    assert secret_key not in repr(orch.llm_parser)

    sample_resume = b"Alice Smith\nalice@example.com\nSKILLS\nPython, Docker\n"
    output, metrics = orch.parse(sample_resume, "alice.txt", mode=ProcessingMode.LOCAL_FAST)
    normalized = orch.parse_normalized(sample_resume, "alice.txt", mode=ProcessingMode.LOCAL_FAST)

    for serialized in (
        output.model_dump_json(),
        json.dumps(metrics),
        json.dumps(normalized),
    ):
        assert secret_key not in serialized


def test_error_sanitization_redacts_api_keys_and_bearer_tokens(caplog):
    """SDK exception text containing sk-... keys or bearer tokens is scrubbed in logs and responses."""
    secret_key = "sk-testsecretkey1234567890"
    bearer_tok = "tok-bearer-secret-abcdef"

    class _AuthFailingCompletions:
        @staticmethod
        def create(**kwargs):
            raise RuntimeError(
                f"401 Incorrect API key provided: {secret_key}; "
                f"Authorization: Bearer {bearer_tok}; OPENAI_API_KEY={secret_key}"
            )

    class _AuthFailingChat:
        completions = _AuthFailingCompletions()

    class _AuthFailingClient:
        chat = _AuthFailingChat()

    repair_client = OpenAIRepairClient(api_key=secret_key, client=_AuthFailingClient())
    req = RepairRequest(
        targets=[
            RepairTarget(
                entity_type="experience",
                entity_index=0,
                fields=["company"],
                reason="missing",
            )
        ],
        source_context="Software Engineer Intern",
    )

    with caplog.at_level(logging.WARNING):
        resp = repair_client.repair(req)

    dumped = json.dumps(resp.model_dump())
    assert secret_key not in dumped
    assert bearer_tok not in dumped
    assert secret_key not in caplog.text
    assert bearer_tok not in caplog.text
    assert "[REDACTED_API_KEY]" in resp.unresolved[0].reason
    assert sanitize_secret_text("Bearer my-secret-token-value") == "Bearer [REDACTED]"


def test_streamlit_frontend_has_no_openai_key_prompt_and_renders_without_key(monkeypatch):
    """Frontend never asks users for OpenAI keys, reads/sets OPENAI_API_KEY, or errors when key is absent."""
    ui_source = Path("ui/streamlit_app.py").read_text(encoding="utf-8")

    forbidden_snippets = (
        "Enter OpenAI API Key",
        "Add API Key for OpenAI",
        "OpenAI API Configuration",
        'os.environ["OPENAI_API_KEY"]',
        'os.getenv("OPENAI_API_KEY")',
        "OPENAI_API_KEY",
    )
    for snippet in forbidden_snippets:
        assert snippet not in ui_source, f"Forbidden frontend API key reference found: {snippet!r}"

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("MONGO_URI", "")

    ui_path = Path(__file__).resolve().parent.parent / "ui" / "streamlit_app.py"
    with (
        patch("dotenv.load_dotenv"),
        patch("src.database.MongoDBClient.ping", return_value=False),
    ):
        app = AppTest.from_file(ui_path).run(timeout=15)
    assert not app.exception
    assert len(app.text_input) == 0
    assert any("Local Fast" in cap.value for cap in app.caption)


def test_streamlit_json_display_strips_metadata_without_mutating_source():
    """User-facing JSON preview/download omits internal metadata while keeping original dict intact."""
    import ast

    ui_source = Path("ui/streamlit_app.py").read_text(encoding="utf-8")
    tree = ast.parse(ui_source)
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_without_metadata"
    )
    ns = {}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "<ui_helper>", "exec"), ns)

    sample = {"profile": {"full_name": "Jane"}, "experience": [], "metadata": {"file_hash": "abc"}}
    cleaned = ns["_without_metadata"](sample)
    assert "metadata" not in cleaned
    assert cleaned["profile"] == {"full_name": "Jane"}
    assert "metadata" in sample  # Original session_state dict preserved for MongoDB upload
    assert "st.json(to_target_resume_json(r))" in ui_source
    assert "display_data = to_target_resume_json(data)" in ui_source
