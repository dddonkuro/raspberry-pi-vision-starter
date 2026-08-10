"""File/document tools are registered only when FILE_ALLOWED_ROOTS is
configured -- SEC-007 deny-by-default, and NFR-003 graceful degradation
otherwise, same pattern as calendar/email (test_composition_calendar.py,
test_composition_email.py).
"""
from __future__ import annotations

from vision_ai.agent.composition import build_agent_runtime


class _FakeResponses:
    def create(self, **kwargs):
        raise AssertionError("not called in this test")


class _FakeClient:
    responses = _FakeResponses()


def _settings(tmp_path, **overrides):
    defaults = dict(
        enable_web_search=True,
        openai_chat_model="gpt-5",
        monitoring=type("M", (), {"event_log_directory": str(tmp_path / "events")})(),
        google_client_id=None,
        google_client_secret=None,
        token_encryption_key=None,
        allowed_file_roots=(),
    )
    defaults.update(overrides)
    return type("S", (), defaults)()


def test_file_tools_not_registered_when_unconfigured(tmp_path) -> None:
    components = build_agent_runtime(_settings(tmp_path), _FakeClient())
    try:
        assert components.agent_runtime.registry.get("files.read") is None
        assert components.agent_runtime.registry.get("documents.create_word") is None
    finally:
        components.agent_runtime.shutdown()


def test_file_tools_registered_when_configured(tmp_path) -> None:
    docs_dir = tmp_path / "documents"
    docs_dir.mkdir()
    components = build_agent_runtime(
        _settings(tmp_path, allowed_file_roots=(str(docs_dir),)), _FakeClient()
    )
    try:
        registry = components.agent_runtime.registry
        for name in (
            "files.list", "files.read",
            "documents.create_word", "documents.create_powerpoint", "documents.create_pdf",
        ):
            assert registry.get(name) is not None, name
    finally:
        components.agent_runtime.shutdown()


def test_file_tools_independent_of_google_tools(tmp_path) -> None:
    """File tools work even with no Google config at all -- a separate
    gate from calendar/email (test_composition_email.py's converse case)."""
    docs_dir = tmp_path / "documents"
    docs_dir.mkdir()
    components = build_agent_runtime(
        _settings(tmp_path, allowed_file_roots=(str(docs_dir),)), _FakeClient()
    )
    try:
        registry = components.agent_runtime.registry
        assert registry.get("files.read") is not None
        assert registry.get("calendar.list_events") is None
        assert registry.get("email.search") is None
    finally:
        components.agent_runtime.shutdown()
