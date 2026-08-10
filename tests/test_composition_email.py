"""Email tools share the calendar's registration gate in
agent/composition.py (both are Google-backed, both need the same
GOOGLE_CLIENT_ID/SECRET/TOKEN_ENCRYPTION_KEY) -- NFR-003 graceful
degradation, same as test_composition_calendar.py.
"""
from __future__ import annotations

from cryptography.fernet import Fernet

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


def test_email_tools_not_registered_when_unconfigured(tmp_path) -> None:
    components = build_agent_runtime(_settings(tmp_path), _FakeClient())
    try:
        assert components.agent_runtime.registry.get("email.search") is None
        assert components.agent_runtime.registry.get("email.send") is None
    finally:
        components.agent_runtime.shutdown()


def test_email_and_calendar_tools_registered_together_when_configured(tmp_path) -> None:
    components = build_agent_runtime(
        _settings(
            tmp_path, google_client_id="cid", google_client_secret="secret",
            token_encryption_key=Fernet.generate_key().decode(),
        ),
        _FakeClient(),
    )
    try:
        registry = components.agent_runtime.registry
        for name in ("email.search", "email.read", "email.draft", "email.send"):
            assert registry.get(name) is not None, name
        for name in ("calendar.list_events", "calendar.create_event"):
            assert registry.get(name) is not None, name
    finally:
        components.agent_runtime.shutdown()


def test_calendar_and_email_share_one_token_store_and_http_client(tmp_path) -> None:
    """Not two redundant TokenStore/httpx.AsyncClient instances -- one of
    each, shared, per the composition root's own docstring."""
    components = build_agent_runtime(
        _settings(
            tmp_path, google_client_id="cid", google_client_secret="secret",
            token_encryption_key=Fernet.generate_key().decode(),
        ),
        _FakeClient(),
    )
    try:
        calendar_tool = components.agent_runtime.registry.get("calendar.list_events")
        email_tool = components.agent_runtime.registry.get("email.search")
        assert calendar_tool._provider._token_store is email_tool._provider._token_store
        assert calendar_tool._provider._client is email_tool._provider._client
    finally:
        components.agent_runtime.shutdown()
