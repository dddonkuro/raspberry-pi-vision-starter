"""Calendar tools are registered conditionally in agent/composition.py --
NFR-003: an unconfigured or misconfigured optional capability must degrade
gracefully, never crash the assistant runtime.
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


def test_calendar_tools_not_registered_when_unconfigured(tmp_path) -> None:
    components = build_agent_runtime(_settings(tmp_path), _FakeClient())
    try:
        assert components.agent_runtime.registry.get("calendar.list_events") is None
        assert components.agent_runtime.registry.get("calendar.create_event") is None
    finally:
        components.agent_runtime.shutdown()


def test_calendar_tools_not_registered_with_partial_config(tmp_path) -> None:
    components = build_agent_runtime(
        _settings(tmp_path, google_client_id="cid", google_client_secret=None), _FakeClient()
    )
    try:
        assert components.agent_runtime.registry.get("calendar.list_events") is None
    finally:
        components.agent_runtime.shutdown()


def test_calendar_tools_registered_when_fully_configured(tmp_path) -> None:
    components = build_agent_runtime(
        _settings(
            tmp_path, google_client_id="cid", google_client_secret="secret",
            token_encryption_key=Fernet.generate_key().decode(),
        ),
        _FakeClient(),
    )
    try:
        registry = components.agent_runtime.registry
        for name in (
            "calendar.list_events", "calendar.find_events", "calendar.check_availability",
            "calendar.create_event", "calendar.update_event", "calendar.cancel_event",
        ):
            assert registry.get(name) is not None, name
    finally:
        components.agent_runtime.shutdown()


def test_invalid_encryption_key_degrades_gracefully_instead_of_crashing(tmp_path) -> None:
    components = build_agent_runtime(
        _settings(
            tmp_path, google_client_id="cid", google_client_secret="secret",
            token_encryption_key="not-a-valid-fernet-key",
        ),
        _FakeClient(),
    )
    try:
        assert components.agent_runtime.registry.get("calendar.list_events") is None
        # And everything else built fine despite the bad calendar config.
        assert components.agent_runtime.registry.get("web.search") is not None
    finally:
        components.agent_runtime.shutdown()
