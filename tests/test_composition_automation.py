"""automation.* tools (Phase 8) are always registered by build_agent_runtime
-- unlike calendar/email/files, there's no "unconfigured" state. Their
AutomationRuleStore/AutomationEngine handles are unset until guardian.py
wires them post-construction (see tools/automation.py's AutomationContext
docstring) -- that's exercised in test_automation_composition.py.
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


def test_automation_tools_are_always_registered(tmp_path) -> None:
    components = build_agent_runtime(_settings(tmp_path), _FakeClient())
    try:
        registry = components.agent_runtime.registry
        for name in ("automation.create_rule", "automation.list_rules", "automation.delete_rule"):
            assert registry.get(name) is not None, name
    finally:
        components.agent_runtime.shutdown()


def test_automation_context_is_unset_until_the_caller_wires_it(tmp_path) -> None:
    components = build_agent_runtime(_settings(tmp_path), _FakeClient())
    try:
        assert components.automation_context.store is None
        assert components.automation_context.engine is None
    finally:
        components.agent_runtime.shutdown()


def test_create_rule_tool_can_reference_other_registered_tools(tmp_path) -> None:
    """CreateRuleTool is registered last specifically so every other
    action tool (reminder.*, web.search, ...) already exists in the
    registry it holds a reference to."""
    components = build_agent_runtime(_settings(tmp_path), _FakeClient())
    try:
        tool = components.agent_runtime.registry.get("automation.create_rule")
        assert tool._registry.get("reminder.create") is not None
        assert tool._registry.get("web.search") is not None
    finally:
        components.agent_runtime.shutdown()
