"""Proves SRS §18 item 9 / TDD §16 step 12: the worked example tool in
tools/example_time.py works end to end through the real ToolRegistry and
ToolExecutor with no changes to agent/executor.py, agent/runtime.py, or
tools/registry.py -- see docs/ADDING_A_TOOL.md.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from vision_ai.agent.executor import ToolCallRequest, ToolExecutor
from vision_ai.security.authorization import Origin, Principal, PolicySettings
from vision_ai.tools.example_time import CurrentTimeTool
from vision_ai.tools.registry import ToolRegistry


@pytest.mark.asyncio
async def test_current_time_tool_via_registry_and_executor(audit_writer, pending_store) -> None:
    registry = ToolRegistry()
    registry.register(CurrentTimeTool())
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings())
    principal = Principal(user_id="u", scopes=frozenset({"system.read"}), origin=Origin.USER_INTERACTIVE)

    before = datetime.now(timezone.utc)
    result = await executor.invoke(
        ToolCallRequest(tool_name="system.current_time", args={}, principal=principal)
    )
    after = datetime.now(timezone.utc)

    assert result.success is True
    reported = datetime.fromisoformat(result.data["iso8601"])
    assert before <= reported <= after


def test_current_time_tool_is_registered_in_the_real_composition_root(tmp_path) -> None:
    from vision_ai.agent.composition import build_agent_runtime

    class _FakeResponses:
        def create(self, **kwargs):
            raise AssertionError("not called in this test")

    class _FakeClient:
        responses = _FakeResponses()

    class _FakeSettings:
        enable_web_search = True
        openai_chat_model = "gpt-5"
        monitoring = type("M", (), {"event_log_directory": str(tmp_path / "events")})()
        google_client_id = None
        google_client_secret = None
        token_encryption_key = None
        allowed_file_roots = ()

    components = build_agent_runtime(_FakeSettings(), _FakeClient())
    try:
        assert components.agent_runtime.registry.get("system.current_time") is not None
        assert components.agent_runtime.registry.get("web.search") is not None
    finally:
        components.agent_runtime.shutdown()
