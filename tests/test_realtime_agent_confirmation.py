"""RealtimeVoiceAgent's confirm_action/cancel_action dispatch and the
token-embedding fix in _invoke_registered_tool (without which the model
would have no way to reference a pending confirmation on the next turn).
"""
from __future__ import annotations

from vision_ai.agent.executor import ToolExecutor
from vision_ai.agent.runtime import AgentRuntime
from vision_ai.realtime_agent import RealtimeVoiceAgent
from vision_ai.security.authorization import Origin, Principal, PolicySettings
from vision_ai.tools.base import RiskLevel
from vision_ai.tools.registry import ToolRegistry

from .conftest import EchoTool


def _make_agent(agent_runtime, scopes) -> RealtimeVoiceAgent:
    agent = object.__new__(RealtimeVoiceAgent)
    agent.camera_workers = {}
    agent._agent_runtime = agent_runtime
    agent._principal = Principal(user_id="local_user", scopes=scopes, origin=Origin.USER_INTERACTIVE)
    agent._tool_name_map = {}
    return agent


def test_confirm_action_and_cancel_action_are_always_announced(audit_writer, pending_store) -> None:
    """Unlike registry tools, these aren't scope-gated -- every session can
    always confirm/cancel whatever it was just offered."""
    registry = ToolRegistry()
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings())
    runtime = AgentRuntime(executor)
    try:
        agent = _make_agent(runtime, scopes=frozenset())
        schemas = agent._tool_definitions()
        names = {schema["name"] for schema in schemas}
        assert "confirm_action" in names
        assert "cancel_action" in names
    finally:
        runtime.shutdown()


def test_pending_confirmation_result_embeds_token_for_the_model(audit_writer, pending_store) -> None:
    registry = ToolRegistry()
    registry.register(EchoTool(risk_level=RiskLevel.HIGH, permissions=("web.read",)))
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings())
    runtime = AgentRuntime(executor)
    try:
        agent = _make_agent(runtime, scopes=frozenset({"web.read"}))
        agent._tool_definitions()

        text = agent._execute_tool("test_echo", {"message": "hi"})

        assert "confirmation_token:" in text
    finally:
        runtime.shutdown()


def test_confirm_action_executes_the_pending_call(audit_writer, pending_store) -> None:
    registry = ToolRegistry()
    tool = EchoTool(risk_level=RiskLevel.HIGH, permissions=("web.read",))
    registry.register(tool)
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings())
    runtime = AgentRuntime(executor)
    try:
        agent = _make_agent(runtime, scopes=frozenset({"web.read"}))
        agent._tool_definitions()

        pending_text = agent._execute_tool("test_echo", {"message": "hi"})
        token = pending_text.split("confirmation_token: ")[1].rstrip("]")

        result_text = agent._execute_tool("confirm_action", {"token": token})

        assert tool.calls == [{"message": "hi"}]
        assert result_text == "hi"  # EchoTool's ToolResult.message
    finally:
        runtime.shutdown()


def test_cancel_action_discards_the_pending_call(audit_writer, pending_store) -> None:
    registry = ToolRegistry()
    tool = EchoTool(risk_level=RiskLevel.HIGH, permissions=("web.read",))
    registry.register(tool)
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings())
    runtime = AgentRuntime(executor)
    try:
        agent = _make_agent(runtime, scopes=frozenset({"web.read"}))
        agent._tool_definitions()

        pending_text = agent._execute_tool("test_echo", {"message": "hi"})
        token = pending_text.split("confirmation_token: ")[1].rstrip("]")

        cancel_text = agent._execute_tool("cancel_action", {"token": token})
        confirm_text = agent._execute_tool("confirm_action", {"token": token})

        assert "cancel" in cancel_text.lower()
        assert tool.calls == []
        assert confirm_text != "hi"  # the later confirm must not succeed
    finally:
        runtime.shutdown()


def test_confirm_action_with_no_agent_runtime_fails_safe() -> None:
    agent = _make_agent(None, scopes=frozenset())
    assert agent._execute_tool("confirm_action", {"token": "x"}) == "That's currently unavailable."
