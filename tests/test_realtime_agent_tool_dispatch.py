"""The generic registry-driven dispatch added in Phase 2
(RealtimeVoiceAgent._tool_definitions / _execute_tool) -- specifically the
dotted-name -> Realtime-safe-name mapping this needed, since OpenAI's
Realtime API rejects dots in function names but this codebase's tool
naming convention (SRS §5.3 / TDD Table 3) is "<category>.<verb_object>".

Constructing a full RealtimeVoiceAgent requires PortAudio and a real API
key; these tests bypass __init__ via object.__new__ and set only the
attributes the methods under test actually read, same technique as
test_web_search_characterisation.py.
"""
from __future__ import annotations

from vision_ai.agent.executor import ToolExecutor
from vision_ai.agent.runtime import AgentRuntime
from vision_ai.realtime_agent import RealtimeVoiceAgent
from vision_ai.security.authorization import Origin, Principal, PolicySettings
from vision_ai.tools.registry import ToolRegistry

from .conftest import EchoTool


def _make_agent(agent_runtime, scopes=frozenset({"web.read"})) -> RealtimeVoiceAgent:
    agent = object.__new__(RealtimeVoiceAgent)
    agent.camera_workers = {}
    agent._agent_runtime = agent_runtime
    agent._principal = Principal(user_id="local_user", scopes=scopes, origin=Origin.USER_INTERACTIVE)
    agent._tool_name_map = {}
    return agent


def test_registry_tool_names_are_mangled_for_realtime(audit_writer, pending_store) -> None:
    """Realtime function names must be [a-zA-Z0-9_-]+ -- dots break the
    Realtime API's schema validation, so 'reminder.create' must never be
    announced verbatim."""
    registry = ToolRegistry()
    registry.register(EchoTool(name="reminder.create", permissions=("reminder.write",), read_only=False))
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings())
    runtime = AgentRuntime(executor)
    try:
        agent = _make_agent(runtime, scopes=frozenset({"reminder.write"}))
        schemas = agent._tool_definitions()

        names = {schema["name"] for schema in schemas}
        assert "reminder_create" in names
        assert "reminder.create" not in names
        assert agent._tool_name_map["reminder_create"] == "reminder.create"
    finally:
        runtime.shutdown()


def test_execute_tool_resolves_mangled_name_back_to_registry_name(audit_writer, pending_store) -> None:
    registry = ToolRegistry()
    tool = EchoTool(name="reminder.create", permissions=("reminder.write",), read_only=False)
    registry.register(tool)
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings())
    runtime = AgentRuntime(executor)
    try:
        agent = _make_agent(runtime, scopes=frozenset({"reminder.write"}))
        agent._tool_definitions()  # populates agent._tool_name_map

        result_text = agent._execute_tool("reminder_create", {"message": "buy milk"})

        assert tool.calls == [{"message": "buy milk"}]
        assert result_text == "buy milk"  # EchoTool's ToolResult.message
    finally:
        runtime.shutdown()


def test_execute_tool_unknown_name_returns_friendly_string(audit_writer, pending_store) -> None:
    registry = ToolRegistry()
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings())
    runtime = AgentRuntime(executor)
    try:
        agent = _make_agent(runtime)
        agent._tool_definitions()

        assert agent._execute_tool("totally_unknown", {}) == "Unknown tool 'totally_unknown'."
    finally:
        runtime.shutdown()


def test_scope_filtering_hides_ungranted_tools_from_the_name_map(audit_writer, pending_store) -> None:
    """A tool whose permission the voice principal doesn't hold is neither
    announced nor dispatchable -- the same mechanism that keeps
    system.current_time (system.read) off the voice tool list."""
    registry = ToolRegistry()
    registry.register(EchoTool(name="email.send", permissions=("email.send",), read_only=False))
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings())
    runtime = AgentRuntime(executor)
    try:
        agent = _make_agent(runtime, scopes=frozenset({"web.read"}))  # no email.send
        schemas = agent._tool_definitions()

        assert all(schema["name"] != "email_send" for schema in schemas)
        assert "email_send" not in agent._tool_name_map
        assert agent._execute_tool("email_send", {}) == "Unknown tool 'email_send'."
    finally:
        runtime.shutdown()
