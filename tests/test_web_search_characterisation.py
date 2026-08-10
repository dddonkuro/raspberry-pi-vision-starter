"""Regression baseline for WEB-001 (TEST-002): the migrated
``RealtimeVoiceAgent._web_search`` must return the same observable strings
to the Realtime session as the pre-migration implementation did, for the
same underlying outcomes.

The pre-migration method (now replaced) was:

    def _web_search(self, query: str) -> str:
        if not self.settings.enable_web_search:
            return "Web search is disabled."
        try:
            response = self._client.responses.create(
                model=self.settings.openai_chat_model,
                input=query,
                tools=[{"type": "web_search"}],
            )
            return response.output_text or "No results found."
        except Exception as exc:
            LOGGER.warning("Web search failed: %s", exc)
            return "Web search failed."

Construction of a full ``RealtimeVoiceAgent`` requires PortAudio and a real
API key (``__init__`` raises without them), neither of which should gate a
unit test -- so these tests bypass ``__init__`` via ``object.__new__`` and
set only the attributes ``_web_search`` actually reads, isolating exactly
the behavior being characterised.
"""
from __future__ import annotations

from typing import Any

import pytest

from vision_ai.realtime_agent import RealtimeVoiceAgent
from vision_ai.security.authorization import Origin, Principal
from vision_ai.tools.base import ToolResult


def _make_agent(agent_runtime: Any) -> RealtimeVoiceAgent:
    agent = object.__new__(RealtimeVoiceAgent)
    agent._agent_runtime = agent_runtime
    agent._principal = Principal(
        user_id="local_user", scopes=frozenset({"web.read"}), origin=Origin.USER_INTERACTIVE
    )
    return agent


class _StubRuntime:
    def __init__(self, result: ToolResult) -> None:
        self._result = result
        self.calls: list[tuple[str, dict, Principal]] = []

    def invoke_sync(self, tool_name: str, args: dict, principal: Principal, timeout: float = 30.0) -> ToolResult:
        self.calls.append((tool_name, args, principal))
        return self._result


def test_successful_search_matches_old_output_text_behavior() -> None:
    runtime = _StubRuntime(ToolResult(success=True, data={"answer": "42"}, message="42"))
    agent = _make_agent(runtime)

    assert agent._web_search("the answer to everything") == "42"
    assert runtime.calls == [
        ("web.search", {"query": "the answer to everything"}, agent._principal)
    ]


def test_no_results_matches_old_fallback_string() -> None:
    # Old code: `response.output_text or "No results found."`
    runtime = _StubRuntime(ToolResult(success=True, data={"answer": "No results found."}, message="No results found."))
    agent = _make_agent(runtime)

    assert agent._web_search("something obscure") == "No results found."


def test_disabled_matches_old_disabled_string() -> None:
    # Old code: `if not self.settings.enable_web_search: return "Web search is disabled."`
    runtime = _StubRuntime(ToolResult(success=False, message="Web search is disabled."))
    agent = _make_agent(runtime)

    assert agent._web_search("anything") == "Web search is disabled."


def test_failure_matches_old_generic_failure_string() -> None:
    # Old code: `except Exception: return "Web search failed."`
    runtime = _StubRuntime(ToolResult(success=False, message="Web search failed.", error="network exploded"))
    agent = _make_agent(runtime)

    assert agent._web_search("anything") == "Web search failed."


def test_missing_runtime_fails_safe_instead_of_raising() -> None:
    """Not a pre-migration behavior (the old code always had a client) --
    but the new bridge must degrade gracefully, not raise, if
    RealtimeVoiceAgent was ever constructed without an agent_runtime. The
    exact wording is the generic _invoke_registered_tool fallback (shared
    by every registry tool, not web-search-specific), not the old
    web-search-only message."""
    agent = _make_agent(None)
    assert agent._web_search("anything") == "That's currently unavailable."
