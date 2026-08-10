"""ToolExecutor's max_result_chars backstop (TDD §15 tools.max_result_chars,
implemented in Phase 5 -- see executor.py's module docstring for why it
sat unimplemented through Phases 1-4). Only ``result.message`` is capped,
since that's the only field that reaches the model
(RealtimeVoiceAgent._invoke_registered_tool sends `message`, never `data`).
"""
from __future__ import annotations

import pytest

from vision_ai.agent.executor import ToolCallRequest, ToolExecutor
from vision_ai.security.authorization import PolicySettings
from vision_ai.tools.base import AssistantTool, RiskLevel, ToolArgs, ToolMetadata, ToolResult
from vision_ai.tools.registry import ToolRegistry


class BigMessageArgs(ToolArgs):
    pass


class BigMessageTool(AssistantTool):
    args_model = BigMessageArgs

    def __init__(self, size: int) -> None:
        self._size = size
        self.metadata = ToolMetadata(
            name="test.big_message", description="d", category="test",
            read_only=True, requires_confirmation=False,
            permissions=("web.read",), risk_level=RiskLevel.LOW,
        )

    async def execute(self) -> ToolResult:
        return ToolResult(success=True, message="x" * self._size)


@pytest.mark.asyncio
async def test_message_under_cap_is_unchanged(audit_writer, pending_store, interactive_principal) -> None:
    registry = ToolRegistry()
    registry.register(BigMessageTool(size=100))
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings(), max_result_chars=8000)

    result = await executor.invoke(
        ToolCallRequest(tool_name="test.big_message", args={}, principal=interactive_principal)
    )
    assert len(result.message) == 100
    assert result.metadata.get("truncated") is not True


@pytest.mark.asyncio
async def test_message_over_cap_is_truncated(audit_writer, pending_store, interactive_principal) -> None:
    registry = ToolRegistry()
    registry.register(BigMessageTool(size=20_000))
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings(), max_result_chars=100)

    result = await executor.invoke(
        ToolCallRequest(tool_name="test.big_message", args={}, principal=interactive_principal)
    )
    assert len(result.message) <= 100 + len("\n\n[truncated to 100 characters]")
    assert result.message.startswith("x" * 100)
    assert result.metadata["truncated"] is True


@pytest.mark.asyncio
async def test_default_cap_is_8000(audit_writer, pending_store, interactive_principal) -> None:
    registry = ToolRegistry()
    registry.register(BigMessageTool(size=8500))
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings())  # default cap

    result = await executor.invoke(
        ToolCallRequest(tool_name="test.big_message", args={}, principal=interactive_principal)
    )
    assert result.metadata["truncated"] is True
    assert len(result.message) < 8500
