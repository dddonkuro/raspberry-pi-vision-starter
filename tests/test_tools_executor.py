from __future__ import annotations

import pytest

from vision_ai.agent.executor import ToolCallRequest, ToolExecutor
from vision_ai.security.authorization import Origin, Principal, PolicySettings
from vision_ai.tools.base import ErrorCode, RiskLevel
from vision_ai.tools.registry import ToolRegistry

from .conftest import EchoTool, FailingTool, HangingTool


def _executor(registry: ToolRegistry, audit_writer, pending_store, policy_settings=None) -> ToolExecutor:
    return ToolExecutor(registry, audit_writer, pending_store, policy_settings or PolicySettings())


@pytest.mark.asyncio
async def test_success_path(audit_writer, pending_store, interactive_principal) -> None:
    registry = ToolRegistry()
    tool = EchoTool()
    registry.register(tool)
    executor = _executor(registry, audit_writer, pending_store)

    result = await executor.invoke(
        ToolCallRequest(tool_name="test.echo", args={"message": "hi"}, principal=interactive_principal)
    )

    assert result.success is True
    assert result.data == {"echo": "hi"}
    assert tool.calls == [{"message": "hi"}]

    rows = audit_writer.query_recent()
    assert len(rows) == 1
    assert rows[0]["outcome"] == "success"
    assert rows[0]["tool_name"] == "test.echo"


@pytest.mark.asyncio
async def test_unknown_tool_returns_not_found(audit_writer, pending_store, interactive_principal) -> None:
    executor = _executor(ToolRegistry(), audit_writer, pending_store)

    result = await executor.invoke(
        ToolCallRequest(tool_name="does.not.exist", args={}, principal=interactive_principal)
    )

    assert result.success is False
    assert result.error_code is ErrorCode.NOT_FOUND
    rows = audit_writer.query_recent()
    assert rows[0]["outcome"] == "denied"


@pytest.mark.asyncio
async def test_invalid_args_never_reaches_tool(audit_writer, pending_store, interactive_principal) -> None:
    registry = ToolRegistry()
    tool = EchoTool()
    registry.register(tool)
    executor = _executor(registry, audit_writer, pending_store)

    result = await executor.invoke(
        ToolCallRequest(tool_name="test.echo", args={}, principal=interactive_principal)  # missing "message"
    )

    assert result.success is False
    assert result.error_code is ErrorCode.INVALID_ARGS
    assert tool.calls == []  # never called


@pytest.mark.asyncio
async def test_permission_denied_for_missing_scope(audit_writer, pending_store) -> None:
    registry = ToolRegistry()
    tool = EchoTool(permissions=("email.read",))
    registry.register(tool)
    executor = _executor(registry, audit_writer, pending_store)

    no_email_scope = Principal(user_id="u", scopes=frozenset({"web.read"}), origin=Origin.USER_INTERACTIVE)
    result = await executor.invoke(
        ToolCallRequest(tool_name="test.echo", args={"message": "hi"}, principal=no_email_scope)
    )

    assert result.success is False
    assert result.error_code is ErrorCode.PERMISSION_DENIED
    assert tool.calls == []
    rows = audit_writer.query_recent()
    assert rows[0]["outcome"] == "denied"


@pytest.mark.asyncio
async def test_confirm_required_suspends_with_no_side_effect(audit_writer, pending_store, interactive_principal) -> None:
    registry = ToolRegistry()
    tool = EchoTool(risk_level=RiskLevel.HIGH)
    registry.register(tool)
    executor = _executor(registry, audit_writer, pending_store)

    result = await executor.invoke(
        ToolCallRequest(tool_name="test.echo", args={"message": "hi"}, principal=interactive_principal)
    )

    assert result.success is False
    assert result.error_code is ErrorCode.PENDING_CONFIRMATION
    assert tool.calls == []  # no side effect
    rows = audit_writer.query_recent()
    assert rows[0]["outcome"] == "pending"


@pytest.mark.asyncio
async def test_timeout_returns_timeout_error(audit_writer, pending_store, interactive_principal) -> None:
    registry = ToolRegistry()
    registry.register(HangingTool())
    executor = _executor(registry, audit_writer, pending_store)

    result = await executor.invoke(
        ToolCallRequest(tool_name="test.hanging", args={"message": "hi"}, principal=interactive_principal)
    )

    assert result.success is False
    assert result.error_code is ErrorCode.TIMEOUT
    rows = audit_writer.query_recent()
    assert rows[0]["outcome"] == "timeout"


@pytest.mark.asyncio
async def test_provider_exception_becomes_tool_result(audit_writer, pending_store, interactive_principal) -> None:
    registry = ToolRegistry()
    registry.register(FailingTool())
    executor = _executor(registry, audit_writer, pending_store)

    # Must not raise -- a failing tool becomes a ToolResult, never an exception.
    result = await executor.invoke(
        ToolCallRequest(tool_name="test.failing", args={"message": "hi"}, principal=interactive_principal)
    )

    assert result.success is False
    assert result.error_code is ErrorCode.PROVIDER_ERROR
    rows = audit_writer.query_recent()
    assert rows[0]["outcome"] == "failure"


@pytest.mark.asyncio
async def test_audit_row_written_on_every_branch(audit_writer, pending_store, interactive_principal) -> None:
    """SEC-001's denial trail is only real if every outcome is audited."""
    registry = ToolRegistry()
    registry.register(EchoTool())
    registry.register(EchoTool(name="test.high", risk_level=RiskLevel.HIGH))
    registry.register(FailingTool())
    registry.register(HangingTool())
    executor = _executor(registry, audit_writer, pending_store)

    calls = [
        ("test.echo", {"message": "hi"}),
        ("test.high", {"message": "hi"}),
        ("test.failing", {"message": "hi"}),
        ("test.hanging", {"message": "hi"}),
        ("unknown.tool", {}),
        ("test.echo", {}),  # invalid args
    ]
    for name, args in calls:
        await executor.invoke(ToolCallRequest(tool_name=name, args=args, principal=interactive_principal))

    rows = audit_writer.query_recent(limit=len(calls))
    assert len(rows) == len(calls)
