"""PendingActionStore lifecycle (TDD §6.2 Figure 3) + ToolExecutor.redeem/
decline -- the confirmation flow built in Phase 3 (see IMPLEMENTATION_PLAN.md
Phase 3 for why this wasn't deferred to "Phase 4" as the TDD's phase table
suggested).
"""
from __future__ import annotations

import time

import pytest

from vision_ai.agent.executor import ToolCallRequest, ToolExecutor
from vision_ai.security.authorization import Origin, Principal, PolicySettings
from vision_ai.security.confirmation import PendingActionStore, PendingState
from vision_ai.tools.base import ErrorCode, RiskLevel
from vision_ai.tools.registry import ToolRegistry

from .conftest import EchoTool


def _principal(user_id: str = "local_user") -> Principal:
    return Principal(user_id=user_id, scopes=frozenset({"web.read"}), origin=Origin.USER_INTERACTIVE)


# --- PendingActionStore, in isolation ---------------------------------

def test_create_and_get(tmp_path) -> None:
    store = PendingActionStore(tmp_path)
    pending = store.create(
        tool_name="test.echo", args={"message": "hi"}, principal=_principal(),
        strong=False, ttl_s=60,
    )
    fetched = store.get(pending.id)
    assert fetched == pending
    assert fetched.state == PendingState.PENDING.value


def test_redeem_transitions_to_executing(tmp_path) -> None:
    store = PendingActionStore(tmp_path)
    pending = store.create(
        tool_name="test.echo", args={}, principal=_principal(), strong=False, ttl_s=60
    )
    redeemed = store.redeem(pending.id)
    assert redeemed.state == PendingState.EXECUTING.value


def test_redeem_twice_only_succeeds_once(tmp_path) -> None:
    """The atomicity that prevents a double-execute if redeem is somehow
    called twice for the same token (e.g. a duplicate confirm_action call)."""
    store = PendingActionStore(tmp_path)
    pending = store.create(
        tool_name="test.echo", args={}, principal=_principal(), strong=False, ttl_s=60
    )
    first = store.redeem(pending.id)
    second = store.redeem(pending.id)
    assert first is not None
    assert second is None


def test_mark_done_after_redeem(tmp_path) -> None:
    store = PendingActionStore(tmp_path)
    pending = store.create(
        tool_name="test.echo", args={}, principal=_principal(), strong=False, ttl_s=60
    )
    store.redeem(pending.id)
    store.mark_done(pending.id)
    assert store.get(pending.id).state == PendingState.DONE.value


def test_decline_transitions_to_cancelled(tmp_path) -> None:
    store = PendingActionStore(tmp_path)
    pending = store.create(
        tool_name="test.echo", args={}, principal=_principal(), strong=False, ttl_s=60
    )
    declined = store.decline(pending.id)
    assert declined.state == PendingState.CANCELLED.value


def test_decline_after_redeem_fails(tmp_path) -> None:
    store = PendingActionStore(tmp_path)
    pending = store.create(
        tool_name="test.echo", args={}, principal=_principal(), strong=False, ttl_s=60
    )
    store.redeem(pending.id)
    assert store.decline(pending.id) is None


def test_expired_token_cannot_be_redeemed(tmp_path) -> None:
    store = PendingActionStore(tmp_path)
    pending = store.create(
        tool_name="test.echo", args={}, principal=_principal(), strong=False, ttl_s=0.05
    )
    time.sleep(0.15)
    assert store.redeem(pending.id) is None
    assert store.get(pending.id).state == PendingState.EXPIRED.value


def test_unknown_token_returns_none(tmp_path) -> None:
    store = PendingActionStore(tmp_path)
    assert store.redeem("does-not-exist") is None
    assert store.decline("does-not-exist") is None


# --- ToolExecutor.invoke() CONFIRM branch + redeem()/decline() ---------

@pytest.fixture
def confirm_env(audit_writer, pending_store):
    registry = ToolRegistry()
    tool = EchoTool(risk_level=RiskLevel.HIGH)  # always resolves to CONFIRM
    registry.register(tool)
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings())
    return executor, tool, pending_store


@pytest.mark.asyncio
async def test_confirm_returns_token_and_summary(confirm_env, interactive_principal) -> None:
    executor, tool, _ = confirm_env
    result = await executor.invoke(
        ToolCallRequest(tool_name="test.echo", args={"message": "hi"}, principal=interactive_principal)
    )
    assert result.success is False
    assert result.error_code is ErrorCode.PENDING_CONFIRMATION
    assert "token" in result.metadata
    assert result.message  # confirmation_summary(), not a static "not available yet" string
    assert tool.calls == []


@pytest.mark.asyncio
async def test_redeem_executes_the_stored_args_verbatim(confirm_env, interactive_principal) -> None:
    """TDD §6.2: 'the stored arguments execute, not a re-derived set.'"""
    executor, tool, _ = confirm_env
    pending_result = await executor.invoke(
        ToolCallRequest(tool_name="test.echo", args={"message": "original"}, principal=interactive_principal)
    )
    token = pending_result.metadata["token"]

    result = await executor.redeem(token, interactive_principal)

    assert result.success is True
    assert tool.calls == [{"message": "original"}]


@pytest.mark.asyncio
async def test_redeem_same_token_twice_only_executes_once(confirm_env, interactive_principal) -> None:
    executor, tool, _ = confirm_env
    pending_result = await executor.invoke(
        ToolCallRequest(tool_name="test.echo", args={"message": "hi"}, principal=interactive_principal)
    )
    token = pending_result.metadata["token"]

    first = await executor.redeem(token, interactive_principal)
    second = await executor.redeem(token, interactive_principal)

    assert first.success is True
    assert second.success is False
    assert second.error_code is ErrorCode.CONFIRMATION_NOT_FOUND
    assert tool.calls == [{"message": "hi"}]  # only one real execution


@pytest.mark.asyncio
async def test_redeem_wrong_principal_is_rejected(confirm_env, interactive_principal) -> None:
    executor, tool, _ = confirm_env
    pending_result = await executor.invoke(
        ToolCallRequest(tool_name="test.echo", args={"message": "hi"}, principal=interactive_principal)
    )
    token = pending_result.metadata["token"]

    other_principal = _principal(user_id="someone_else")
    result = await executor.redeem(token, other_principal)

    assert result.success is False
    assert result.error_code is ErrorCode.CONFIRMATION_NOT_FOUND
    assert tool.calls == []


@pytest.mark.asyncio
async def test_decline_never_executes(confirm_env, interactive_principal) -> None:
    executor, tool, _ = confirm_env
    pending_result = await executor.invoke(
        ToolCallRequest(tool_name="test.echo", args={"message": "hi"}, principal=interactive_principal)
    )
    token = pending_result.metadata["token"]

    result = await executor.decline(token, interactive_principal)

    assert result.success is True
    assert tool.calls == []

    # And it can no longer be redeemed after being declined.
    redeemed = await executor.redeem(token, interactive_principal)
    assert redeemed.success is False


@pytest.mark.asyncio
async def test_redeem_unknown_token(confirm_env, interactive_principal) -> None:
    executor, _, _ = confirm_env
    result = await executor.redeem("not-a-real-token", interactive_principal)
    assert result.success is False
    assert result.error_code is ErrorCode.CONFIRMATION_NOT_FOUND


@pytest.mark.asyncio
async def test_redeem_expired_token_reports_expired_not_not_found(confirm_env, interactive_principal) -> None:
    executor, tool, store = confirm_env
    pending_result = await executor.invoke(
        ToolCallRequest(tool_name="test.echo", args={"message": "hi"}, principal=interactive_principal)
    )
    token = pending_result.metadata["token"]

    # Force it into the past directly via the store's connection rather
    # than waiting out a real TTL.
    conn = store._connection()
    conn.execute("UPDATE pending_action SET expires_ts = '2000-01-01T00:00:00+00:00' WHERE id = ?", (token,))
    conn.commit()

    result = await executor.redeem(token, interactive_principal)
    assert result.success is False
    assert result.error_code is ErrorCode.CONFIRMATION_EXPIRED


@pytest.mark.asyncio
async def test_confirm_audit_trail_has_pending_then_success_rows(confirm_env, interactive_principal, audit_writer) -> None:
    executor, tool, _ = confirm_env
    pending_result = await executor.invoke(
        ToolCallRequest(tool_name="test.echo", args={"message": "hi"}, principal=interactive_principal)
    )
    await executor.redeem(pending_result.metadata["token"], interactive_principal)

    rows = audit_writer.query_recent(limit=10)
    outcomes = [row["outcome"] for row in rows]
    assert "pending" in outcomes
    assert "success" in outcomes
