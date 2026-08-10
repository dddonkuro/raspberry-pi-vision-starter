"""Reminder tools (REM-001..004) through a real ToolRegistry/ToolExecutor,
matching the pattern every other tool test in this suite follows."""
from __future__ import annotations

import asyncio
import threading
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from vision_ai.agent.executor import ToolCallRequest, ToolExecutor
from vision_ai.reminders.scheduler import ReminderScheduler
from vision_ai.reminders.store import ReminderStore
from vision_ai.security.authorization import PolicySettings
from vision_ai.tools.base import ErrorCode
from vision_ai.tools.registry import ToolRegistry
from vision_ai.tools.reminders import (
    CancelReminderTool,
    CreateReminderArgs,
    CreateReminderTool,
    ListRemindersTool,
    UpdateReminderArgs,
    UpdateReminderTool,
)


@pytest.fixture
def loop():
    lp = asyncio.new_event_loop()
    thread = threading.Thread(target=lp.run_forever, daemon=True, name="test-reminder-tools-loop")
    thread.start()
    yield lp
    lp.call_soon_threadsafe(lp.stop)
    thread.join(timeout=5)


@pytest.fixture
def reminder_env(tmp_path, loop, audit_writer, pending_store):
    store = ReminderStore(tmp_path)
    scheduler = ReminderScheduler(store, loop)
    scheduler.start()

    registry = ToolRegistry()
    registry.register(CreateReminderTool(store, scheduler))
    registry.register(ListRemindersTool(store))
    registry.register(UpdateReminderTool(store, scheduler))
    registry.register(CancelReminderTool(store, scheduler))
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings())

    yield executor, store
    scheduler.shutdown()


def _due(hours: int = 1) -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat()


# --- args validation -------------------------------------------------

def test_create_args_rejects_naive_datetime() -> None:
    with pytest.raises(ValidationError):
        CreateReminderArgs(title="x", due_ts="2026-08-14T08:30:00")  # no offset


def test_create_args_rejects_malformed_datetime() -> None:
    with pytest.raises(ValidationError):
        CreateReminderArgs(title="x", due_ts="not-a-date")


def test_create_args_accepts_offset_datetime() -> None:
    args = CreateReminderArgs(title="x", due_ts="2026-08-14T08:30:00-04:00")
    assert args.due_ts == "2026-08-14T08:30:00-04:00"


def test_update_args_requires_at_least_one_field() -> None:
    with pytest.raises(ValidationError):
        UpdateReminderArgs(id="abc")


def test_update_args_allows_title_only() -> None:
    args = UpdateReminderArgs(id="abc", title="new title")
    assert args.due_ts is None


# --- create ------------------------------------------------------------

@pytest.mark.asyncio
async def test_create_reminder_via_executor(reminder_env, interactive_principal) -> None:
    executor, store = reminder_env
    result = await executor.invoke(
        ToolCallRequest(
            tool_name="reminder.create",
            args={"title": "Water the plants", "due_ts": _due()},
            principal=interactive_principal,
        )
    )
    assert result.success is True
    assert "Water the plants" in result.message
    assert store.get(result.data["id"]) is not None


@pytest.mark.asyncio
async def test_create_reminder_requires_reminder_write_scope(reminder_env) -> None:
    from vision_ai.security.authorization import Origin, Principal

    executor, _ = reminder_env
    no_scope = Principal(user_id="u", scopes=frozenset(), origin=Origin.USER_INTERACTIVE)
    result = await executor.invoke(
        ToolCallRequest(
            tool_name="reminder.create", args={"title": "x", "due_ts": _due()}, principal=no_scope
        )
    )
    assert result.success is False
    assert result.error_code is ErrorCode.PERMISSION_DENIED


# --- list ----------------------------------------------------------------

@pytest.mark.asyncio
async def test_list_reminders_empty(reminder_env, interactive_principal) -> None:
    executor, _ = reminder_env
    result = await executor.invoke(
        ToolCallRequest(tool_name="reminder.list", args={}, principal=interactive_principal)
    )
    assert result.success is True
    assert result.data["reminders"] == []
    assert result.message == "No active reminders."


@pytest.mark.asyncio
async def test_list_reminders_after_create(reminder_env, interactive_principal) -> None:
    executor, _ = reminder_env
    await executor.invoke(
        ToolCallRequest(
            tool_name="reminder.create", args={"title": "Call mom", "due_ts": _due()},
            principal=interactive_principal,
        )
    )
    result = await executor.invoke(
        ToolCallRequest(tool_name="reminder.list", args={}, principal=interactive_principal)
    )
    assert len(result.data["reminders"]) == 1
    assert result.data["reminders"][0]["title"] == "Call mom"


# --- update ----------------------------------------------------------------

@pytest.mark.asyncio
async def test_update_reminder_title(reminder_env, interactive_principal) -> None:
    executor, store = reminder_env
    created = await executor.invoke(
        ToolCallRequest(
            tool_name="reminder.create", args={"title": "Old", "due_ts": _due()},
            principal=interactive_principal,
        )
    )
    result = await executor.invoke(
        ToolCallRequest(
            tool_name="reminder.update",
            args={"id": created.data["id"], "title": "New"},
            principal=interactive_principal,
        )
    )
    assert result.success is True
    assert store.get(created.data["id"]).title == "New"


@pytest.mark.asyncio
async def test_update_nonexistent_reminder_returns_not_found(reminder_env, interactive_principal) -> None:
    executor, _ = reminder_env
    result = await executor.invoke(
        ToolCallRequest(
            tool_name="reminder.update",
            args={"id": "does-not-exist", "title": "x"},
            principal=interactive_principal,
        )
    )
    assert result.success is False
    assert result.error_code is ErrorCode.NOT_FOUND


# --- cancel ----------------------------------------------------------------

@pytest.mark.asyncio
async def test_cancel_reminder(reminder_env, interactive_principal) -> None:
    executor, store = reminder_env
    created = await executor.invoke(
        ToolCallRequest(
            tool_name="reminder.create", args={"title": "Cancel me", "due_ts": _due()},
            principal=interactive_principal,
        )
    )
    result = await executor.invoke(
        ToolCallRequest(
            tool_name="reminder.cancel", args={"id": created.data["id"]}, principal=interactive_principal
        )
    )
    assert result.success is True
    assert store.get(created.data["id"]).state == "cancelled"


@pytest.mark.asyncio
async def test_cancel_nonexistent_reminder_returns_not_found(reminder_env, interactive_principal) -> None:
    executor, _ = reminder_env
    result = await executor.invoke(
        ToolCallRequest(
            tool_name="reminder.cancel", args={"id": "does-not-exist"}, principal=interactive_principal
        )
    )
    assert result.success is False
    assert result.error_code is ErrorCode.NOT_FOUND
