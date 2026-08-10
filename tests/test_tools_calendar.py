"""Calendar tools (CAL-001..007) through a real ToolRegistry/ToolExecutor,
using a fake CalendarProvider (duck-typed to the protocol) rather than
mocking HTTP -- the provider boundary itself is covered by
test_google_calendar_provider.py.

Read tools (list/find/check_availability) resolve straight to ALLOW.
Write tools (create/update/cancel) resolve to CONFIRM (MEDIUM risk,
requires_confirmation=True per SRS §10.2) -- so their tests go through the
full invoke() -> redeem() flow.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from vision_ai.agent.executor import ToolCallRequest, ToolExecutor
from vision_ai.integrations.calendar_provider import BusyBlock, CalendarEvent, EventDraft, EventPatch, TimeWindow
from vision_ai.security.authorization import PolicySettings
from vision_ai.tools.base import ErrorCode
from vision_ai.tools.calendar import (
    CancelEventTool,
    CheckAvailabilityTool,
    CreateEventTool,
    FindEventsTool,
    ListEventsTool,
    UpdateEventTool,
)
from vision_ai.tools.registry import ToolRegistry


class FakeCalendarProvider:
    def __init__(self) -> None:
        self.events: dict[str, CalendarEvent] = {
            "evt1": CalendarEvent(
                id="evt1", title="Dentist",
                start=datetime(2026, 8, 10, 9, 0, tzinfo=timezone.utc),
                end=datetime(2026, 8, 10, 9, 30, tzinfo=timezone.utc),
            )
        }
        self.busy = [BusyBlock(
            start=datetime(2026, 8, 10, 9, 0, tzinfo=timezone.utc),
            end=datetime(2026, 8, 10, 9, 30, tzinfo=timezone.utc),
        )]
        self.created_drafts: list[EventDraft] = []
        self.updates: list[tuple[str, EventPatch]] = []
        self.cancelled: list[str] = []

    async def list_events(self, window: TimeWindow) -> list[CalendarEvent]:
        return list(self.events.values())

    async def find_events(self, query: str, window: TimeWindow) -> list[CalendarEvent]:
        return [e for e in self.events.values() if query.lower() in e.title.lower()]

    async def free_busy(self, window: TimeWindow) -> list[BusyBlock]:
        return self.busy

    async def create_event(self, draft: EventDraft) -> CalendarEvent:
        self.created_drafts.append(draft)
        event = CalendarEvent(id="new-evt", title=draft.title, start=draft.start, end=draft.end)
        self.events[event.id] = event
        return event

    async def update_event(self, event_id: str, patch: EventPatch) -> CalendarEvent | None:
        self.updates.append((event_id, patch))
        if event_id not in self.events:
            return None
        current = self.events[event_id]
        updated = CalendarEvent(
            id=current.id,
            title=patch.title if patch.title is not None else current.title,
            start=patch.start if patch.start is not None else current.start,
            end=patch.end if patch.end is not None else current.end,
        )
        self.events[event_id] = updated
        return updated

    async def cancel_event(self, event_id: str) -> bool:
        self.cancelled.append(event_id)
        return self.events.pop(event_id, None) is not None


def _window_args() -> dict:
    start = datetime.now(timezone.utc)
    end = start + timedelta(days=7)
    return {"start": start.isoformat(), "end": end.isoformat()}


@pytest.fixture
def calendar_env(audit_writer, pending_store):
    provider = FakeCalendarProvider()
    registry = ToolRegistry()
    registry.register(ListEventsTool(provider))
    registry.register(FindEventsTool(provider))
    registry.register(CheckAvailabilityTool(provider))
    registry.register(CreateEventTool(provider))
    registry.register(UpdateEventTool(provider))
    registry.register(CancelEventTool(provider))
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings())
    return executor, provider


# --- reads: straight to ALLOW ----------------------------------------------

@pytest.mark.asyncio
async def test_list_events_allows_without_confirmation(calendar_env, interactive_principal) -> None:
    executor, _ = calendar_env
    result = await executor.invoke(
        ToolCallRequest(tool_name="calendar.list_events", args=_window_args(), principal=interactive_principal)
    )
    assert result.success is True
    assert result.data["events"][0]["title"] == "Dentist"


@pytest.mark.asyncio
async def test_find_events(calendar_env, interactive_principal) -> None:
    executor, _ = calendar_env
    result = await executor.invoke(
        ToolCallRequest(
            tool_name="calendar.find_events",
            args={"query": "dentist", **_window_args()},
            principal=interactive_principal,
        )
    )
    assert result.success is True
    assert len(result.data["events"]) == 1


@pytest.mark.asyncio
async def test_find_events_no_match(calendar_env, interactive_principal) -> None:
    executor, _ = calendar_env
    result = await executor.invoke(
        ToolCallRequest(
            tool_name="calendar.find_events",
            args={"query": "nonexistent", **_window_args()},
            principal=interactive_principal,
        )
    )
    assert result.success is True
    assert result.data["events"] == []


@pytest.mark.asyncio
async def test_check_availability_reports_busy_block(calendar_env, interactive_principal) -> None:
    executor, _ = calendar_env
    result = await executor.invoke(
        ToolCallRequest(
            tool_name="calendar.check_availability", args=_window_args(), principal=interactive_principal
        )
    )
    assert result.success is True
    assert len(result.data["busy"]) == 1


@pytest.mark.asyncio
async def test_calendar_read_requires_calendar_read_scope(calendar_env) -> None:
    from vision_ai.security.authorization import Origin, Principal

    executor, _ = calendar_env
    no_scope = Principal(user_id="u", scopes=frozenset(), origin=Origin.USER_INTERACTIVE)
    result = await executor.invoke(
        ToolCallRequest(tool_name="calendar.list_events", args=_window_args(), principal=no_scope)
    )
    assert result.success is False
    assert result.error_code is ErrorCode.PERMISSION_DENIED


# --- writes: CONFIRM -> redeem ---------------------------------------------

@pytest.mark.asyncio
async def test_create_event_requires_confirmation(calendar_env, interactive_principal) -> None:
    executor, provider = calendar_env
    args = {
        "title": "Team sync", "start": "2026-08-10T15:00:00-04:00", "end": "2026-08-10T15:30:00-04:00",
    }
    result = await executor.invoke(
        ToolCallRequest(tool_name="calendar.create_event", args=args, principal=interactive_principal)
    )
    assert result.success is False
    assert result.error_code is ErrorCode.PENDING_CONFIRMATION
    assert "Team sync" in result.message  # real summary, not a generic fallback
    assert provider.created_drafts == []  # no side effect yet


@pytest.mark.asyncio
async def test_create_event_after_confirmation(calendar_env, interactive_principal) -> None:
    executor, provider = calendar_env
    args = {
        "title": "Team sync", "start": "2026-08-10T15:00:00-04:00", "end": "2026-08-10T15:30:00-04:00",
    }
    pending = await executor.invoke(
        ToolCallRequest(tool_name="calendar.create_event", args=args, principal=interactive_principal)
    )
    result = await executor.redeem(pending.metadata["token"], interactive_principal)

    assert result.success is True
    assert len(provider.created_drafts) == 1
    assert provider.created_drafts[0].title == "Team sync"


@pytest.mark.asyncio
async def test_create_event_declined_never_creates(calendar_env, interactive_principal) -> None:
    executor, provider = calendar_env
    args = {
        "title": "Team sync", "start": "2026-08-10T15:00:00-04:00", "end": "2026-08-10T15:30:00-04:00",
    }
    pending = await executor.invoke(
        ToolCallRequest(tool_name="calendar.create_event", args=args, principal=interactive_principal)
    )
    await executor.decline(pending.metadata["token"], interactive_principal)

    assert provider.created_drafts == []


@pytest.mark.asyncio
async def test_update_event_after_confirmation(calendar_env, interactive_principal) -> None:
    executor, provider = calendar_env
    pending = await executor.invoke(
        ToolCallRequest(
            tool_name="calendar.update_event",
            args={"event_id": "evt1", "title": "Dentist (rescheduled)"},
            principal=interactive_principal,
        )
    )
    assert pending.error_code is ErrorCode.PENDING_CONFIRMATION

    result = await executor.redeem(pending.metadata["token"], interactive_principal)
    assert result.success is True
    assert provider.events["evt1"].title == "Dentist (rescheduled)"


@pytest.mark.asyncio
async def test_update_event_not_found(calendar_env, interactive_principal) -> None:
    executor, _ = calendar_env
    pending = await executor.invoke(
        ToolCallRequest(
            tool_name="calendar.update_event",
            args={"event_id": "missing", "title": "x"},
            principal=interactive_principal,
        )
    )
    result = await executor.redeem(pending.metadata["token"], interactive_principal)
    assert result.success is False
    assert result.error_code is ErrorCode.NOT_FOUND


@pytest.mark.asyncio
async def test_cancel_event_after_confirmation(calendar_env, interactive_principal) -> None:
    executor, provider = calendar_env
    pending = await executor.invoke(
        ToolCallRequest(
            tool_name="calendar.cancel_event", args={"event_id": "evt1"}, principal=interactive_principal
        )
    )
    assert pending.error_code is ErrorCode.PENDING_CONFIRMATION
    assert provider.cancelled == []

    result = await executor.redeem(pending.metadata["token"], interactive_principal)
    assert result.success is True
    assert provider.cancelled == ["evt1"]
    assert "evt1" not in provider.events


@pytest.mark.asyncio
async def test_scheduled_origin_cannot_confirm_calendar_write(calendar_env) -> None:
    """AUTO-007: an unattended caller can never satisfy a confirmation --
    it must be denied outright, not silently create the event."""
    from vision_ai.security.authorization import Origin, Principal

    executor, provider = calendar_env
    scheduled = Principal(
        user_id="local_user", scopes=frozenset({"calendar.write"}), origin=Origin.SCHEDULED
    )
    result = await executor.invoke(
        ToolCallRequest(
            tool_name="calendar.create_event",
            args={"title": "x", "start": "2026-08-10T15:00:00-04:00", "end": "2026-08-10T15:30:00-04:00"},
            principal=scheduled,
        )
    )
    assert result.success is False
    assert result.error_code is ErrorCode.PERMISSION_DENIED
    assert provider.created_drafts == []
