"""Calendar tools (CAL-001..007).

Reads (list/find/check_availability) are LOW risk, no confirmation.
Writes (create/update/cancel) are MEDIUM risk with
``requires_confirmation=True``, matching SRS §10.2's risk table
("calendar.create MEDIUM -- Confirm before creating") -- unlike
``reminder.create`` (Phase 2), which is LOW/no-confirm because it's a
private, low-consequence note to self. A calendar event is visible to
other attendees and represents a real external commitment, which is
exactly the "sensitive" half of SEC-005's "state-changing or sensitive."

All three writes override ``confirmation_summary()`` so the CONFIRM
message a user actually hears/sees is meaningful ("Create 'Team sync' on
Mon Aug 10 at 3:00 PM?"), not the generic "Run calendar.create_event with
{...}?" fallback.
"""
from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from pydantic import field_validator, model_validator

from ..integrations.calendar_provider import (
    CalendarAuthError,
    CalendarProviderError,
    CalendarRateLimitedError,
    EventDraft,
    EventPatch,
    TimeWindow,
)
from .base import AssistantTool, ErrorCode, RiskLevel, ToolArgs, ToolMetadata, ToolResult
from .timeutil import validate_absolute_datetime

if TYPE_CHECKING:
    from ..integrations.calendar_provider import CalendarEvent, CalendarProvider


def _friendly(iso: str) -> str:
    return datetime.fromisoformat(iso).strftime("%a %b %d at %I:%M %p %Z").replace("  ", " ").strip()


def _event_to_dict(event: "CalendarEvent") -> dict:
    return {
        "id": event.id,
        "title": event.title,
        "start": event.start.isoformat(),
        "end": event.end.isoformat(),
        "location": event.location,
        "attendees": list(event.attendees),
    }


async def _run_provider_call(coro):
    """Shared translation of provider exceptions -> ToolResult (ERR-002) --
    every calendar tool's execute() funnels its provider call through this
    so a raised CalendarAuthError/CalendarProviderError never has to be
    caught 6 times identically."""
    try:
        return True, await coro
    except CalendarAuthError as exc:
        return False, ToolResult(
            success=False,
            message="Calendar access needs to be re-authorized. Run the calendar setup command.",
            error=str(exc), error_code=ErrorCode.AUTH_EXPIRED,
        )
    except CalendarRateLimitedError as exc:
        return False, ToolResult(
            success=False, message="Calendar is temporarily rate-limited; try again shortly.",
            error=str(exc), error_code=ErrorCode.RATE_LIMITED,
        )
    except CalendarProviderError as exc:
        return False, ToolResult(
            success=False, message="Calendar request failed.", error=str(exc),
            error_code=ErrorCode.PROVIDER_ERROR,
        )


class ListEventsArgs(ToolArgs):
    start: str
    end: str

    @field_validator("start", "end")
    @classmethod
    def _check(cls, value: str) -> str:
        return validate_absolute_datetime(value)


class ListEventsTool(AssistantTool):
    args_model = ListEventsArgs

    def __init__(self, provider: "CalendarProvider") -> None:
        self._provider = provider
        self.metadata = ToolMetadata(
            name="calendar.list_events",
            description="List calendar events within a given absolute time range.",
            category="calendar",
            read_only=True,
            requires_confirmation=False,
            permissions=("calendar.read",),
            risk_level=RiskLevel.LOW,
            timeout_s=15.0,
        )

    async def execute(self, start: str, end: str) -> ToolResult:
        window = TimeWindow(start=datetime.fromisoformat(start), end=datetime.fromisoformat(end))
        ok, result = await _run_provider_call(self._provider.list_events(window))
        if not ok:
            return result
        events = result
        data = [_event_to_dict(e) for e in events]
        message = (
            "No events in that range."
            if not events
            else "; ".join(f"{e.title} ({_friendly(e.start.isoformat())})" for e in events)
        )
        return ToolResult(success=True, data={"events": data}, message=message)


class FindEventsArgs(ToolArgs):
    query: str
    start: str
    end: str

    @field_validator("start", "end")
    @classmethod
    def _check(cls, value: str) -> str:
        return validate_absolute_datetime(value)


class FindEventsTool(AssistantTool):
    args_model = FindEventsArgs

    def __init__(self, provider: "CalendarProvider") -> None:
        self._provider = provider
        self.metadata = ToolMetadata(
            name="calendar.find_events",
            description="Search calendar events by title/description text within a time window.",
            category="calendar",
            read_only=True,
            requires_confirmation=False,
            permissions=("calendar.read",),
            risk_level=RiskLevel.LOW,
            timeout_s=15.0,
        )

    async def execute(self, query: str, start: str, end: str) -> ToolResult:
        window = TimeWindow(start=datetime.fromisoformat(start), end=datetime.fromisoformat(end))
        ok, result = await _run_provider_call(self._provider.find_events(query, window))
        if not ok:
            return result
        events = result
        data = [_event_to_dict(e) for e in events]
        message = (
            f"No events matching '{query}' in that range."
            if not events
            else "; ".join(f"{e.title} ({_friendly(e.start.isoformat())})" for e in events)
        )
        return ToolResult(success=True, data={"events": data}, message=message)


class CheckAvailabilityArgs(ToolArgs):
    start: str
    end: str

    @field_validator("start", "end")
    @classmethod
    def _check(cls, value: str) -> str:
        return validate_absolute_datetime(value)


class CheckAvailabilityTool(AssistantTool):
    args_model = CheckAvailabilityArgs

    def __init__(self, provider: "CalendarProvider") -> None:
        self._provider = provider
        self.metadata = ToolMetadata(
            name="calendar.check_availability",
            description="Check for scheduling conflicts (busy blocks) within a time range, before creating an event.",
            category="calendar",
            read_only=True,
            requires_confirmation=False,
            permissions=("calendar.read",),
            risk_level=RiskLevel.LOW,
            timeout_s=15.0,
        )

    async def execute(self, start: str, end: str) -> ToolResult:
        window = TimeWindow(start=datetime.fromisoformat(start), end=datetime.fromisoformat(end))
        ok, result = await _run_provider_call(self._provider.free_busy(window))
        if not ok:
            return result
        busy = result
        data = [{"start": b.start.isoformat(), "end": b.end.isoformat()} for b in busy]
        message = (
            "No conflicts in that range."
            if not busy
            else "Busy: " + "; ".join(f"{_friendly(b.start.isoformat())}–{b.end.strftime('%I:%M %p')}" for b in busy)
        )
        return ToolResult(success=True, data={"busy": data}, message=message)


class CreateEventArgs(ToolArgs):
    title: str
    start: str
    end: str
    location: str | None = None
    description: str | None = None
    attendees: list[str] = []

    @field_validator("start", "end")
    @classmethod
    def _check(cls, value: str) -> str:
        return validate_absolute_datetime(value)


class CreateEventTool(AssistantTool):
    args_model = CreateEventArgs

    def __init__(self, provider: "CalendarProvider") -> None:
        self._provider = provider
        self.metadata = ToolMetadata(
            name="calendar.create_event",
            description=(
                "Create a calendar event with an absolute start/end time. "
                "Requires user confirmation before it actually creates anything."
            ),
            category="calendar",
            read_only=False,
            requires_confirmation=True,
            permissions=("calendar.write",),
            risk_level=RiskLevel.MEDIUM,
            timeout_s=15.0,
        )

    def confirmation_summary(
        self, *, title: str, start: str, end: str,
        location: str | None = None, description: str | None = None, attendees: list[str] | None = None,
    ) -> str:
        where = f" at {location}" if location else ""
        who = f" with {', '.join(attendees)}" if attendees else ""
        return f"Create \"{title}\"{who} on {_friendly(start)}{where}?"

    async def execute(
        self, title: str, start: str, end: str,
        location: str | None = None, description: str | None = None, attendees: list[str] | None = None,
    ) -> ToolResult:
        draft = EventDraft(
            title=title, start=datetime.fromisoformat(start), end=datetime.fromisoformat(end),
            location=location, description=description, attendees=tuple(attendees or ()),
        )
        ok, result = await _run_provider_call(self._provider.create_event(draft))
        if not ok:
            return result
        event = result
        return ToolResult(
            success=True, data=_event_to_dict(event),
            message=f'Created "{event.title}" on {_friendly(event.start.isoformat())}.',
        )


class UpdateEventArgs(ToolArgs):
    event_id: str
    title: str | None = None
    start: str | None = None
    end: str | None = None
    location: str | None = None
    description: str | None = None

    @field_validator("start", "end")
    @classmethod
    def _check(cls, value: str | None) -> str | None:
        return validate_absolute_datetime(value) if value is not None else None

    @model_validator(mode="after")
    def _at_least_one_field(self) -> "UpdateEventArgs":
        if all(v is None for v in (self.title, self.start, self.end, self.location, self.description)):
            raise ValueError("Provide at least one field to update.")
        return self


class UpdateEventTool(AssistantTool):
    args_model = UpdateEventArgs

    def __init__(self, provider: "CalendarProvider") -> None:
        self._provider = provider
        self.metadata = ToolMetadata(
            name="calendar.update_event",
            description="Change an existing calendar event's title, time, location, or description.",
            category="calendar",
            read_only=False,
            requires_confirmation=True,
            permissions=("calendar.write",),
            risk_level=RiskLevel.MEDIUM,
            timeout_s=15.0,
        )

    def confirmation_summary(
        self, *, event_id: str, title: str | None = None, start: str | None = None,
        end: str | None = None, location: str | None = None, description: str | None = None,
    ) -> str:
        changes = []
        if title:
            changes.append(f'title to "{title}"')
        if start:
            changes.append(f"time to {_friendly(start)}")
        if location:
            changes.append(f"location to {location}")
        return f"Update event: {', '.join(changes) or 'no visible changes'}?"

    async def execute(
        self, event_id: str, title: str | None = None, start: str | None = None,
        end: str | None = None, location: str | None = None, description: str | None = None,
    ) -> ToolResult:
        patch = EventPatch(
            title=title,
            start=datetime.fromisoformat(start) if start else None,
            end=datetime.fromisoformat(end) if end else None,
            location=location, description=description,
        )
        ok, result = await _run_provider_call(self._provider.update_event(event_id, patch))
        if not ok:
            return result
        event = result
        if event is None:
            return ToolResult(
                success=False, message="No event with that ID was found.",
                error_code=ErrorCode.NOT_FOUND,
            )
        return ToolResult(success=True, data=_event_to_dict(event), message=f'Updated "{event.title}".')


class CancelEventArgs(ToolArgs):
    event_id: str


class CancelEventTool(AssistantTool):
    args_model = CancelEventArgs

    def __init__(self, provider: "CalendarProvider") -> None:
        self._provider = provider
        self.metadata = ToolMetadata(
            name="calendar.cancel_event",
            description="Cancel/delete a calendar event.",
            category="calendar",
            read_only=False,
            requires_confirmation=True,
            permissions=("calendar.write",),
            risk_level=RiskLevel.MEDIUM,
            timeout_s=15.0,
        )

    def confirmation_summary(self, *, event_id: str) -> str:
        return "Cancel this calendar event? This can't be undone."

    async def execute(self, event_id: str) -> ToolResult:
        ok, result = await _run_provider_call(self._provider.cancel_event(event_id))
        if not ok:
            return result
        cancelled = result
        if not cancelled:
            return ToolResult(
                success=False, message="No event with that ID was found.",
                error_code=ErrorCode.NOT_FOUND,
            )
        return ToolResult(success=True, message="Event cancelled.")
