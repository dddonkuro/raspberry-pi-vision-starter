"""CalendarProvider protocol + domain models (INT-002, ARCH-005).

Domain models carry no Google-specific fields (TDD §12), so a future
Microsoft Graph implementation (INT-003) is a new file implementing this
same protocol plus a config line -- not an orchestration change. Tools
depend on the protocol, never on ``GoogleCalendarProvider`` directly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol


@dataclass(frozen=True)
class TimeWindow:
    start: datetime
    end: datetime


@dataclass(frozen=True)
class CalendarEvent:
    id: str
    title: str
    start: datetime
    end: datetime
    location: str | None = None
    description: str | None = None
    attendees: tuple[str, ...] = ()


@dataclass(frozen=True)
class BusyBlock:
    start: datetime
    end: datetime


@dataclass(frozen=True)
class EventDraft:
    title: str
    start: datetime
    end: datetime
    location: str | None = None
    description: str | None = None
    attendees: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class EventPatch:
    """Only fields set to something other than ``None`` are changed --
    mirrors ``reminders.store.ReminderStore.update``'s partial-update shape.
    """

    title: str | None = None
    start: datetime | None = None
    end: datetime | None = None
    location: str | None = None
    description: str | None = None


class CalendarAuthError(Exception):
    """Raised by a provider when auth is expired/revoked/never granted
    (ERR-003) -- caught at the tool boundary and mapped to
    ``ErrorCode.AUTH_EXPIRED``, never allowed to reach the executor's
    generic exception handler as an opaque failure.
    """


class CalendarProviderError(Exception):
    """Any other provider-side failure (5xx, malformed response) -- caught
    at the tool boundary and mapped to ``ErrorCode.PROVIDER_ERROR`` (ERR-002).
    """


class CalendarRateLimitedError(CalendarProviderError):
    """The provider is rate-limiting us -- maps to ``ErrorCode.RATE_LIMITED``,
    distinct from a generic provider error (TDD Table 5: reads may retry a
    rate limit with bounded backoff; a generic provider error should not)."""


class CalendarProvider(Protocol):
    async def list_events(self, window: TimeWindow) -> list[CalendarEvent]: ...

    async def find_events(self, query: str, window: TimeWindow) -> list[CalendarEvent]: ...

    async def free_busy(self, window: TimeWindow) -> list[BusyBlock]: ...

    async def create_event(self, draft: EventDraft) -> CalendarEvent: ...

    async def update_event(self, event_id: str, patch: EventPatch) -> CalendarEvent | None: ...

    async def cancel_event(self, event_id: str) -> bool: ...
