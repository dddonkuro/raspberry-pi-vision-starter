"""Shared arg-validation for tools that take absolute timestamps (DATA-005;
TDD Table 3: "Datetimes crossing the tool boundary are ISO-8601 with
offset... resolved by the orchestrator against AgentContext.current_time,
never inside a tool"). Used by both ``tools/reminders.py`` and
``tools/calendar.py`` so they enforce the same rule identically.
"""
from __future__ import annotations

from datetime import datetime, time


def validate_absolute_datetime(value: str) -> str:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"must be ISO-8601 (e.g. '2026-08-14T08:30:00-04:00'): {exc}"
        ) from exc
    if parsed.tzinfo is None:
        raise ValueError("must include a UTC offset (e.g. '...-04:00' or '...Z').")
    return value


def validate_hhmm(value: str) -> str:
    """Local 24-hour "HH:MM" time-of-day, used by
    ``tools/automation.py``'s Condition fields -- deliberately *not*
    ISO-8601 (no date, no offset): it's always interpreted against
    ``Settings.local_timezone`` at evaluation time, the same convention
    ``ambient/proactive.py``'s quiet-hours settings already use.
    """
    try:
        hour, minute = value.split(":")
        time(hour=int(hour), minute=int(minute))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"must be 'HH:MM' 24-hour local time (e.g. '22:00'): {exc}") from exc
    return value
