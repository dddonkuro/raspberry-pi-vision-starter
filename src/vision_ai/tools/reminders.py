"""Reminder tools (REM-001..004).

All four are LOW risk / no confirmation, matching TDD §14.1's own worked
example (``reminder.create{...} LOW allow (own-data write)``) -- creating,
changing, or cancelling your own reminder is low-consequence and easily
reversible (SRS §10.2's risk mapping treats truly consequential writes like
``calendar.create`` as MEDIUM-with-confirm; a reminder is a private,
recreatable note to self, not an action with external effects).

``reminder.read``/``reminder.write`` are not in SRS §10.1's illustrative
scope list (which predates reminders in the doc's own narrative) -- added
here following the same naming convention, not a deviation from it.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import field_validator, model_validator

from .base import AssistantTool, ErrorCode, RiskLevel, ToolArgs, ToolMetadata, ToolResult
from .timeutil import validate_absolute_datetime

if TYPE_CHECKING:
    from ..reminders.scheduler import ReminderScheduler
    from ..reminders.store import ReminderStore


class CreateReminderArgs(ToolArgs):
    title: str
    due_ts: str  # ISO-8601 with UTC offset -- resolved from relative
    # language by the caller (the realtime model, given current local time
    # in its session instructions), never inside this tool (TDD Table 3).

    @field_validator("due_ts")
    @classmethod
    def _check_due_ts(cls, value: str) -> str:
        return validate_absolute_datetime(value)


class CreateReminderTool(AssistantTool):
    args_model = CreateReminderArgs

    def __init__(self, store: "ReminderStore", scheduler: "ReminderScheduler") -> None:
        self._store = store
        self._scheduler = scheduler
        self.metadata = ToolMetadata(
            name="reminder.create",
            description=(
                "Create a reminder with a title and an absolute due date/time. "
                "The caller must resolve relative phrases like 'in 30 minutes' "
                "or 'tomorrow at 5pm' to an absolute ISO-8601 timestamp first."
            ),
            category="reminder",
            read_only=False,
            requires_confirmation=False,
            permissions=("reminder.write",),
            risk_level=RiskLevel.LOW,
            timeout_s=5.0,
        )

    async def execute(self, title: str, due_ts: str) -> ToolResult:
        reminder = self._store.create(title=title, due_ts=due_ts)
        # aschedule(), not schedule() -- this runs inside ToolExecutor.invoke
        # on agent_runtime.loop, the same loop the scheduler is bound to;
        # schedule()'s cross-thread bridge would deadlock waiting on itself
        # here (see reminders/scheduler.py's module docstring).
        await self._scheduler.aschedule(reminder)
        return ToolResult(
            success=True,
            data={"id": reminder.id, "title": reminder.title, "due_ts": reminder.due_ts},
            message=f'Reminder set: "{title}".',
        )


class ListRemindersArgs(ToolArgs):
    pass


class ListRemindersTool(AssistantTool):
    args_model = ListRemindersArgs

    def __init__(self, store: "ReminderStore") -> None:
        self._store = store
        self.metadata = ToolMetadata(
            name="reminder.list",
            description="List active (not yet due, not cancelled) reminders.",
            category="reminder",
            read_only=True,
            requires_confirmation=False,
            permissions=("reminder.read",),
            risk_level=RiskLevel.LOW,
            timeout_s=5.0,
        )

    async def execute(self) -> ToolResult:
        reminders = self._store.list_pending()
        data = [{"id": r.id, "title": r.title, "due_ts": r.due_ts} for r in reminders]
        if not reminders:
            message = "No active reminders."
        else:
            message = "; ".join(f"{r.title} ({r.due_ts})" for r in reminders)
        return ToolResult(success=True, data={"reminders": data}, message=message)


class UpdateReminderArgs(ToolArgs):
    id: str
    title: str | None = None
    due_ts: str | None = None

    @field_validator("due_ts")
    @classmethod
    def _check_due_ts(cls, value: str | None) -> str | None:
        return validate_absolute_datetime(value) if value is not None else None

    @model_validator(mode="after")
    def _at_least_one_field(self) -> "UpdateReminderArgs":
        if self.title is None and self.due_ts is None:
            raise ValueError("Provide at least one of title or due_ts to update.")
        return self


class UpdateReminderTool(AssistantTool):
    args_model = UpdateReminderArgs

    def __init__(self, store: "ReminderStore", scheduler: "ReminderScheduler") -> None:
        self._store = store
        self._scheduler = scheduler
        self.metadata = ToolMetadata(
            name="reminder.update",
            description="Change an existing reminder's title and/or due date/time.",
            category="reminder",
            read_only=False,
            requires_confirmation=False,
            permissions=("reminder.write",),
            risk_level=RiskLevel.LOW,
            timeout_s=5.0,
        )

    async def execute(self, id: str, title: str | None = None, due_ts: str | None = None) -> ToolResult:
        reminder = self._store.update(id, title=title, due_ts=due_ts)
        if reminder is None:
            return ToolResult(
                success=False,
                message="No active reminder with that ID was found.",
                error_code=ErrorCode.NOT_FOUND,
            )
        await self._scheduler.aschedule(reminder)  # replace_existing=True re-arms it
        return ToolResult(
            success=True,
            data={"id": reminder.id, "title": reminder.title, "due_ts": reminder.due_ts},
            message=f'Reminder updated: "{reminder.title}".',
        )


class CancelReminderArgs(ToolArgs):
    id: str


class CancelReminderTool(AssistantTool):
    args_model = CancelReminderArgs

    def __init__(self, store: "ReminderStore", scheduler: "ReminderScheduler") -> None:
        self._store = store
        self._scheduler = scheduler
        self.metadata = ToolMetadata(
            name="reminder.cancel",
            description="Cancel an active reminder so it will not fire.",
            category="reminder",
            read_only=False,
            requires_confirmation=False,
            permissions=("reminder.write",),
            risk_level=RiskLevel.LOW,
            timeout_s=5.0,
        )

    async def execute(self, id: str) -> ToolResult:
        reminder = self._store.cancel(id)
        if reminder is None:
            return ToolResult(
                success=False,
                message="No active reminder with that ID was found.",
                error_code=ErrorCode.NOT_FOUND,
            )
        await self._scheduler.aunschedule(id)
        return ToolResult(success=True, message=f'Reminder cancelled: "{reminder.title}".')
