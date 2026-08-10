"""In-process reminder scheduling on top of APScheduler (REM-005).

Persistence of *what* reminders exist lives in ``ReminderStore`` (SQLite,
matching the rest of this codebase's persistence idiom -- see its module
docstring). APScheduler here is used purely as the in-memory clock/trigger
engine, bound to the same asyncio loop ``AgentRuntime`` already runs (TDD
§2's "Lane B"), not as its own persistence layer -- that would mean adding
SQLAlchemy (APScheduler's ``SQLAlchemyJobStore``) as a second, heavier
persistence mechanism alongside the stdlib-``sqlite3`` one already used
everywhere else in this codebase, for no benefit CA-005 would justify.
"restart survival" (REM-005) instead comes from ``start()`` re-reading every
*pending* reminder from ``ReminderStore`` and re-registering an in-memory
job for each -- if the process was down past a reminder's due time, that
reminder fires (once) almost immediately on the next startup rather than
being silently lost.

Every method that touches the underlying ``AsyncIOScheduler`` runs on its
event loop thread via ``asyncio.run_coroutine_threadsafe`` -- calling
``asyncio.BaseEventLoop`` scheduling primitives (e.g. ``call_later``, which
``AsyncIOScheduler.start()``/``add_job()`` use internally) from any other
thread is not documented as thread-safe, unlike ``call_soon_threadsafe``/
``run_coroutine_threadsafe`` themselves.

**On-loop callers must use the ``a``-prefixed methods, not the plain ones.**
``schedule()``/``unschedule()`` block the calling thread on
``future.result()`` waiting for a callback that only runs once that same
thread returns control to the loop -- correct when called from a genuinely
different thread (e.g. ``ChildSafetyMonitor.__init__`` calling
``scheduler.start()``), but a real deadlock when called from a coroutine
that is *already* running on this scheduler's own loop. That's exactly
what ``tools/reminders.py``'s tool ``execute()`` methods are: ``AgentRuntime``
runs every tool on ``agent_runtime.loop``, the same loop this scheduler is
constructed with (see ``agent/composition.py``). This was a real, confirmed
bug through Phase 7 -- every ``reminder.create``/``update``/``cancel`` call
made through the actual production ``AgentRuntime`` (not the separate test
loop every prior test used) hung for the tool's full timeout and then
failed, discovered only while building Phase 8's ``AutomationEngine``,
which needed the identical on-loop scheduling pattern and would have
copied the same bug forward. ``aschedule()``/``aunschedule()`` fix it by
calling the underlying (thread-unsafe-from-other-threads, but perfectly
fine same-thread) scheduler methods directly -- no marshaling needed at
all once already on the right thread.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Callable

from apscheduler.jobstores.base import JobLookupError
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from .store import Reminder, ReminderStore

LOGGER = logging.getLogger(__name__)

OnFire = Callable[[Reminder], None]


class ReminderScheduler:
    def __init__(
        self,
        store: ReminderStore,
        loop: asyncio.AbstractEventLoop,
        on_fire: OnFire | None = None,
    ) -> None:
        self._store = store
        self._loop = loop
        # Settable after construction -- mirrors the existing
        # `dispatcher.voice_listener = voice_listener` pattern in cli.py,
        # needed here because the RealtimeVoiceAgent this ultimately speaks
        # through doesn't exist yet at the point the scheduler is built
        # (see agent/composition.py).
        self.on_fire = on_fire
        self._scheduler = AsyncIOScheduler(event_loop=loop)

    def _run_on_loop(self, coro, timeout: float = 10.0):
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=timeout)

    def start(self) -> None:
        """Start the scheduler and re-arm every pending reminder (REM-005).
        Safe to call from any thread.
        """
        self._run_on_loop(self._async_start())

    async def _async_start(self) -> None:
        self._scheduler.start()
        for reminder in self._store.list_pending():
            self._add_job(reminder)

    def schedule(self, reminder: Reminder) -> None:
        """(Re-)arm a job for *reminder*. Safe to call from any thread
        OTHER than this scheduler's own loop thread -- see ``aschedule()``
        for on-loop callers (module docstring)."""
        self._run_on_loop(self._async_schedule(reminder))

    async def _async_schedule(self, reminder: Reminder) -> None:
        self._add_job(reminder)

    async def aschedule(self, reminder: Reminder) -> None:
        """Async variant of ``schedule()`` for callers already running on
        this scheduler's own loop thread -- e.g. a tool's ``execute()``
        (see module docstring). Calls the underlying scheduler method
        directly; no thread marshaling needed since we're already there.
        """
        self._add_job(reminder)

    def _add_job(self, reminder: Reminder) -> None:
        due = datetime.fromisoformat(reminder.due_ts)
        now = datetime.now(timezone.utc)
        # A reminder due while the process was down still fires -- once --
        # rather than silently vanishing (REM-005).
        run_date = due if due > now else now
        self._scheduler.add_job(
            self._fire,
            "date",
            run_date=run_date,
            id=reminder.id,
            args=[reminder.id],
            replace_existing=True,
            misfire_grace_time=None,
        )

    def unschedule(self, reminder_id: str) -> None:
        """Remove a pending job (e.g. after cancellation). Safe to call
        from any thread OTHER than this scheduler's own loop thread -- see
        ``aunschedule()`` for on-loop callers (module docstring). A no-op
        if the job already fired or never existed.
        """
        self._run_on_loop(self._async_unschedule(reminder_id))

    async def _async_unschedule(self, reminder_id: str) -> None:
        try:
            self._scheduler.remove_job(reminder_id)
        except JobLookupError:
            pass

    async def aunschedule(self, reminder_id: str) -> None:
        """Async variant of ``unschedule()`` for on-loop callers (module
        docstring)."""
        await self._async_unschedule(reminder_id)

    async def _fire(self, reminder_id: str) -> None:
        # mark_fired is the atomic pending->fired transition (ReminderStore)
        # -- returns None if this reminder was already fired/cancelled, so a
        # job that somehow runs twice (e.g. re-armed during a race with an
        # in-flight update) can't announce the same reminder twice.
        reminder = self._store.mark_fired(reminder_id)
        if reminder is None:
            return
        if self.on_fire is None:
            LOGGER.warning("Reminder %s fired with no on_fire handler configured.", reminder_id)
            return
        try:
            self.on_fire(reminder)
        except Exception as exc:
            LOGGER.warning("on_fire handler failed for reminder %s: %s", reminder_id, exc)

    def shutdown(self) -> None:
        if self._scheduler.running:
            self._run_on_loop(self._async_shutdown())

    async def _async_shutdown(self) -> None:
        self._scheduler.shutdown(wait=False)
