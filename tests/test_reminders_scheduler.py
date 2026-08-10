"""ReminderScheduler exercised against a real (not stubbed) asyncio loop on
its own thread, since this is the concurrency-sensitive piece of Phase 2 --
mirrors tests/test_agent_runtime.py's approach to the same concern in
Phase 1.
"""
from __future__ import annotations

import asyncio
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest

from vision_ai.reminders.scheduler import ReminderScheduler
from vision_ai.reminders.store import FIRED, ReminderStore


@pytest.fixture
def loop():
    lp = asyncio.new_event_loop()
    thread = threading.Thread(target=lp.run_forever, daemon=True, name="test-reminder-loop")
    thread.start()
    yield lp
    lp.call_soon_threadsafe(lp.stop)
    thread.join(timeout=5)


def _due_in(seconds: float) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()


def test_reminder_fires_on_time(tmp_path, loop) -> None:
    store = ReminderStore(tmp_path)
    fired: list = []
    event = threading.Event()

    def on_fire(reminder):
        fired.append(reminder)
        event.set()

    scheduler = ReminderScheduler(store, loop, on_fire=on_fire)
    scheduler.start()
    try:
        reminder = store.create(title="Ping", due_ts=_due_in(0.2))
        scheduler.schedule(reminder)

        assert event.wait(timeout=5)
        assert fired[0].id == reminder.id
        assert store.get(reminder.id).state == FIRED
    finally:
        scheduler.shutdown()


def test_overdue_reminder_fires_immediately_on_start(tmp_path, loop) -> None:
    """REM-005 restart recovery: a reminder due in the past when the
    scheduler starts still fires (once), rather than being lost."""
    store = ReminderStore(tmp_path)
    # Created directly in the store, not via scheduler.schedule() -- the
    # point is that start() alone (simulating "this existed before the
    # process restarted") picks it up.
    reminder = store.create(title="Overdue", due_ts=_due_in(-3600))

    fired: list = []
    event = threading.Event()

    def on_fire(r):
        fired.append(r)
        event.set()

    scheduler = ReminderScheduler(store, loop, on_fire=on_fire)
    scheduler.start()
    try:
        assert event.wait(timeout=5)
        assert fired[0].id == reminder.id
    finally:
        scheduler.shutdown()


def test_restart_simulation_fires_pending_once_not_twice(tmp_path, loop) -> None:
    """TDD §17's literal required test: 'Restart simulation restores
    pending jobs and fires none twice (REM-005)'."""
    store = ReminderStore(tmp_path)
    store.create(title="Restart me", due_ts=_due_in(-10))

    fire_count = {"n": 0}
    event = threading.Event()

    def on_fire(r):
        fire_count["n"] += 1
        event.set()

    scheduler1 = ReminderScheduler(store, loop, on_fire=on_fire)
    scheduler1.start()
    try:
        assert event.wait(timeout=5)
    finally:
        scheduler1.shutdown()

    event.clear()
    scheduler2 = ReminderScheduler(store, loop, on_fire=on_fire)
    scheduler2.start()
    try:
        fired_again = event.wait(timeout=1.0)
    finally:
        scheduler2.shutdown()

    assert fire_count["n"] == 1
    assert fired_again is False


@pytest.mark.asyncio
async def test_fire_called_twice_only_transitions_once(tmp_path, loop) -> None:
    """Exercises the exact mechanism (ReminderStore.mark_fired's atomic
    pending->fired transition) that makes "fires none twice" true, in
    isolation from scheduling/timing."""
    store = ReminderStore(tmp_path)
    reminder = store.create(title="A", due_ts=_due_in(100))
    calls: list = []
    scheduler = ReminderScheduler(store, loop, on_fire=lambda r: calls.append(r))

    await scheduler._fire(reminder.id)
    await scheduler._fire(reminder.id)  # simulates a job somehow re-running

    assert len(calls) == 1


def test_cancel_prevents_firing(tmp_path, loop) -> None:
    store = ReminderStore(tmp_path)
    fired: list = []
    scheduler = ReminderScheduler(store, loop, on_fire=lambda r: fired.append(r))
    scheduler.start()
    try:
        reminder = store.create(title="Cancel me", due_ts=_due_in(0.3))
        scheduler.schedule(reminder)
        store.cancel(reminder.id)
        scheduler.unschedule(reminder.id)

        time.sleep(0.6)
        assert fired == []
    finally:
        scheduler.shutdown()


def test_no_on_fire_handler_does_not_raise(tmp_path, loop) -> None:
    store = ReminderStore(tmp_path)
    scheduler = ReminderScheduler(store, loop)  # on_fire left at default None
    scheduler.start()
    try:
        reminder = store.create(title="No handler", due_ts=_due_in(0.2))
        scheduler.schedule(reminder)

        time.sleep(0.6)
        assert store.get(reminder.id).state == FIRED
    finally:
        scheduler.shutdown()


def test_update_reschedules_job(tmp_path, loop) -> None:
    """schedule() with the same reminder id (replace_existing=True) re-arms
    rather than duplicating a job -- exercised by reminder.update's flow."""
    store = ReminderStore(tmp_path)
    fired: list = []
    scheduler = ReminderScheduler(store, loop, on_fire=lambda r: fired.append(r))
    scheduler.start()
    try:
        reminder = store.create(title="Original", due_ts=_due_in(0.2))
        scheduler.schedule(reminder)

        # Push it out before it fires, then confirm it doesn't fire at the
        # original time.
        updated = store.update(reminder.id, due_ts=_due_in(2))
        scheduler.schedule(updated)

        time.sleep(0.5)
        assert fired == []  # didn't fire at the original (now-stale) time

        time.sleep(2.0)
        assert len(fired) == 1
        assert fired[0].id == reminder.id
    finally:
        scheduler.shutdown()
