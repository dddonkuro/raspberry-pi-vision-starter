from __future__ import annotations

from vision_ai.reminders.store import CANCELLED, FIRED, PENDING, ReminderStore


def _due(offset_hours: int = 1) -> str:
    from datetime import datetime, timedelta, timezone

    return (datetime.now(timezone.utc) + timedelta(hours=offset_hours)).isoformat()


def test_create_and_get(tmp_path) -> None:
    store = ReminderStore(tmp_path)
    reminder = store.create(title="Take out trash", due_ts=_due())

    fetched = store.get(reminder.id)
    assert fetched == reminder
    assert reminder.state == PENDING
    assert reminder.fired_ts is None


def test_list_pending_excludes_fired_and_cancelled(tmp_path) -> None:
    store = ReminderStore(tmp_path)
    a = store.create(title="A", due_ts=_due(1))
    b = store.create(title="B", due_ts=_due(2))
    store.create(title="C", due_ts=_due(3))

    store.mark_fired(a.id)
    store.cancel(b.id)

    pending = store.list_pending()
    assert [r.title for r in pending] == ["C"]


def test_list_pending_orders_by_due_ts_ascending(tmp_path) -> None:
    store = ReminderStore(tmp_path)
    store.create(title="Later", due_ts=_due(5))
    store.create(title="Sooner", due_ts=_due(1))

    pending = store.list_pending()
    assert [r.title for r in pending] == ["Sooner", "Later"]


def test_update_title_and_due_ts(tmp_path) -> None:
    store = ReminderStore(tmp_path)
    reminder = store.create(title="Old title", due_ts=_due(1))

    new_due = _due(2)
    updated = store.update(reminder.id, title="New title", due_ts=new_due)
    assert updated.title == "New title"
    assert updated.due_ts == new_due


def test_update_partial_leaves_other_field_unchanged(tmp_path) -> None:
    store = ReminderStore(tmp_path)
    reminder = store.create(title="Keep me", due_ts=_due(1))

    updated = store.update(reminder.id, due_ts=_due(9))
    assert updated.title == "Keep me"


def test_update_nonexistent_returns_none(tmp_path) -> None:
    store = ReminderStore(tmp_path)
    assert store.update("does-not-exist", title="x") is None


def test_update_already_fired_returns_none(tmp_path) -> None:
    store = ReminderStore(tmp_path)
    reminder = store.create(title="A", due_ts=_due(1))
    store.mark_fired(reminder.id)

    assert store.update(reminder.id, title="new") is None


def test_cancel_transitions_state(tmp_path) -> None:
    store = ReminderStore(tmp_path)
    reminder = store.create(title="A", due_ts=_due(1))

    cancelled = store.cancel(reminder.id)
    assert cancelled.state == CANCELLED


def test_cancel_nonexistent_returns_none(tmp_path) -> None:
    store = ReminderStore(tmp_path)
    assert store.cancel("nope") is None


def test_cancel_already_cancelled_returns_none() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        store = ReminderStore(tmp)
        reminder = store.create(title="A", due_ts=_due(1))
        store.cancel(reminder.id)
        assert store.cancel(reminder.id) is None


def test_mark_fired_is_atomic_and_idempotent(tmp_path) -> None:
    store = ReminderStore(tmp_path)
    reminder = store.create(title="A", due_ts=_due(1))

    first = store.mark_fired(reminder.id)
    assert first.state == FIRED
    assert first.fired_ts is not None

    # Second call on an already-fired reminder must be a no-op, not a
    # second transition -- this is the "fires none twice" guarantee (REM-005).
    second = store.mark_fired(reminder.id)
    assert second is None


def test_state_survives_across_store_instances(tmp_path) -> None:
    """A fresh ReminderStore pointed at the same directory sees the same
    persisted rows -- the basis for REM-005's restart-survival claim."""
    store1 = ReminderStore(tmp_path)
    reminder = store1.create(title="Persisted", due_ts=_due(1))

    store2 = ReminderStore(tmp_path)
    fetched = store2.get(reminder.id)
    assert fetched is not None
    assert fetched.title == "Persisted"
