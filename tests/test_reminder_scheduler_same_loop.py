"""Regression test for a real, confirmed production deadlock through
Phase 7: every existing reminder test (test_reminders_scheduler.py,
test_tools_reminders.py) exercises ``ReminderScheduler`` against a
*separate* test-only asyncio loop, never the actual production wiring
where the scheduler is bound to the *same* ``agent_runtime.loop`` that
``ToolExecutor`` runs every tool's ``execute()`` on. When
``CreateReminderTool``/``UpdateReminderTool``/``CancelReminderTool``
called ``scheduler.schedule()``/``unschedule()`` (their cross-thread
``run_coroutine_threadsafe(...).result()`` bridge), running *from* that
same loop's own thread, the call deadlocked waiting on itself -- found
while building Phase 8's ``AutomationEngine``, which needed the identical
on-loop scheduling shape and would otherwise have copied the same bug.
Fixed by giving the scheduler on-loop-safe ``aschedule()``/``aunschedule()``
async methods; this test exercises the *real* ``build_agent_runtime``
wiring end to end (not a substitute loop) so a regression here fails fast
instead of silently hanging in production again.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from vision_ai.agent.composition import build_agent_runtime
from vision_ai.security.authorization import Origin, Principal


class _FakeResponses:
    def create(self, **kwargs):
        raise AssertionError("not called in this test")


class _FakeClient:
    responses = _FakeResponses()


def _settings(tmp_path, **overrides):
    defaults = dict(
        enable_web_search=True,
        openai_chat_model="gpt-5",
        monitoring=type("M", (), {"event_log_directory": str(tmp_path / "events")})(),
        google_client_id=None,
        google_client_secret=None,
        token_encryption_key=None,
        allowed_file_roots=(),
    )
    defaults.update(overrides)
    return type("S", (), defaults)()


def _due(hours: int = 1) -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat()


def test_reminder_create_does_not_deadlock_through_real_agent_runtime(tmp_path) -> None:
    components = build_agent_runtime(_settings(tmp_path), _FakeClient())
    rt = components.agent_runtime
    try:
        principal = Principal(user_id="u", scopes=frozenset({"reminder.write"}), origin=Origin.USER_INTERACTIVE)
        result = rt.invoke_sync("reminder.create", {"title": "test", "due_ts": _due()}, principal, timeout=5.0)
        assert result.success is True
        assert result.error_code is None
    finally:
        rt.shutdown()


def test_reminder_update_and_cancel_do_not_deadlock_through_real_agent_runtime(tmp_path) -> None:
    components = build_agent_runtime(_settings(tmp_path), _FakeClient())
    rt = components.agent_runtime
    try:
        principal = Principal(
            user_id="u", scopes=frozenset({"reminder.write", "reminder.read"}), origin=Origin.USER_INTERACTIVE
        )
        created = rt.invoke_sync("reminder.create", {"title": "old", "due_ts": _due()}, principal, timeout=5.0)
        assert created.success is True

        updated = rt.invoke_sync(
            "reminder.update", {"id": created.data["id"], "title": "new"}, principal, timeout=5.0
        )
        assert updated.success is True
        assert updated.error_code is None

        cancelled = rt.invoke_sync("reminder.cancel", {"id": created.data["id"]}, principal, timeout=5.0)
        assert cancelled.success is True
        assert cancelled.error_code is None
    finally:
        rt.shutdown()
