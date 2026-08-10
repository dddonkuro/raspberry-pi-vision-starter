"""``AutomationEngine``: matches fired triggers to enabled rules and
invokes each rule's action through the same ``ToolExecutor.invoke``
chokepoint every other tool call goes through. AUTO-007's actual
enforcement point is ``security/authorization.check()``, not this engine
-- this just supplies the right ``Origin`` and lets the existing policy
layer decide (the same "not a convention, an actual chokepoint" property
``agent/executor.py``'s docstring already claims for every other caller).

Two independent trigger paths, mirroring how Phase 6/7 already split
"ambient-bus subscriber" from "APScheduler timer" rather than inventing a
single unified scheduler abstraction for both:

- AMBIENT_EVENT rules: a third independent subscriber to the ambient
  event bus (alongside ``AmbientEventStore``/``ProactivePolicy`` from
  Phase 6 and ``VisualMemoryRecorder`` from Phase 7) -- see
  ``event_bus.py``'s module docstring for why several independent
  subscribers to one topic is the intended shape, not a workaround.
- SCHEDULE rules: APScheduler cron jobs on the same
  ``AsyncIOScheduler``-on-``agent_runtime.loop`` pattern
  ``ReminderScheduler`` already established (REM-005) -- reused rather
  than inventing a second scheduling mechanism (CA-005).

**On-loop vs. cross-thread calls.** ``arm_schedule()``/``disarm_schedule()``
are plain async methods, callable directly by anything already running on
``agent_runtime.loop`` -- i.e. ``CreateRuleTool``/``DeleteRuleTool``'s
``execute()``, since ``ToolExecutor`` runs every tool there. No
thread-marshaling wrapper, deliberately: ``reminders/scheduler.py``'s
module docstring documents a real, shipped deadlock this codebase had for
six phases from getting that distinction wrong (a cross-thread bridge
blocking on itself when called from the very loop thread it targets).
This module is written to avoid that class of bug from the start rather
than copy it forward. ``start()``/``stop()`` are different: called once
each, synchronously, from guardian.py's constructor/shutdown thread -- a
genuinely different thread than ``agent_runtime.loop``'s -- so those two
do need the cross-thread bridge, same as ``ReminderScheduler.start()``/
``shutdown()``.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, time as dt_time, timezone
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from apscheduler.jobstores.base import JobLookupError
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from ..security.authorization import Origin, Principal
from .models import AutomationRule, Condition, TriggerType
from .store import AutomationRuleStore

if TYPE_CHECKING:
    from ..agent.runtime import AgentRuntime
    from ..ambient.models import AmbientEvent

LOGGER = logging.getLogger(__name__)

# What an automation-originated tool call is even allowed to attempt --
# the same categories realtime_agent.py's VOICE_PRINCIPAL_SCOPES grants a
# person today (nothing an automation can reach that a person couldn't
# also ask for directly). Kept as its own named constant rather than
# importing that one, so the two can diverge later without coupling this
# module to realtime_agent.py's voice-specific reasoning. The real safety
# boundary isn't scope, though -- it's AUTO-007
# (security/authorization.check): any action that would need a person to
# confirm it is denied outright for an unattended origin regardless of
# scope, so scope here is about *category* access, not risk.
AUTOMATION_PRINCIPAL_SCOPES = frozenset({
    "web.read", "reminder.read", "reminder.write",
    "calendar.read", "calendar.write",
    "email.read", "email.write", "email.send",
    "files.read", "documents.write",
    "vision.read",
})


def _parse_hhmm(value: str) -> dt_time:
    hour, minute = value.split(":")
    return dt_time(hour=int(hour), minute=int(minute))


def condition_met(condition: "Condition | None", now_local: datetime) -> bool:
    """Pure so it's directly table-testable (mirrors ``ambient/proactive.py``'s
    ``score()``/``_in_quiet_hours`` split)."""
    if condition is None:
        return True
    local_time = now_local.time()
    if condition.after_time is not None and condition.before_time is not None:
        start = _parse_hhmm(condition.after_time)
        end = _parse_hhmm(condition.before_time)
        if start <= end:
            return start <= local_time < end
        return local_time >= start or local_time < end  # wraps midnight
    if condition.after_time is not None:
        return local_time >= _parse_hhmm(condition.after_time)
    if condition.before_time is not None:
        return local_time < _parse_hhmm(condition.before_time)
    return True


class AutomationEngine:
    def __init__(
        self, store: AutomationRuleStore, agent_runtime: "AgentRuntime", local_timezone: str
    ) -> None:
        self._store = store
        self._agent_runtime = agent_runtime
        self._local_timezone = local_timezone
        self._scheduler = AsyncIOScheduler(event_loop=agent_runtime.loop)

    def _run_on_loop(self, coro: Any, timeout: float = 10.0) -> Any:
        future = asyncio.run_coroutine_threadsafe(coro, self._agent_runtime.loop)
        return future.result(timeout=timeout)

    def start(self) -> None:
        """Start the cron scheduler and re-arm every enabled SCHEDULE rule
        (restart survival, matching REM-005's precedent for reminders).
        Called once from guardian.py's constructor thread -- see module
        docstring for why this needs the cross-thread bridge unlike
        arm_schedule()/disarm_schedule().
        """
        self._run_on_loop(self._async_start())

    async def _async_start(self) -> None:
        self._scheduler.start()
        for rule in self._store.list_enabled(trigger_type=TriggerType.SCHEDULE):
            self._arm(rule)

    async def arm_schedule(self, rule: AutomationRule) -> None:
        """(Re-)arm a SCHEDULE rule's cron job. Direct-callable from an
        on-loop caller (e.g. ``CreateRuleTool.execute()``) -- see module
        docstring."""
        self._arm(rule)

    def _arm(self, rule: AutomationRule) -> None:
        if rule.trigger.type is not TriggerType.SCHEDULE:
            return
        try:
            trigger = CronTrigger.from_crontab(rule.trigger.cron, timezone=ZoneInfo(self._local_timezone))
        except Exception as exc:
            # Shouldn't happen -- CreateRuleTool validates the cron string
            # before a rule is ever persisted -- but a corrupt/hand-edited
            # row must not take the whole engine down on restart.
            LOGGER.warning("Could not arm automation rule '%s' (%s): %s", rule.name, rule.id, exc)
            return
        self._scheduler.add_job(self._fire_schedule, trigger, id=rule.id, args=[rule.id], replace_existing=True)

    async def disarm_schedule(self, rule_id: str) -> None:
        """Remove a SCHEDULE rule's cron job, if any -- a no-op for an
        ambient_event rule or an already-removed job. On-loop caller
        (e.g. ``DeleteRuleTool.execute()``) -- see module docstring."""
        try:
            self._scheduler.remove_job(rule_id)
        except JobLookupError:
            pass

    async def run_forever(self, subscriber_queue: "asyncio.Queue[AmbientEvent]") -> None:
        while True:
            event = await subscriber_queue.get()
            try:
                await self._handle_ambient_event(event)
            except Exception as exc:
                LOGGER.warning("Automation engine failed handling event %s: %s", event.id, exc)

    async def _handle_ambient_event(self, event: "AmbientEvent") -> None:
        for rule in self._store.list_enabled(trigger_type=TriggerType.AMBIENT_EVENT):
            if rule.trigger.event_type != event.event_type:
                continue
            if rule.trigger.zone is not None and rule.trigger.zone != event.zone:
                continue
            await self._maybe_fire(rule, Origin.AMBIENT_RULE)

    async def _fire_schedule(self, rule_id: str) -> None:
        rule = self._store.get(rule_id)
        if rule is None or not rule.enabled:
            return
        await self._maybe_fire(rule, Origin.SCHEDULED)

    async def _maybe_fire(self, rule: AutomationRule, origin: Origin) -> None:
        now_local = datetime.now(timezone.utc).astimezone(ZoneInfo(self._local_timezone))
        if not condition_met(rule.condition, now_local):
            return

        principal = Principal(user_id="automation", scopes=AUTOMATION_PRINCIPAL_SCOPES, origin=origin)
        try:
            result = await self._agent_runtime.invoke(rule.action.tool_name, rule.action.args, principal)
        except Exception as exc:
            LOGGER.warning("Automation rule '%s' (%s) action invocation raised: %s", rule.name, rule.id, exc)
            return
        if not result.success:
            LOGGER.info(
                "Automation rule '%s' (%s) action did not succeed: %s",
                rule.name, rule.id, result.error or result.message,
            )

    def stop(self) -> None:
        if self._scheduler.running:
            self._run_on_loop(self._async_stop())

    async def _async_stop(self) -> None:
        self._scheduler.shutdown(wait=False)
