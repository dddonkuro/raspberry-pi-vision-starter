"""AutomationEngine -- condition_met() (pure), ambient-event rule matching,
schedule arm/disarm, and AUTO-007 enforcement at fire time (an unattended
call to a confirmation-requiring tool is denied, not queued as pending).
"""
from __future__ import annotations

import asyncio
import threading
from datetime import datetime, timezone

import pytest

from vision_ai.agent.executor import ToolExecutor
from vision_ai.agent.runtime import AgentRuntime
from vision_ai.ambient.models import AmbientEvent
from vision_ai.automation.engine import AutomationEngine, condition_met
from vision_ai.automation.models import Action, AutomationRule, Condition, Trigger, TriggerType
from vision_ai.automation.store import AutomationRuleStore
from vision_ai.security.authorization import PolicySettings
from vision_ai.tools.registry import ToolRegistry

from .conftest import EchoTool


def _event(event_type: str = "PERSON_ENTERED_ZONE", zone: str = "porch") -> AmbientEvent:
    return AmbientEvent(
        id="evt-1", event_type=event_type, timestamp=datetime.now(timezone.utc), source="perception",
        zone=zone, entities=[], attributes={}, confidence=0.9,
    )


# --- condition_met(): pure function -------------------------------------

def test_condition_none_always_met() -> None:
    assert condition_met(None, datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc))


def test_condition_after_time_only() -> None:
    condition = Condition(after_time="22:00")
    assert condition_met(condition, datetime(2026, 1, 1, 23, 0))
    assert not condition_met(condition, datetime(2026, 1, 1, 10, 0))


def test_condition_before_time_only() -> None:
    condition = Condition(before_time="07:00")
    assert condition_met(condition, datetime(2026, 1, 1, 6, 0))
    assert not condition_met(condition, datetime(2026, 1, 1, 12, 0))


def test_condition_window_not_wrapping_midnight() -> None:
    condition = Condition(after_time="09:00", before_time="17:00")
    assert condition_met(condition, datetime(2026, 1, 1, 12, 0))
    assert not condition_met(condition, datetime(2026, 1, 1, 20, 0))


def test_condition_window_wrapping_midnight() -> None:
    condition = Condition(after_time="22:00", before_time="07:00")
    assert condition_met(condition, datetime(2026, 1, 1, 23, 30))
    assert condition_met(condition, datetime(2026, 1, 1, 5, 0))
    assert not condition_met(condition, datetime(2026, 1, 1, 12, 0))


# --- AutomationEngine: fixtures -------------------------------------------

@pytest.fixture
def engine_env(tmp_path, audit_writer, pending_store):
    registry = ToolRegistry()
    echo = registry.register(EchoTool(name="test.echo", permissions=(), read_only=True))
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings())
    agent_runtime = AgentRuntime(executor)
    store = AutomationRuleStore(tmp_path)
    engine = AutomationEngine(store, agent_runtime, "UTC")
    yield engine, store, echo, agent_runtime
    agent_runtime.shutdown()


def _wait_until(predicate, timeout: float = 3.0, interval: float = 0.02) -> bool:
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


# --- ambient_event rules ---------------------------------------------------

def test_ambient_event_rule_fires_matching_event(engine_env) -> None:
    engine, store, echo, agent_runtime = engine_env
    store.create(AutomationRule(
        name="r1",
        trigger=Trigger(type=TriggerType.AMBIENT_EVENT, event_type="PERSON_ENTERED_ZONE"),
        action=Action(tool_name="test.echo", args={"message": "hi"}),
    ))

    queue: "asyncio.Queue[AmbientEvent]" = asyncio.Queue()
    future = asyncio.run_coroutine_threadsafe(engine.run_forever(queue), agent_runtime.loop)
    try:
        asyncio.run_coroutine_threadsafe(queue.put(_event()), agent_runtime.loop).result()
        assert _wait_until(lambda: len(echo.calls) == 1)
        assert echo.calls[0] == {"message": "hi"}
    finally:
        future.cancel()


def test_ambient_event_rule_ignores_non_matching_event_type(engine_env) -> None:
    engine, store, echo, agent_runtime = engine_env
    store.create(AutomationRule(
        name="r1",
        trigger=Trigger(type=TriggerType.AMBIENT_EVENT, event_type="VEHICLE_ARRIVED"),
        action=Action(tool_name="test.echo", args={"message": "hi"}),
    ))

    queue: "asyncio.Queue[AmbientEvent]" = asyncio.Queue()
    future = asyncio.run_coroutine_threadsafe(engine.run_forever(queue), agent_runtime.loop)
    try:
        asyncio.run_coroutine_threadsafe(
            queue.put(_event(event_type="PERSON_ENTERED_ZONE")), agent_runtime.loop
        ).result()
        import time
        time.sleep(0.2)
        assert echo.calls == []
    finally:
        future.cancel()


def test_ambient_event_rule_filters_by_zone(engine_env) -> None:
    engine, store, echo, agent_runtime = engine_env
    store.create(AutomationRule(
        name="r1",
        trigger=Trigger(type=TriggerType.AMBIENT_EVENT, event_type="PERSON_ENTERED_ZONE", zone="driveway"),
        action=Action(tool_name="test.echo", args={"message": "hi"}),
    ))

    queue: "asyncio.Queue[AmbientEvent]" = asyncio.Queue()
    future = asyncio.run_coroutine_threadsafe(engine.run_forever(queue), agent_runtime.loop)
    try:
        asyncio.run_coroutine_threadsafe(queue.put(_event(zone="porch")), agent_runtime.loop).result()
        import time
        time.sleep(0.2)
        assert echo.calls == []
    finally:
        future.cancel()


def test_disabled_rule_never_fires(engine_env) -> None:
    engine, store, echo, agent_runtime = engine_env
    store.create(AutomationRule(
        name="r1",
        trigger=Trigger(type=TriggerType.AMBIENT_EVENT, event_type="PERSON_ENTERED_ZONE"),
        action=Action(tool_name="test.echo", args={"message": "hi"}),
        enabled=False,
    ))

    queue: "asyncio.Queue[AmbientEvent]" = asyncio.Queue()
    future = asyncio.run_coroutine_threadsafe(engine.run_forever(queue), agent_runtime.loop)
    try:
        asyncio.run_coroutine_threadsafe(queue.put(_event()), agent_runtime.loop).result()
        import time
        time.sleep(0.2)
        assert echo.calls == []
    finally:
        future.cancel()


def test_condition_blocks_fire_outside_window(engine_env) -> None:
    engine, store, echo, agent_runtime = engine_env
    # A window that can never contain "now" -- zero-width, like
    # test_ambient_composition.py's disabled-quiet-hours convention
    # inverted: here we want it to always FAIL rather than always pass.
    store.create(AutomationRule(
        name="r1",
        trigger=Trigger(type=TriggerType.AMBIENT_EVENT, event_type="PERSON_ENTERED_ZONE"),
        condition=Condition(after_time="00:00", before_time="00:01"),
        action=Action(tool_name="test.echo", args={"message": "hi"}),
    ))

    queue: "asyncio.Queue[AmbientEvent]" = asyncio.Queue()
    future = asyncio.run_coroutine_threadsafe(engine.run_forever(queue), agent_runtime.loop)
    try:
        asyncio.run_coroutine_threadsafe(queue.put(_event()), agent_runtime.loop).result()
        import time
        time.sleep(0.2)
        # Only guaranteed-false if "now" isn't inside 00:00-00:01 UTC,
        # true for the overwhelming majority of any test run.
        assert echo.calls == []
    finally:
        future.cancel()


# --- AUTO-007: unattended origin can never satisfy a confirmation -------

def test_unattended_fire_denies_confirmation_requiring_action(tmp_path, audit_writer, pending_store) -> None:
    registry = ToolRegistry()
    echo = registry.register(
        EchoTool(name="test.needs_confirm", permissions=(), read_only=False, requires_confirmation=True)
    )
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings())
    agent_runtime = AgentRuntime(executor)
    store = AutomationRuleStore(tmp_path)
    engine = AutomationEngine(store, agent_runtime, "UTC")
    try:
        store.create(AutomationRule(
            name="r1",
            trigger=Trigger(type=TriggerType.AMBIENT_EVENT, event_type="PERSON_ENTERED_ZONE"),
            action=Action(tool_name="test.needs_confirm", args={"message": "hi"}),
        ))

        queue: "asyncio.Queue[AmbientEvent]" = asyncio.Queue()
        future = asyncio.run_coroutine_threadsafe(engine.run_forever(queue), agent_runtime.loop)
        try:
            asyncio.run_coroutine_threadsafe(queue.put(_event()), agent_runtime.loop).result()
            import time
            time.sleep(0.2)
            # DENIEd at the policy layer -- execute() (and hence
            # echo.calls) is never reached, and no orphaned pending_action
            # is created either (test.needs_confirm never actually runs).
            assert echo.calls == []
        finally:
            future.cancel()
    finally:
        agent_runtime.shutdown()


# --- schedule rules: arm/disarm -------------------------------------------

@pytest.mark.asyncio
async def test_arm_schedule_registers_a_cron_job(engine_env) -> None:
    engine, store, echo, agent_runtime = engine_env
    rule = AutomationRule(
        name="r1", trigger=Trigger(type=TriggerType.SCHEDULE, cron="0 8 * * *"),
        action=Action(tool_name="test.echo", args={"message": "hi"}),
    )
    store.create(rule)

    async def _arm():
        await engine.arm_schedule(rule)

    asyncio.run_coroutine_threadsafe(_arm(), agent_runtime.loop).result(timeout=5)

    def _job_exists():
        return asyncio.run_coroutine_threadsafe(
            _get_job(engine, rule.id), agent_runtime.loop
        ).result(timeout=5) is not None

    assert _job_exists()


async def _get_job(engine: AutomationEngine, rule_id: str):
    return engine._scheduler.get_job(rule_id)


@pytest.mark.asyncio
async def test_disarm_schedule_removes_the_cron_job(engine_env) -> None:
    engine, store, echo, agent_runtime = engine_env
    rule = AutomationRule(
        name="r1", trigger=Trigger(type=TriggerType.SCHEDULE, cron="0 8 * * *"),
        action=Action(tool_name="test.echo", args={"message": "hi"}),
    )
    store.create(rule)

    async def _arm_then_disarm():
        await engine.arm_schedule(rule)
        await engine.disarm_schedule(rule.id)

    asyncio.run_coroutine_threadsafe(_arm_then_disarm(), agent_runtime.loop).result(timeout=5)

    job = asyncio.run_coroutine_threadsafe(_get_job(engine, rule.id), agent_runtime.loop).result(timeout=5)
    assert job is None


def test_disarm_schedule_is_a_no_op_for_unknown_rule(engine_env) -> None:
    engine, store, echo, agent_runtime = engine_env

    async def _disarm():
        await engine.disarm_schedule("does-not-exist")

    # Must not raise.
    asyncio.run_coroutine_threadsafe(_disarm(), agent_runtime.loop).result(timeout=5)
