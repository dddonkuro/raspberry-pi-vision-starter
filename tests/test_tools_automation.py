"""automation.create_rule/list_rules/delete_rule -- unit-level, calling
execute() directly."""
from __future__ import annotations

import pytest

from vision_ai.automation.models import Action, AutomationRule, Trigger, TriggerType
from vision_ai.automation.store import AutomationRuleStore
from vision_ai.security.authorization import PolicySettings
from vision_ai.tools.automation import AutomationContext, CreateRuleTool, DeleteRuleTool, ListRulesTool
from vision_ai.tools.base import ErrorCode
from vision_ai.tools.registry import ToolRegistry

from .conftest import EchoTool


@pytest.fixture
def automation_env(tmp_path):
    registry = ToolRegistry()
    registry.register(EchoTool(name="test.echo", permissions=(), read_only=True))
    registry.register(
        EchoTool(name="test.needs_confirm", permissions=(), read_only=False, requires_confirmation=True)
    )
    context = AutomationContext()
    context.store = AutomationRuleStore(tmp_path)
    # No real AgentRuntime needed for CreateRuleTool/DeleteRuleTool's own
    # unit tests -- arm_schedule/disarm_schedule are only exercised for
    # ambient_event-trigger rules here (a no-op inside AutomationEngine),
    # so a bare object() stand-in for the loop is enough; schedule-trigger
    # arming is covered by test_automation_engine.py against a real loop.
    context.engine = _FakeEngine()
    return context, registry


class _FakeEngine:
    def __init__(self) -> None:
        self.armed: list[str] = []
        self.disarmed: list[str] = []

    async def arm_schedule(self, rule) -> None:
        self.armed.append(rule.id)

    async def disarm_schedule(self, rule_id: str) -> None:
        self.disarmed.append(rule_id)


# --- automation.create_rule ------------------------------------------------

@pytest.mark.asyncio
async def test_create_rule_ambient_event(automation_env) -> None:
    context, registry = automation_env
    tool = CreateRuleTool(context, registry, PolicySettings())

    result = await tool.execute(
        name="greet", trigger_type="ambient_event", event_type="PERSON_ENTERED_ZONE",
        action_tool="test.echo", action_args={"message": "hi"},
    )

    assert result.success
    stored = context.store.get(result.data["id"])
    assert stored.name == "greet"
    assert stored.trigger.event_type == "PERSON_ENTERED_ZONE"
    assert stored.action.args == {"message": "hi"}


@pytest.mark.asyncio
async def test_create_rule_schedule_arms_the_cron_job(automation_env) -> None:
    context, registry = automation_env
    tool = CreateRuleTool(context, registry, PolicySettings())

    result = await tool.execute(
        name="daily", trigger_type="schedule", cron="0 8 * * *",
        action_tool="test.echo", action_args={"message": "hi"},
    )

    assert result.success
    assert context.engine.armed == [result.data["id"]]


@pytest.mark.asyncio
async def test_create_rule_rejects_unknown_action_tool(automation_env) -> None:
    context, registry = automation_env
    tool = CreateRuleTool(context, registry, PolicySettings())

    result = await tool.execute(
        name="bad", trigger_type="ambient_event", event_type="PERSON_ENTERED_ZONE",
        action_tool="does.not.exist", action_args={},
    )

    assert not result.success
    assert result.error_code is ErrorCode.NOT_FOUND
    assert context.store.list_all() == []


@pytest.mark.asyncio
async def test_create_rule_rejects_invalid_action_args(automation_env) -> None:
    context, registry = automation_env
    tool = CreateRuleTool(context, registry, PolicySettings())

    result = await tool.execute(
        name="bad", trigger_type="ambient_event", event_type="PERSON_ENTERED_ZONE",
        action_tool="test.echo", action_args={"wrong_field": "x"},
    )

    assert not result.success
    assert result.error_code is ErrorCode.INVALID_ARGS
    assert context.store.list_all() == []


@pytest.mark.asyncio
async def test_create_rule_rejects_action_that_always_needs_confirmation(automation_env) -> None:
    """AUTO-007, checked proactively at creation time too (see
    tools/automation.py's module docstring for why the real enforcement is
    still at fire time regardless)."""
    context, registry = automation_env
    tool = CreateRuleTool(context, registry, PolicySettings())

    result = await tool.execute(
        name="bad", trigger_type="ambient_event", event_type="PERSON_ENTERED_ZONE",
        action_tool="test.needs_confirm", action_args={"message": "hi"},
    )

    assert not result.success
    assert result.error_code is ErrorCode.INVALID_ARGS
    assert "can never do" in result.message
    assert context.store.list_all() == []


@pytest.mark.asyncio
async def test_create_rule_degrades_gracefully_when_unwired(tmp_path) -> None:
    registry = ToolRegistry()
    registry.register(EchoTool(name="test.echo", permissions=(), read_only=True))
    tool = CreateRuleTool(AutomationContext(), registry, PolicySettings())

    result = await tool.execute(
        name="x", trigger_type="ambient_event", event_type="PERSON_ENTERED_ZONE",
        action_tool="test.echo", action_args={"message": "hi"},
    )

    assert not result.success
    assert result.error_code is ErrorCode.PROVIDER_ERROR


def test_create_rule_confirmation_summary_ambient_event(automation_env) -> None:
    context, registry = automation_env
    tool = CreateRuleTool(context, registry, PolicySettings())

    summary = tool.confirmation_summary(
        name="greet", trigger_type="ambient_event", event_type="PERSON_ENTERED_ZONE", zone="porch",
        cron=None, after_time=None, before_time=None, action_tool="test.echo", action_args={"message": "hi"},
    )

    assert "greet" in summary
    assert "PERSON_ENTERED_ZONE" in summary
    assert "porch" in summary
    assert "test.echo" in summary


def test_create_rule_confirmation_summary_schedule(automation_env) -> None:
    context, registry = automation_env
    tool = CreateRuleTool(context, registry, PolicySettings())

    summary = tool.confirmation_summary(
        name="daily", trigger_type="schedule", event_type=None, zone=None,
        cron="0 8 * * *", after_time=None, before_time=None, action_tool="test.echo", action_args={},
    )

    assert "daily" in summary
    assert "0 8 * * *" in summary


# --- automation.list_rules -------------------------------------------------

@pytest.mark.asyncio
async def test_list_rules_empty(automation_env) -> None:
    context, _registry = automation_env
    tool = ListRulesTool(context)

    result = await tool.execute()

    assert result.success
    assert result.data["rules"] == []
    assert result.message == "No automation rules exist."


@pytest.mark.asyncio
async def test_list_rules_reports_enabled_state(automation_env) -> None:
    context, _registry = automation_env
    context.store.create(AutomationRule(
        name="r1", trigger=Trigger(type=TriggerType.AMBIENT_EVENT, event_type="PERSON_ENTERED_ZONE"),
        action=Action(tool_name="test.echo", args={}), enabled=False,
    ))
    tool = ListRulesTool(context)

    result = await tool.execute()

    assert result.success
    assert result.data["rules"][0]["enabled"] is False
    assert "disabled" in result.message


# --- automation.delete_rule -------------------------------------------------

@pytest.mark.asyncio
async def test_delete_rule_removes_it(automation_env) -> None:
    context, _registry = automation_env
    rule = context.store.create(AutomationRule(
        name="r1", trigger=Trigger(type=TriggerType.AMBIENT_EVENT, event_type="PERSON_ENTERED_ZONE"),
        action=Action(tool_name="test.echo", args={}),
    ))
    tool = DeleteRuleTool(context)

    result = await tool.execute(id=rule.id)

    assert result.success
    assert context.store.get(rule.id) is None


@pytest.mark.asyncio
async def test_delete_rule_disarms_schedule_rules(automation_env) -> None:
    context, _registry = automation_env
    rule = context.store.create(AutomationRule(
        name="r1", trigger=Trigger(type=TriggerType.SCHEDULE, cron="0 8 * * *"),
        action=Action(tool_name="test.echo", args={}),
    ))
    tool = DeleteRuleTool(context)

    result = await tool.execute(id=rule.id)

    assert result.success
    assert context.engine.disarmed == [rule.id]


@pytest.mark.asyncio
async def test_delete_rule_not_found(automation_env) -> None:
    context, _registry = automation_env
    tool = DeleteRuleTool(context)

    result = await tool.execute(id="does-not-exist")

    assert not result.success
    assert result.error_code is ErrorCode.NOT_FOUND
