"""Automation domain model validation (Trigger/Condition/AutomationRule)."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from vision_ai.automation.models import Action, AutomationRule, Condition, Trigger, TriggerType


def test_ambient_event_trigger_requires_event_type() -> None:
    with pytest.raises(ValidationError):
        Trigger(type=TriggerType.AMBIENT_EVENT, event_type=None)


def test_ambient_event_trigger_accepts_event_type_with_no_zone() -> None:
    trigger = Trigger(type=TriggerType.AMBIENT_EVENT, event_type="PERSON_ENTERED_ZONE")
    assert trigger.zone is None


def test_schedule_trigger_requires_cron() -> None:
    with pytest.raises(ValidationError):
        Trigger(type=TriggerType.SCHEDULE, cron=None)


def test_schedule_trigger_accepts_cron() -> None:
    trigger = Trigger(type=TriggerType.SCHEDULE, cron="0 8 * * *")
    assert trigger.cron == "0 8 * * *"


def test_automation_rule_generates_id_and_created_ts() -> None:
    rule = AutomationRule(
        name="test rule",
        trigger=Trigger(type=TriggerType.AMBIENT_EVENT, event_type="PERSON_ENTERED_ZONE"),
        action=Action(tool_name="reminder.create", args={"title": "x", "due_ts": "2026-01-01T00:00:00+00:00"}),
    )
    assert rule.id
    assert rule.created_ts is not None
    assert rule.enabled is True


def test_condition_defaults_to_none_restriction() -> None:
    condition = Condition()
    assert condition.after_time is None
    assert condition.before_time is None
