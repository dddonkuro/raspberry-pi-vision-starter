"""AutomationRuleStore -- persistence for automation rules."""
from __future__ import annotations

from vision_ai.automation.models import Action, AutomationRule, Condition, Trigger, TriggerType
from vision_ai.automation.store import AutomationRuleStore


def _rule(
    *, name: str = "test rule", trigger_type: TriggerType = TriggerType.AMBIENT_EVENT,
    event_type: str | None = "PERSON_ENTERED_ZONE", zone: str | None = None,
    cron: str | None = None, condition: Condition | None = None, enabled: bool = True,
) -> AutomationRule:
    return AutomationRule(
        name=name,
        trigger=Trigger(type=trigger_type, event_type=event_type, zone=zone, cron=cron),
        condition=condition,
        action=Action(tool_name="reminder.create", args={"title": "x", "due_ts": "2026-01-01T00:00:00+00:00"}),
        enabled=enabled,
    )


def test_create_and_get_roundtrip(tmp_path) -> None:
    store = AutomationRuleStore(tmp_path)
    rule = _rule(zone="porch")
    store.create(rule)

    fetched = store.get(rule.id)
    assert fetched is not None
    assert fetched.name == "test rule"
    assert fetched.trigger.event_type == "PERSON_ENTERED_ZONE"
    assert fetched.trigger.zone == "porch"
    assert fetched.action.tool_name == "reminder.create"
    assert fetched.action.args == {"title": "x", "due_ts": "2026-01-01T00:00:00+00:00"}


def test_get_missing_returns_none(tmp_path) -> None:
    store = AutomationRuleStore(tmp_path)
    assert store.get("does-not-exist") is None


def test_condition_round_trips(tmp_path) -> None:
    store = AutomationRuleStore(tmp_path)
    rule = _rule(condition=Condition(after_time="22:00", before_time="07:00"))
    store.create(rule)

    fetched = store.get(rule.id)
    assert fetched.condition.after_time == "22:00"
    assert fetched.condition.before_time == "07:00"


def test_list_all_includes_disabled(tmp_path) -> None:
    store = AutomationRuleStore(tmp_path)
    store.create(_rule(name="a", enabled=True))
    store.create(_rule(name="b", enabled=False))

    names = {r.name for r in store.list_all()}
    assert names == {"a", "b"}


def test_list_enabled_excludes_disabled(tmp_path) -> None:
    store = AutomationRuleStore(tmp_path)
    store.create(_rule(name="a", enabled=True))
    store.create(_rule(name="b", enabled=False))

    names = {r.name for r in store.list_enabled()}
    assert names == {"a"}


def test_list_enabled_filters_by_trigger_type(tmp_path) -> None:
    store = AutomationRuleStore(tmp_path)
    store.create(_rule(name="ambient", trigger_type=TriggerType.AMBIENT_EVENT, event_type="PERSON_ENTERED_ZONE"))
    store.create(_rule(name="scheduled", trigger_type=TriggerType.SCHEDULE, event_type=None, cron="0 8 * * *"))

    ambient_only = store.list_enabled(trigger_type=TriggerType.AMBIENT_EVENT)
    assert [r.name for r in ambient_only] == ["ambient"]

    scheduled_only = store.list_enabled(trigger_type=TriggerType.SCHEDULE)
    assert [r.name for r in scheduled_only] == ["scheduled"]


def test_delete_removes_rule_and_returns_it(tmp_path) -> None:
    store = AutomationRuleStore(tmp_path)
    rule = _rule()
    store.create(rule)

    deleted = store.delete(rule.id)
    assert deleted is not None
    assert deleted.id == rule.id
    assert store.get(rule.id) is None


def test_delete_missing_returns_none(tmp_path) -> None:
    store = AutomationRuleStore(tmp_path)
    assert store.delete("does-not-exist") is None
