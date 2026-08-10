"""Automation tools (Phase 8): let the model define rules that invoke an
existing tool when an ambient event or schedule fires, unattended.

``automation.create_rule`` is MEDIUM risk / ``requires_confirmation=True``,
matching the calendar/email-write precedent (SRS §10.2's risk table) --
creating a standing, recurring, autonomous trigger is at least as
consequential as a single calendar event, arguably more so (the user can
forget it exists). ``automation.list_rules`` is LOW/read-only.
``automation.delete_rule`` is LOW/no-confirm, matching ``reminder.cancel``'s
precedent -- deleting a rule is safe and easily reversible (recreate it).

**Action-tool eligibility is checked inside ``execute()``, after
confirmation, not before.** ``ToolExecutor``'s nine-stage pipeline has no
hook for tool-specific validation that runs *before* the CONFIRM stage
(only the generic ``args_model`` validation at stage 2 does), and adding
one just for this tool's convenience would contradict the
declarative-metadata-over-special-cases principle this framework has
followed since Phase 1. So a rule whose action tool could never actually
run unattended (AUTO-007: it requires confirmation, or is HIGH/CRITICAL
risk) is still rejected with a clear, specific error -- just one step
later than ideal, after the user has already confirmed creating it. A
minor UX rough edge, not a correctness or security gap: AUTO-007 would
deny that action at fire time regardless of whether this check ran at all.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal

from apscheduler.triggers.cron import CronTrigger
from pydantic import Field, ValidationError, model_validator

from ..automation.engine import AUTOMATION_PRINCIPAL_SCOPES
from ..automation.models import Action, AutomationRule, Condition, Trigger, TriggerType
from ..security.authorization import Decision, Origin, Principal, PolicySettings, check
from .base import AssistantTool, ErrorCode, RiskLevel, ToolArgs, ToolMetadata, ToolResult
from .timeutil import validate_hhmm

if TYPE_CHECKING:
    from ..automation.engine import AutomationEngine
    from ..automation.store import AutomationRuleStore
    from .registry import ToolRegistry

LOGGER = logging.getLogger(__name__)


class AutomationContext:
    """Late-bound handle to the ``AutomationRuleStore``/``AutomationEngine``
    these tools need. Unset (``None``) at tool-registration time -- the
    automation layer is built *after* ``build_agent_runtime`` returns (it
    needs the ``AgentRuntime`` that function builds, and the ambient event
    bus, built after that) -- same late-binding shape as
    ``tools/vision.py``'s ``VisionMemoryContext``; see that module's
    docstring. ``guardian.py`` fills these in right after
    ``build_automation_layer`` runs.
    """

    def __init__(self) -> None:
        self.store: "AutomationRuleStore | None" = None
        self.engine: "AutomationEngine | None" = None


def _describe_trigger(trigger: Trigger) -> str:
    if trigger.type is TriggerType.AMBIENT_EVENT:
        zone_part = f" in {trigger.zone}" if trigger.zone else ""
        return f"{trigger.event_type}{zone_part}"
    return f"schedule '{trigger.cron}'"


class CreateRuleArgs(ToolArgs):
    name: str
    trigger_type: Literal["ambient_event", "schedule"]
    event_type: str | None = None
    zone: str | None = None
    cron: str | None = None
    after_time: str | None = None
    before_time: str | None = None
    action_tool: str
    action_args: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_trigger_fields(self) -> "CreateRuleArgs":
        if self.trigger_type == "ambient_event" and not self.event_type:
            raise ValueError("event_type is required when trigger_type is 'ambient_event'.")
        if self.trigger_type == "schedule":
            if not self.cron:
                raise ValueError("cron is required when trigger_type is 'schedule'.")
            try:
                CronTrigger.from_crontab(self.cron)
            except Exception as exc:
                raise ValueError(f"cron must be a valid 5-field crontab expression: {exc}") from exc
        if self.after_time is not None:
            validate_hhmm(self.after_time)
        if self.before_time is not None:
            validate_hhmm(self.before_time)
        return self


class CreateRuleTool(AssistantTool):
    args_model = CreateRuleArgs

    def __init__(self, context: AutomationContext, registry: "ToolRegistry", policy: PolicySettings) -> None:
        self._context = context
        self._registry = registry
        self._policy = policy
        self.metadata = ToolMetadata(
            name="automation.create_rule",
            description=(
                "Create an automation rule: when an ambient event happens (optionally "
                "scoped to a zone) or on a cron schedule, automatically call an "
                "existing tool with fixed arguments -- no confirmation happens at fire "
                "time, so only tools that don't require confirmation (e.g. "
                "reminder.create) can actually run this way; calendar/email writes "
                "will be rejected as an action since they always need a person to "
                "approve them."
            ),
            category="automation",
            read_only=False,
            requires_confirmation=True,
            permissions=("automation.write",),
            risk_level=RiskLevel.MEDIUM,
            timeout_s=5.0,
        )

    def confirmation_summary(self, **kwargs: Any) -> str:
        trigger_desc = (
            f"{kwargs['event_type']}" + (f" in {kwargs['zone']}" if kwargs.get("zone") else "")
            if kwargs["trigger_type"] == "ambient_event"
            else f"schedule '{kwargs['cron']}'"
        )
        return f"Create automation rule '{kwargs['name']}': when {trigger_desc}, run {kwargs['action_tool']}?"

    async def execute(
        self,
        name: str,
        trigger_type: str,
        action_tool: str,
        event_type: str | None = None,
        zone: str | None = None,
        cron: str | None = None,
        after_time: str | None = None,
        before_time: str | None = None,
        action_args: dict[str, Any] | None = None,
    ) -> ToolResult:
        if self._context.store is None or self._context.engine is None:
            return ToolResult(
                success=False, message="Automations aren't available right now.",
                error_code=ErrorCode.PROVIDER_ERROR,
            )

        action_args = action_args or {}
        action = self._registry.get(action_tool)
        if action is None:
            return ToolResult(
                success=False, message=f"Unknown tool '{action_tool}' -- can't use it as an automation action.",
                error_code=ErrorCode.NOT_FOUND,
            )

        try:
            validated_action_args = action.args_model(**action_args).model_dump()
        except ValidationError as exc:
            return ToolResult(
                success=False, message=f"Invalid arguments for '{action_tool}': {exc}",
                error_code=ErrorCode.INVALID_ARGS,
            )

        automation_principal = Principal(
            user_id="automation", scopes=AUTOMATION_PRINCIPAL_SCOPES, origin=Origin.AMBIENT_RULE
        )
        decision = check(automation_principal, action.metadata, self._policy)
        if decision.decision is not Decision.ALLOW:
            return ToolResult(
                success=False,
                message=(
                    f"'{action_tool}' can't be used as an automation action: it always needs a "
                    "person to approve it, which an unattended rule can never do."
                ),
                error_code=ErrorCode.INVALID_ARGS,
            )

        trigger = Trigger(type=TriggerType(trigger_type), event_type=event_type, zone=zone, cron=cron)
        condition = (
            Condition(after_time=after_time, before_time=before_time)
            if (after_time is not None or before_time is not None)
            else None
        )
        rule = AutomationRule(
            name=name, trigger=trigger, condition=condition,
            action=Action(tool_name=action_tool, args=validated_action_args),
        )
        self._context.store.create(rule)
        if trigger.type is TriggerType.SCHEDULE:
            await self._context.engine.arm_schedule(rule)

        return ToolResult(
            success=True, data={"id": rule.id},
            message=f"Automation rule '{name}' created: when {_describe_trigger(trigger)}, run {action_tool}.",
        )


class ListRulesArgs(ToolArgs):
    pass


class ListRulesTool(AssistantTool):
    args_model = ListRulesArgs

    def __init__(self, context: AutomationContext) -> None:
        self._context = context
        self.metadata = ToolMetadata(
            name="automation.list_rules",
            description="List all automation rules, including disabled ones.",
            category="automation",
            read_only=True,
            requires_confirmation=False,
            permissions=("automation.read",),
            risk_level=RiskLevel.LOW,
            timeout_s=5.0,
        )

    async def execute(self) -> ToolResult:
        if self._context.store is None:
            return ToolResult(
                success=False, message="Automations aren't available right now.",
                error_code=ErrorCode.PROVIDER_ERROR,
            )

        rules = self._context.store.list_all()
        data = [
            {
                "id": r.id, "name": r.name, "trigger": _describe_trigger(r.trigger),
                "action_tool": r.action.tool_name, "enabled": r.enabled,
            }
            for r in rules
        ]
        if not rules:
            return ToolResult(success=True, data={"rules": data}, message="No automation rules exist.")

        message = "; ".join(
            f"{r.name} ({'enabled' if r.enabled else 'disabled'}): {_describe_trigger(r.trigger)} -> {r.action.tool_name}"
            for r in rules
        )
        return ToolResult(success=True, data={"rules": data}, message=message)


class DeleteRuleArgs(ToolArgs):
    id: str


class DeleteRuleTool(AssistantTool):
    args_model = DeleteRuleArgs

    def __init__(self, context: AutomationContext) -> None:
        self._context = context
        self.metadata = ToolMetadata(
            name="automation.delete_rule",
            description="Delete an automation rule so it will never fire again.",
            category="automation",
            read_only=False,
            requires_confirmation=False,
            permissions=("automation.write",),
            risk_level=RiskLevel.LOW,
            timeout_s=5.0,
        )

    async def execute(self, id: str) -> ToolResult:
        if self._context.store is None or self._context.engine is None:
            return ToolResult(
                success=False, message="Automations aren't available right now.",
                error_code=ErrorCode.PROVIDER_ERROR,
            )

        rule = self._context.store.delete(id)
        if rule is None:
            return ToolResult(
                success=False, message="No automation rule with that ID was found.",
                error_code=ErrorCode.NOT_FOUND,
            )
        if rule.trigger.type is TriggerType.SCHEDULE:
            await self._context.engine.disarm_schedule(id)
        return ToolResult(success=True, message=f"Automation rule '{rule.name}' deleted.")
