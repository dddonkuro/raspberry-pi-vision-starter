"""Automation rule domain model.

An ``AutomationRule`` is Trigger + optional Condition + Action:
*Trigger* decides **when** a rule is even considered (an ambient event
type, optionally scoped to a zone; or a cron schedule). *Condition* is an
optional extra guard evaluated at fire time, kept deliberately minimal --
a local time-of-day window -- since this system has no smart-home device
state to condition on (no lights/locks/thermostats exist anywhere in this
codebase; see CURRENT_ARCHITECTURE.md). *Action* names an existing
registered tool and a fixed set of arguments to call it with.

**Action args are static, decided at rule-creation time.** There is no
templating from the triggering event's own fields (e.g. a rule can't say
"remind me to bring in the package that arrived at {zone}" with the zone
filled in from whichever event actually fired) -- the model authors the
rule once, before any matching event exists, so it can't know those
values in advance anyway. Adding a template-expression language (and its
own injection-safety review) for a phase whose job is proving the
trigger -> action pipeline works end to end is more than this phase needs
(CA-005); worth reconsidering only if a concrete cross-domain workflow in
Phase 9 actually needs it.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class TriggerType(StrEnum):
    AMBIENT_EVENT = "ambient_event"
    SCHEDULE = "schedule"


class Trigger(BaseModel):
    type: TriggerType
    # ambient_event: one of the ambient/event_processor.py event types
    # (PERSON_ENTERED_ZONE, PERSON_LEFT_ZONE, VEHICLE_ARRIVED,
    # PACKAGE_DELIVERED) -- not validated against that closed set here
    # (event_processor.py owns it and could grow new types) since a typo'd
    # event_type just means the rule quietly never matches, not a security
    # or correctness hazard; caught in practice via vision.recent_events
    # showing what event types actually occur.
    event_type: str | None = None
    zone: str | None = None  # ambient_event only -- unset matches any zone
    cron: str | None = None  # schedule only -- 5-field crontab expression

    @model_validator(mode="after")
    def _fields_match_type(self) -> "Trigger":
        if self.type is TriggerType.AMBIENT_EVENT and not self.event_type:
            raise ValueError("event_type is required for an ambient_event trigger.")
        if self.type is TriggerType.SCHEDULE and not self.cron:
            raise ValueError("cron is required for a schedule trigger.")
        return self


class Condition(BaseModel):
    """A local time-of-day window (``Settings.local_timezone``) the fired
    trigger must also fall within -- the one generically useful condition
    available without any device state to query (see module docstring).
    Unset fields mean no restriction on that bound; wraps midnight the
    same way ``ambient/proactive.py``'s quiet-hours window does (e.g.
    after_time="22:00", before_time="07:00" means "at night").
    """

    after_time: str | None = None  # "HH:MM"
    before_time: str | None = None  # "HH:MM"


class Action(BaseModel):
    tool_name: str  # dotted registry name, e.g. "reminder.create"
    args: dict[str, Any] = Field(default_factory=dict)


class AutomationRule(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    trigger: Trigger
    condition: Condition | None = None
    action: Action
    enabled: bool = True
    created_ts: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
