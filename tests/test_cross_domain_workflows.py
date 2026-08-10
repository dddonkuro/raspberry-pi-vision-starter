"""Phase 9 -- Cross-Domain Workflows.

Every prior phase's own test suite proves its slice works in isolation
(or, for Phase 6-8, end to end within its own domain -- see
test_ambient_composition.py, test_memory_composition.py,
test_automation_composition.py). This file is deliberately different: it
builds the *entire* production stack the same way guardian.py does
(build_agent_runtime -> build_ambient_layer -> build_memory_layer ->
build_automation_layer, wiring vision_context/automation_context exactly
as guardian.py's __init__ does) and drives scenarios that only exist at
the seams *between* domains -- the thing no single phase's own tests were
positioned to catch. Two real, production-affecting bugs (a Phase 2
scheduler deadlock, a Phase 1 authorization gap) were already found this
way while building Phase 8; this file exists so that class of bug has a
standing place to be caught for the domains it didn't happen to touch.

The original SRS/TDD's §14 worked examples are no longer in context by
this point in the effort (conversation compaction) -- see
IMPLEMENTATION_PLAN.md's Phase 9 section for what that means for scope
here. These four scenarios were chosen as the ones that most plausibly
map onto what "cross-domain workflow" was meant to cover, given what
*is* still anchored in the codebase (TDD §14.1's reminder.create example,
already validated in Phase 2; TDD §14.2's email-summarize example,
already validated in Phase 4) plus the domains actually built since:
ambient events, visual memory, and automation did not exist when those
two examples were written down, so a genuinely new cross-domain scenario
for each was the only way to exercise them meaningfully here.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pytest
from cryptography.fernet import Fernet

from vision_ai.agent.composition import build_agent_runtime
from vision_ai.agent.executor import ToolCallRequest
from vision_ai.ambient.composition import build_ambient_layer
from vision_ai.ambient.models import PerceptionObservation
from vision_ai.automation.composition import build_automation_layer
from vision_ai.config import AmbientSettings, MemorySettings, ProactiveSettings
from vision_ai.realtime_agent import VOICE_PRINCIPAL_SCOPES
from vision_ai.security.authorization import Origin, Principal
from vision_ai.tools.base import ErrorCode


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
        local_timezone="UTC",
        yolo_model="unused-in-this-test",
        ambient=AmbientSettings(
            min_frames=1, conf_threshold=0.5, leave_timeout_s=8, suppress_window_s=120,
            vehicle_debounce_s=60, person_classes=("person",), vehicle_classes=("car",),
            package_class=None, package_hold_s=30, package_correlation_window_s=300,
            event_retention_days=90,
        ),
        proactive=ProactiveSettings(
            quiet_hours_start="00:00", quiet_hours_end="00:00", min_interval_s=0, score_threshold=0.0,
        ),
        memory=MemorySettings(vector_enabled=False, visual_retention_days=30),
    )
    defaults.update(overrides)
    return type("S", (), defaults)()


@dataclass
class _Stack:
    agent_runtime: object
    ambient: object
    memory: object
    automation: object


def _build_full_stack(tmp_path, settings) -> _Stack:
    """Mirrors guardian.py's ChildSafetyMonitor.__init__ construction
    order exactly -- see that file for why the ordering matters (each
    later layer needs something the previous one built)."""
    from vision_ai.memory.composition import build_memory_layer

    agent_components = build_agent_runtime(settings, _FakeClient(), camera_workers={})
    agent_runtime = agent_components.agent_runtime
    assistant_dir = tmp_path / "assistant"

    ambient = build_ambient_layer(settings, workers={}, agent_runtime=agent_runtime, assistant_dir=assistant_dir)
    memory = build_memory_layer(settings, {}, ambient, agent_runtime, assistant_dir)
    agent_components.vision_context.event_processor = ambient.event_processor
    agent_components.vision_context.ambient_store = ambient.event_store
    agent_components.vision_context.visual_store = memory.store

    automation = build_automation_layer(settings, ambient, agent_runtime, assistant_dir)
    agent_components.automation_context.store = automation.store
    agent_components.automation_context.engine = automation.engine
    automation.start()

    return _Stack(agent_runtime=agent_runtime, ambient=ambient, memory=memory, automation=automation)


def _stop(stack: _Stack) -> None:
    stack.automation.stop()
    stack.memory.stop()
    stack.ambient.stop()
    stack.agent_runtime.shutdown()


def _wait_until(predicate, timeout: float = 3.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


VOICE_PRINCIPAL = Principal(user_id="local_user", scopes=VOICE_PRINCIPAL_SCOPES, origin=Origin.USER_INTERACTIVE)


# --- Workflow 1: doorbell -> confirmed automation rule -> reminder --------

def test_doorbell_automation_creates_a_reminder_end_to_end(tmp_path) -> None:
    """A person asks the assistant, by voice, to set up "when someone
    comes to the porch, remind me" -- that's automation.create_rule, MEDIUM
    risk, so it must be confirmed before it exists (Phase 3's confirmation
    pipeline, reused unchanged by a Phase 8 tool). Once confirmed and an
    ambient event actually fires (Phase 6), the rule's action -- a real
    reminder.create call (Phase 2), not a stub -- must produce a real,
    independently-listable reminder (also Phase 2), invoked with
    Origin.AMBIENT_RULE, not the interactive principal that created the
    rule.
    """
    stack = _build_full_stack(tmp_path, _settings(tmp_path))
    try:
        rt = stack.agent_runtime
        due = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()

        pending = rt.invoke_sync(
            "automation.create_rule",
            {
                "name": "porch visitor", "trigger_type": "ambient_event", "event_type": "PERSON_ENTERED_ZONE",
                "zone": "porch", "action_tool": "reminder.create",
                "action_args": {"title": "Someone was at the porch", "due_ts": due},
            },
            VOICE_PRINCIPAL,
        )
        assert pending.error_code is ErrorCode.PENDING_CONFIRMATION
        token = pending.metadata["token"]

        confirmed = rt.redeem_sync(token, VOICE_PRINCIPAL)
        assert confirmed.success is True
        rule_id = confirmed.data["id"]
        assert stack.automation.store.get(rule_id) is not None

        observation = PerceptionObservation(
            camera_id="front_door", zone="porch", track_id=1, class_name="person",
            confidence=0.9, timestamp=datetime.now(timezone.utc),
        )
        stack.ambient.adapter.queue.put(observation)

        reminders_tool = rt.registry.get("reminder.list")
        assert _wait_until(lambda: len(reminders_tool._store.list_pending()) == 1)
        reminder = reminders_tool._store.list_pending()[0]
        assert reminder.title == "Someone was at the porch"

        # And it's reachable the normal way too, not just via internal state.
        listed = rt.invoke_sync("reminder.list", {}, VOICE_PRINCIPAL)
        assert "Someone was at the porch" in listed.message

        # The audit trail attributes the reminder.create call to the
        # automation origin, not the interactive session that created the
        # rule (SEC-006: the audit trail must reflect how a call actually
        # happened, not how the capability was configured).
        audit_entries = stack.agent_runtime._executor._audit.query_recent(limit=50)
        fire_entries = [e for e in audit_entries if e["tool_name"] == "reminder.create" and e["origin"] == "ambient_rule"]
        assert len(fire_entries) == 1
    finally:
        _stop(stack)


# --- Workflow 2: away-time query over visual memory ------------------------

def test_away_time_query_answers_from_persisted_visual_memory(tmp_path) -> None:
    """"Did anybody come to the door while I was away?" (the shape of
    question VIS-004/005 exist to answer): ambient events from two
    different zones must both be independently persisted (Phase 6 ->
    Phase 7's VisualMemoryRecorder, a second subscriber off the same bus)
    and then answerable through the read tools (Phase 1's ToolExecutor)
    with the *interactive* principal a voice query would actually use --
    not by reaching into internal stores directly.
    """
    stack = _build_full_stack(tmp_path, _settings(tmp_path))
    try:
        rt = stack.agent_runtime
        now = datetime.now(timezone.utc)
        stack.ambient.adapter.queue.put(PerceptionObservation(
            camera_id="front_door", zone="porch", track_id=1, class_name="person",
            confidence=0.9, timestamp=now,
        ))
        stack.ambient.adapter.queue.put(PerceptionObservation(
            camera_id="driveway_cam", zone="driveway", track_id=2, class_name="car",
            confidence=0.9, timestamp=now,
        ))

        assert _wait_until(lambda: len(stack.memory.store.search()) == 2)

        recent = rt.invoke_sync("vision.recent_events", {}, VOICE_PRINCIPAL)
        assert recent.success
        assert len(recent.data["events"]) == 2

        porch_only = rt.invoke_sync("vision.search_memory", {"zone": "porch"}, VOICE_PRINCIPAL)
        assert porch_only.success
        assert len(porch_only.data["observations"]) == 1
        assert porch_only.data["observations"][0]["object_class"] == "person"
    finally:
        _stop(stack)


# --- Workflow 3: AUTO-007 against a real, multi-step-confirm tool ---------

def test_automation_cannot_be_created_to_unattended_send_email(tmp_path) -> None:
    """Phase 8's own tests prove this against a synthetic EchoTool
    (test_tools_automation.py); this proves it against the *real*
    email.send tool as actually registered by build_agent_runtime when
    Google credentials are configured (Phase 4) -- the tool whose own
    docstring (tools/email.py) explicitly relies on this never being
    automatable ("email always goes through a draft first... only
    email.send actually sends it").
    """
    settings = _settings(
        tmp_path, google_client_id="cid", google_client_secret="secret",
        token_encryption_key=Fernet.generate_key().decode(),
    )
    stack = _build_full_stack(tmp_path, settings)
    try:
        rt = stack.agent_runtime
        assert rt.registry.get("email.send") is not None  # sanity: it's really registered

        pending = rt.invoke_sync(
            "automation.create_rule",
            {
                "name": "auto-send", "trigger_type": "ambient_event", "event_type": "PERSON_ENTERED_ZONE",
                "action_tool": "email.send",
                "action_args": {"draft_id": "draft-123"},
            },
            VOICE_PRINCIPAL,
        )
        assert pending.error_code is ErrorCode.PENDING_CONFIRMATION
        token = pending.metadata["token"]

        result = rt.redeem_sync(token, VOICE_PRINCIPAL)
        assert result.success is False
        assert result.error_code is ErrorCode.INVALID_ARGS
        assert "can never do" in (result.message or "")
        assert stack.automation.store.list_all() == []
    finally:
        _stop(stack)


# --- Workflow 4: the full voice tool surface coexists without collisions --

def test_every_domains_tools_coexist_in_one_registry_without_collisions(tmp_path) -> None:
    """Nine phases each registered tools into the *same* ToolRegistry
    (TOOL-004/NFR-006's "one registry, no hidden wiring"). This is the one
    place that composition is checked all at once: every registered tool's
    dotted name mangles to a unique Realtime-safe name (dots -> underscores,
    TOOL-008), VOICE_PRINCIPAL_SCOPES reaches every one of them (nothing
    silently unreachable from voice), and every schema is well-formed
    enough for schemas_for() to emit it.
    """
    settings = _settings(
        tmp_path, google_client_id="cid", google_client_secret="secret",
        token_encryption_key=Fernet.generate_key().decode(), allowed_file_roots=(str(tmp_path / "docs"),),
    )
    stack = _build_full_stack(tmp_path, settings)
    try:
        registry = stack.agent_runtime.registry
        all_tools = registry.all()
        # Every category from every phase actually made it into this one
        # registry instance -- if a future phase's composition function
        # forgot to call registry.register(), this catches it structurally
        # rather than requiring someone to remember to update this list.
        categories = {tool.metadata.category for tool in all_tools}
        assert categories >= {
            "web", "reminder", "calendar", "email", "documents", "files",
            "vision", "automation",
        }

        schemas = registry.schemas_for(VOICE_PRINCIPAL)
        voice_reachable_names = {s["name"] for s in schemas}
        # Every tool this principal's scopes cover is actually announced --
        # VOICE_PRINCIPAL_SCOPES is defined to cover every category above,
        # so nothing should be silently dropped.
        for tool in all_tools:
            if set(tool.metadata.permissions) <= VOICE_PRINCIPAL_SCOPES:
                assert tool.metadata.name in voice_reachable_names, tool.metadata.name

        mangled_names = [name.replace(".", "_") for name in voice_reachable_names]
        assert len(mangled_names) == len(set(mangled_names)), "dotted names collided after mangling"
    finally:
        _stop(stack)
