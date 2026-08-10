"""build_automation_layer -- end-to-end wiring: a simulated perception
observation flows through EventProcessor -> AmbientEventStore -> EventBus
-> AutomationEngine (a fourth independent subscriber, alongside
AmbientEventStore/ProactivePolicy from Phase 6 and VisualMemoryRecorder
from Phase 7) -> a real registered reminder.create tool call, on the real
AgentRuntime loop. Proves the whole trigger -> policy -> tool chain works
end to end against an actual action tool, not just a test EchoTool (see
test_automation_engine.py for the more granular, EchoTool-based unit
tests).
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

from vision_ai.agent.composition import build_agent_runtime
from vision_ai.ambient.composition import build_ambient_layer
from vision_ai.ambient.models import PerceptionObservation
from vision_ai.automation.composition import build_automation_layer
from vision_ai.automation.models import Action, AutomationRule, Trigger, TriggerType
from vision_ai.config import AmbientSettings, MemorySettings, ProactiveSettings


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


def _wait_until(predicate, timeout: float = 3.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


def test_ambient_event_triggers_a_real_reminder_create_action(tmp_path) -> None:
    settings = _settings(tmp_path)
    agent_components = build_agent_runtime(settings, _FakeClient())
    agent_runtime = agent_components.agent_runtime
    try:
        assistant_dir = tmp_path / "assistant"
        ambient = build_ambient_layer(settings, workers={}, agent_runtime=agent_runtime, assistant_dir=assistant_dir)
        automation = build_automation_layer(settings, ambient, agent_runtime, assistant_dir)
        automation.store.create(AutomationRule(
            name="package reminder",
            trigger=Trigger(type=TriggerType.AMBIENT_EVENT, event_type="PERSON_ENTERED_ZONE", zone="porch"),
            action=Action(tool_name="reminder.create", args={
                "title": "Someone was at the porch", "due_ts": "2027-01-01T00:00:00+00:00",
            }),
        ))

        observation = PerceptionObservation(
            camera_id="front_door", zone="porch", track_id=1, class_name="person",
            confidence=0.9, timestamp=datetime.now(timezone.utc),
        )
        ambient.adapter.queue.put(observation)

        reminder_store = agent_components.agent_runtime.registry.get("reminder.list")._store
        assert _wait_until(lambda: len(reminder_store.list_pending()) == 1)
        assert reminder_store.list_pending()[0].title == "Someone was at the porch"
    finally:
        automation.stop()
        ambient.stop()
        agent_runtime.shutdown()


def test_automation_layer_stop_does_not_raise(tmp_path) -> None:
    settings = _settings(tmp_path)
    agent_components = build_agent_runtime(settings, _FakeClient())
    agent_runtime = agent_components.agent_runtime
    try:
        assistant_dir = tmp_path / "assistant"
        ambient = build_ambient_layer(settings, workers={}, agent_runtime=agent_runtime, assistant_dir=assistant_dir)
        automation = build_automation_layer(settings, ambient, agent_runtime, assistant_dir)
        automation.start()
        automation.stop()
        ambient.stop()
    finally:
        agent_runtime.shutdown()
