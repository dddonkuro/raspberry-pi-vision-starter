"""build_ambient_layer -- end-to-end wiring: a simulated observation
(pushed directly onto the adapter's queue, bypassing real YOLO/camera
hardware) flows through EventProcessor -> AmbientEventStore ->
EventBus -> ProactivePolicy -> on_notify, on the real AgentRuntime loop.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

import pytest

from vision_ai.agent.composition import build_agent_runtime
from vision_ai.ambient.composition import build_ambient_layer
from vision_ai.ambient.models import PerceptionObservation
from vision_ai.config import AmbientSettings, ProactiveSettings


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
            # Zero-width window -- start==end means _in_quiet_hours() is
            # always False (see proactive.py), i.e. quiet hours disabled.
            # Using a real window like 22:00-07:00 here would make this
            # test's outcome depend on the wall-clock time it happens to
            # run at (should_notify() uses real time, not a test clock,
            # since _notify_forever calls it with no explicit `now=`).
            quiet_hours_start="00:00", quiet_hours_end="00:00", min_interval_s=0, score_threshold=0.0,
        ),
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


def test_observation_flows_end_to_end_to_notification(tmp_path) -> None:
    settings = _settings(tmp_path)
    agent_components = build_agent_runtime(settings, _FakeClient())
    agent_runtime = agent_components.agent_runtime
    try:
        assistant_dir = tmp_path / "assistant"
        ambient = build_ambient_layer(settings, workers={}, agent_runtime=agent_runtime, assistant_dir=assistant_dir)

        notified = []
        ambient.on_notify = lambda event: notified.append(event)

        observation = PerceptionObservation(
            camera_id="front_door", zone="porch", track_id=1, class_name="person",
            confidence=0.9, timestamp=datetime.now(timezone.utc),
        )
        ambient.adapter.queue.put(observation)

        assert _wait_until(lambda: len(notified) == 1)
        assert notified[0].event_type == "PERSON_ENTERED_ZONE"
        assert notified[0].zone == "porch"

        # And it's actually persisted, not just passed through the bus.
        stored = ambient.event_store.query_recent()
        assert len(stored) == 1
        assert stored[0].event_type == "PERSON_ENTERED_ZONE"
    finally:
        ambient.stop()
        agent_runtime.shutdown()


def test_on_notify_unset_does_not_raise(tmp_path) -> None:
    """Before guardian.py wires on_notify (self.speaker doesn't exist yet
    at construction time -- see composition.py's module docstring), events
    must still process without error."""
    settings = _settings(tmp_path)
    agent_components = build_agent_runtime(settings, _FakeClient())
    agent_runtime = agent_components.agent_runtime
    try:
        ambient = build_ambient_layer(settings, workers={}, agent_runtime=agent_runtime, assistant_dir=tmp_path / "assistant")
        # on_notify deliberately left None.

        observation = PerceptionObservation(
            camera_id="front_door", zone="porch", track_id=1, class_name="person",
            confidence=0.9, timestamp=datetime.now(timezone.utc),
        )
        ambient.adapter.queue.put(observation)

        assert _wait_until(lambda: len(ambient.event_store.query_recent()) == 1)
    finally:
        ambient.stop()
        agent_runtime.shutdown()


def test_low_confidence_observation_never_reaches_notify(tmp_path) -> None:
    settings = _settings(tmp_path, ambient=AmbientSettings(
        min_frames=1, conf_threshold=0.9, leave_timeout_s=8, suppress_window_s=120,
        vehicle_debounce_s=60, person_classes=("person",), vehicle_classes=("car",),
        package_class=None, package_hold_s=30, package_correlation_window_s=300,
        event_retention_days=90,
    ))
    agent_components = build_agent_runtime(settings, _FakeClient())
    agent_runtime = agent_components.agent_runtime
    try:
        ambient = build_ambient_layer(settings, workers={}, agent_runtime=agent_runtime, assistant_dir=tmp_path / "assistant")
        notified = []
        ambient.on_notify = lambda event: notified.append(event)

        observation = PerceptionObservation(
            camera_id="front_door", zone="porch", track_id=1, class_name="person",
            confidence=0.1, timestamp=datetime.now(timezone.utc),  # below conf_threshold
        )
        ambient.adapter.queue.put(observation)

        time.sleep(0.3)
        assert notified == []
    finally:
        ambient.stop()
        agent_runtime.shutdown()
