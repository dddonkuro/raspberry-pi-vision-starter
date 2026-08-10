"""build_memory_layer -- end-to-end wiring: a simulated observation flows
through EventProcessor -> AmbientEventStore -> EventBus -> both
ProactivePolicy (Phase 6) AND VisualMemoryRecorder (Phase 7, an
independent second subscriber to the same "ambient" topic) -> a queryable
VisualObservationStore, on the real AgentRuntime loop.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

from vision_ai.agent.composition import build_agent_runtime
from vision_ai.ambient.composition import build_ambient_layer
from vision_ai.ambient.models import PerceptionObservation
from vision_ai.config import AmbientSettings, MemorySettings, ProactiveSettings
from vision_ai.memory.composition import build_memory_layer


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


def test_observation_flows_end_to_end_to_visual_memory(tmp_path) -> None:
    settings = _settings(tmp_path)
    agent_components = build_agent_runtime(settings, _FakeClient())
    agent_runtime = agent_components.agent_runtime
    try:
        assistant_dir = tmp_path / "assistant"
        ambient = build_ambient_layer(settings, workers={}, agent_runtime=agent_runtime, assistant_dir=assistant_dir)
        memory = build_memory_layer(settings, {}, ambient, agent_runtime, assistant_dir)

        observation = PerceptionObservation(
            camera_id="front_door", zone="porch", track_id=1, class_name="person",
            confidence=0.9, timestamp=datetime.now(timezone.utc),
        )
        ambient.adapter.queue.put(observation)

        assert _wait_until(lambda: len(memory.store.search()) == 1)
        stored = memory.store.search()[0]
        assert stored.zone == "porch"
        assert stored.object_class == "person"
        assert stored.caption == "person seen at porch"

        # Proactive's own subscriber still got it too -- the two are
        # independent queues off the same bus, not one replacing the other.
        assert len(ambient.event_store.query_recent()) == 1
    finally:
        memory.stop()
        ambient.stop()
        agent_runtime.shutdown()


def test_memory_layer_stop_does_not_raise(tmp_path) -> None:
    settings = _settings(tmp_path)
    agent_components = build_agent_runtime(settings, _FakeClient())
    agent_runtime = agent_components.agent_runtime
    try:
        assistant_dir = tmp_path / "assistant"
        ambient = build_ambient_layer(settings, workers={}, agent_runtime=agent_runtime, assistant_dir=assistant_dir)
        memory = build_memory_layer(settings, {}, ambient, agent_runtime, assistant_dir)
        memory.stop()
        ambient.stop()
    finally:
        agent_runtime.shutdown()
