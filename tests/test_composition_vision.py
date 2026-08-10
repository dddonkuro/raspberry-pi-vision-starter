"""vision.* tools (Phase 7) are always registered by build_agent_runtime --
unlike calendar/email/files, there's no "unconfigured" state (SRS: the
ambient/vision layer runs off the cameras already required for this app to
work). Their EventProcessor/AmbientEventStore/VisualObservationStore
handles are unset until guardian.py wires them post-construction (see
tools/vision.py's VisionMemoryContext docstring) -- that's exercised in
test_memory_composition.py, not here.
"""
from __future__ import annotations

from vision_ai.agent.composition import build_agent_runtime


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
    )
    defaults.update(overrides)
    return type("S", (), defaults)()


def test_vision_tools_are_always_registered(tmp_path) -> None:
    components = build_agent_runtime(_settings(tmp_path), _FakeClient())
    try:
        registry = components.agent_runtime.registry
        for name in (
            "vision.current_scene", "vision.detected_objects", "vision.describe_scene",
            "vision.search_memory", "vision.recent_events",
        ):
            assert registry.get(name) is not None, name
    finally:
        components.agent_runtime.shutdown()


def test_vision_context_is_unset_until_the_caller_wires_it(tmp_path) -> None:
    components = build_agent_runtime(_settings(tmp_path), _FakeClient())
    try:
        assert components.vision_context.event_processor is None
        assert components.vision_context.ambient_store is None
        assert components.vision_context.visual_store is None
    finally:
        components.agent_runtime.shutdown()


def test_describe_scene_tool_uses_passed_camera_workers(tmp_path) -> None:
    worker = object()
    components = build_agent_runtime(_settings(tmp_path), _FakeClient(), camera_workers={"front_door": worker})
    try:
        tool = components.agent_runtime.registry.get("vision.describe_scene")
        assert tool._camera_workers == {"front_door": worker}
    finally:
        components.agent_runtime.shutdown()
