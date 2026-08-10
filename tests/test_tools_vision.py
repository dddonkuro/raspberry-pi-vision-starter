"""vision.* tools (VIS-001..005, Phase 7) -- unit-level, calling execute()
directly (not through ToolExecutor; that plumbing is covered generically
by test_tools_executor.py)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pytest

from vision_ai.ambient.event_processor import TrackSnapshot
from vision_ai.ambient.models import AmbientEvent
from vision_ai.memory.models import VisualObservation
from vision_ai.tools.base import ErrorCode
from vision_ai.tools.vision import (
    CurrentSceneTool,
    DescribeSceneTool,
    DetectedObjectsTool,
    RecentEventsTool,
    SearchVisualMemoryTool,
    VisionMemoryContext,
)


class _FakeEventProcessor:
    def __init__(self, tracks: list[TrackSnapshot]) -> None:
        self._tracks = tracks

    def current_tracks(self) -> list[TrackSnapshot]:
        return self._tracks


class _FakeAmbientStore:
    def __init__(self, events: list[AmbientEvent]) -> None:
        self._events = events
        self.last_call: dict | None = None

    def query_recent(self, *, limit, event_type=None, zone=None):
        self.last_call = {"limit": limit, "event_type": event_type, "zone": zone}
        events = self._events
        if event_type is not None:
            events = [e for e in events if e.event_type == event_type]
        if zone is not None:
            events = [e for e in events if e.zone == zone]
        return events[:limit]


class _FakeVisualStore:
    def __init__(self, observations: list[VisualObservation]) -> None:
        self._observations = observations
        self.last_call: dict | None = None

    def search(self, *, zone=None, object_class=None, after=None, before=None, text=None, limit=20):
        self.last_call = dict(zone=zone, object_class=object_class, after=after, before=before, text=text, limit=limit)
        return self._observations[:limit]


def _track(camera_id="front_door", zone="porch", track_id=1, class_name="person") -> TrackSnapshot:
    return TrackSnapshot(camera_id=camera_id, zone=zone, track_id=track_id, class_name=class_name, last_seen=None)


def _event(event_type="PERSON_ENTERED_ZONE", zone="porch") -> AmbientEvent:
    return AmbientEvent(
        id="evt-1", event_type=event_type, timestamp=datetime.now(timezone.utc), source="perception",
        zone=zone, entities=[{"class_name": "person", "track_id": 1}], attributes={"camera_id": "front_door"},
        confidence=0.9,
    )


def _observation() -> VisualObservation:
    now = datetime.now(timezone.utc)
    return VisualObservation(
        id="obs-1", event_id="evt-1", track_id=1, camera="front_door", zone="porch", object_class="person",
        attributes={}, caption="person seen at porch", first_ts=now, last_ts=now, thumb_path=None,
    )


# --- vision.current_scene ------------------------------------------------

@pytest.mark.asyncio
async def test_current_scene_reports_present_tracks_by_zone() -> None:
    context = VisionMemoryContext()
    context.event_processor = _FakeEventProcessor([_track(zone="porch"), _track(zone="driveway", class_name="car")])
    tool = CurrentSceneTool(context)

    result = await tool.execute()

    assert result.success
    assert result.data["zones"] == {"porch": ["person"], "driveway": ["car"]}


@pytest.mark.asyncio
async def test_current_scene_filters_by_zone() -> None:
    context = VisionMemoryContext()
    context.event_processor = _FakeEventProcessor([_track(zone="porch"), _track(zone="driveway")])
    tool = CurrentSceneTool(context)

    result = await tool.execute(zone="driveway")

    assert result.data["zones"] == {"driveway": ["person"]}


@pytest.mark.asyncio
async def test_current_scene_degrades_gracefully_when_unwired() -> None:
    tool = CurrentSceneTool(VisionMemoryContext())

    result = await tool.execute()

    assert not result.success
    assert result.error_code == ErrorCode.PROVIDER_ERROR


# --- vision.detected_objects ---------------------------------------------

@pytest.mark.asyncio
async def test_detected_objects_lists_individual_tracks() -> None:
    context = VisionMemoryContext()
    context.event_processor = _FakeEventProcessor([_track(track_id=1), _track(track_id=2, class_name="dog")])
    tool = DetectedObjectsTool(context)

    result = await tool.execute()

    assert result.success
    assert len(result.data["objects"]) == 2
    assert {o["class_name"] for o in result.data["objects"]} == {"person", "dog"}


@pytest.mark.asyncio
async def test_detected_objects_filters_by_camera_id() -> None:
    context = VisionMemoryContext()
    context.event_processor = _FakeEventProcessor([
        _track(camera_id="front_door"), _track(camera_id="backyard"),
    ])
    tool = DetectedObjectsTool(context)

    result = await tool.execute(camera_id="backyard")

    assert len(result.data["objects"]) == 1
    assert result.data["objects"][0]["camera_id"] == "backyard"


# --- vision.describe_scene -------------------------------------------------

@dataclass
class _FakeFrame:
    image: np.ndarray


class _FakeWorker:
    def __init__(self, config_id: str, zone: str, image: np.ndarray | None) -> None:
        self.config = type("C", (), {"id": config_id, "zone": zone})()
        self._image = image

    def get_latest(self):
        return _FakeFrame(self._image) if self._image is not None else None


class _FakeVisionProvider:
    def __init__(self, description: str | None) -> None:
        self.description = description
        self.calls = 0

    def describe(self, image, prompt):
        self.calls += 1
        return self.description


@pytest.mark.asyncio
async def test_describe_scene_returns_description_for_known_camera(monkeypatch) -> None:
    worker = _FakeWorker("front_door", "porch", np.zeros((4, 4, 3), dtype=np.uint8))
    tool = DescribeSceneTool(settings=object(), camera_workers={"front_door": worker})
    provider = _FakeVisionProvider("A person is standing on the porch.")
    tool._vision_provider = provider  # bypass create_vision_provider(settings)

    result = await tool.execute(camera_id="front_door")

    assert result.success
    assert result.message == "A person is standing on the porch."
    assert provider.calls == 1


@pytest.mark.asyncio
async def test_describe_scene_matches_by_zone_case_insensitively() -> None:
    worker = _FakeWorker("cam1", "Porch", np.zeros((4, 4, 3), dtype=np.uint8))
    tool = DescribeSceneTool(settings=object(), camera_workers={"cam1": worker})
    tool._vision_provider = _FakeVisionProvider("desc")

    result = await tool.execute(camera_id="porch")

    assert result.success


@pytest.mark.asyncio
async def test_describe_scene_unknown_camera_returns_not_found() -> None:
    tool = DescribeSceneTool(settings=object(), camera_workers={})

    result = await tool.execute(camera_id="nonexistent")

    assert not result.success
    assert result.error_code == ErrorCode.NOT_FOUND


@pytest.mark.asyncio
async def test_describe_scene_no_frame_available() -> None:
    worker = _FakeWorker("front_door", "porch", None)
    tool = DescribeSceneTool(settings=object(), camera_workers={"front_door": worker})

    result = await tool.execute(camera_id="front_door")

    assert not result.success
    assert result.error_code == ErrorCode.PROVIDER_ERROR


# --- vision.search_memory --------------------------------------------------

@pytest.mark.asyncio
async def test_search_memory_returns_matching_observations() -> None:
    context = VisionMemoryContext()
    context.visual_store = _FakeVisualStore([_observation()])
    tool = SearchVisualMemoryTool(context)

    result = await tool.execute(zone="porch")

    assert result.success
    assert len(result.data["observations"]) == 1
    assert "person seen at porch" in result.message


@pytest.mark.asyncio
async def test_search_memory_rejects_naive_datetime() -> None:
    context = VisionMemoryContext()
    context.visual_store = _FakeVisualStore([])
    tool = SearchVisualMemoryTool(context)

    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        tool.args_model(after="2026-01-01T00:00:00")  # no UTC offset


@pytest.mark.asyncio
async def test_search_memory_degrades_gracefully_when_unwired() -> None:
    tool = SearchVisualMemoryTool(VisionMemoryContext())

    result = await tool.execute()

    assert not result.success
    assert result.error_code == ErrorCode.PROVIDER_ERROR


# --- vision.recent_events ---------------------------------------------------

@pytest.mark.asyncio
async def test_recent_events_returns_events_from_the_ambient_store() -> None:
    context = VisionMemoryContext()
    context.ambient_store = _FakeAmbientStore([_event()])
    tool = RecentEventsTool(context)

    result = await tool.execute(zone="porch")

    assert result.success
    assert len(result.data["events"]) == 1
    assert context.ambient_store.last_call == {"limit": 20, "event_type": None, "zone": "porch"}


@pytest.mark.asyncio
async def test_recent_events_no_results_message() -> None:
    context = VisionMemoryContext()
    context.ambient_store = _FakeAmbientStore([])
    tool = RecentEventsTool(context)

    result = await tool.execute()

    assert result.success
    assert result.message == "No recent vision events found."
