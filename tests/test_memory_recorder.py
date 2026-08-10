"""VisualMemoryRecorder -- AmbientEvent -> VisualObservation (MEM-004)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pytest

from vision_ai.ambient.models import AmbientEvent
from vision_ai.memory.recorder import VisualMemoryRecorder
from vision_ai.memory.visual_store import VisualObservationStore


def _event(
    *, event_type: str = "PERSON_ENTERED_ZONE", zone: str = "porch", camera_id: str = "front_door",
    track_id: int | None = 1, class_name: str = "person",
) -> AmbientEvent:
    return AmbientEvent(
        id="evt-1", event_type=event_type, timestamp=datetime.now(timezone.utc), source="perception",
        zone=zone, entities=[{"class_name": class_name, "track_id": track_id}],
        attributes={"camera_id": camera_id}, confidence=0.9,
    )


def test_record_creates_visual_observation_from_event(tmp_path) -> None:
    store = VisualObservationStore(tmp_path)
    recorder = VisualMemoryRecorder(store, camera_workers={}, snapshot_dir=tmp_path / "snaps")

    recorder._record(_event())

    results = store.search()
    assert len(results) == 1
    obs = results[0]
    assert obs.event_id == "evt-1"
    assert obs.track_id == 1
    assert obs.camera == "front_door"
    assert obs.zone == "porch"
    assert obs.object_class == "person"
    assert obs.caption == "person seen at porch"
    assert obs.thumb_path is None  # no camera worker configured


def test_caption_falls_back_for_unknown_event_type(tmp_path) -> None:
    store = VisualObservationStore(tmp_path)
    recorder = VisualMemoryRecorder(store, camera_workers={}, snapshot_dir=None)

    recorder._record(_event(event_type="SOMETHING_NEW", zone="garage"))

    obs = store.search()[0]
    assert obs.caption == "something new at garage"


def test_record_handles_missing_zone_gracefully(tmp_path) -> None:
    store = VisualObservationStore(tmp_path)
    recorder = VisualMemoryRecorder(store, camera_workers={}, snapshot_dir=None)

    recorder._record(_event(zone=None))

    obs = store.search()[0]
    assert obs.caption == "person seen at an unknown area"


@dataclass
class _FakeFrame:
    image: np.ndarray


class _FakeCameraWorker:
    def __init__(self, image: np.ndarray | None) -> None:
        self._image = image

    def get_latest(self):
        return _FakeFrame(self._image) if self._image is not None else None


def test_thumbnail_saved_when_camera_worker_has_a_frame(tmp_path) -> None:
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    store = VisualObservationStore(tmp_path)
    recorder = VisualMemoryRecorder(
        store, camera_workers={"front_door": _FakeCameraWorker(image)}, snapshot_dir=tmp_path / "snaps"
    )

    recorder._record(_event())

    obs = store.search()[0]
    assert obs.thumb_path is not None
    assert (tmp_path / "snaps" / "evt-1.jpg").exists()


def test_thumbnail_skipped_when_camera_has_no_frame(tmp_path) -> None:
    store = VisualObservationStore(tmp_path)
    recorder = VisualMemoryRecorder(
        store, camera_workers={"front_door": _FakeCameraWorker(None)}, snapshot_dir=tmp_path / "snaps"
    )

    recorder._record(_event())

    assert store.search()[0].thumb_path is None


@pytest.mark.asyncio
async def test_run_forever_records_from_queue_and_keeps_going_on_errors() -> None:
    import asyncio

    class _ExplodingStore:
        def record(self, observation):
            raise RuntimeError("boom")

    recorder = VisualMemoryRecorder(_ExplodingStore(), camera_workers={}, snapshot_dir=None)
    queue: "asyncio.Queue" = asyncio.Queue()
    await queue.put(_event())

    task = asyncio.create_task(recorder.run_forever(queue))
    await asyncio.sleep(0.05)  # let it drain the one item without raising
    assert not task.done()
    task.cancel()
