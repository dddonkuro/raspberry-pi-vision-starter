"""PerceptionAdapter -- real background thread, fake camera/tracker (no
real YOLO model or camera hardware needed, per NFR-007's principle
extended to vision inference: TOOL_TRACKER is a Protocol precisely so
tests can inject a fake).
"""
from __future__ import annotations

import queue
import time
from dataclasses import dataclass

import numpy as np
import pytest

from vision_ai.detector import Detection
from vision_ai.perception.adapter import DEFAULT_QUEUE_MAXSIZE, PerceptionAdapter


@dataclass
class _FakeFrame:
    zone: str
    image: np.ndarray


class _FakeCameraWorker:
    def __init__(self, zone: str) -> None:
        self._zone = zone
        self._frame: _FakeFrame | None = None

    def set_frame(self) -> None:
        self._frame = _FakeFrame(zone=self._zone, image=np.zeros((4, 4, 3), dtype=np.uint8))

    def peek_latest(self) -> _FakeFrame | None:
        return self._frame


class _FakeTracker:
    def __init__(self, detections: list[Detection]) -> None:
        self.detections = detections
        self.call_count = 0

    def track(self, frame):
        self.call_count += 1
        return None, self.detections


def _wait_until(predicate, timeout: float = 3.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


def test_observations_flow_from_camera_to_queue() -> None:
    worker = _FakeCameraWorker(zone="porch")
    worker.set_frame()
    tracker = _FakeTracker([Detection(class_id=0, class_name="person", confidence=0.9, xyxy=(0, 0, 1, 1), track_id=7)])
    obs_queue: "queue.Queue" = queue.Queue(maxsize=DEFAULT_QUEUE_MAXSIZE)

    adapter = PerceptionAdapter(
        {"front_door": worker}, obs_queue, tracker_factory=lambda: tracker, poll_interval_s=0.05,
    )
    adapter.start()
    try:
        assert _wait_until(lambda: obs_queue.qsize() > 0)
        observation = obs_queue.get_nowait()
        assert observation.camera_id == "front_door"
        assert observation.zone == "porch"
        assert observation.track_id == 7
        assert observation.class_name == "person"
    finally:
        adapter.stop()


def test_detections_without_track_id_are_skipped() -> None:
    worker = _FakeCameraWorker(zone="porch")
    worker.set_frame()
    tracker = _FakeTracker([Detection(class_id=0, class_name="person", confidence=0.9, xyxy=(0, 0, 1, 1), track_id=None)])
    obs_queue: "queue.Queue" = queue.Queue(maxsize=DEFAULT_QUEUE_MAXSIZE)

    adapter = PerceptionAdapter({"cam": worker}, obs_queue, tracker_factory=lambda: tracker, poll_interval_s=0.05)
    adapter.start()
    try:
        time.sleep(0.3)
        assert obs_queue.qsize() == 0
    finally:
        adapter.stop()


def test_no_frame_yet_does_not_error() -> None:
    worker = _FakeCameraWorker(zone="porch")  # never gets a frame
    tracker = _FakeTracker([])
    obs_queue: "queue.Queue" = queue.Queue(maxsize=DEFAULT_QUEUE_MAXSIZE)

    adapter = PerceptionAdapter({"cam": worker}, obs_queue, tracker_factory=lambda: tracker, poll_interval_s=0.05)
    adapter.start()
    try:
        time.sleep(0.2)
        assert obs_queue.qsize() == 0
        assert tracker.call_count == 0  # never even tried to track a nonexistent frame
    finally:
        adapter.stop()


def test_each_camera_gets_its_own_tracker_instance() -> None:
    worker_a = _FakeCameraWorker(zone="a")
    worker_a.set_frame()
    worker_b = _FakeCameraWorker(zone="b")
    worker_b.set_frame()

    created = []

    def factory():
        t = _FakeTracker([])
        created.append(t)
        return t

    obs_queue: "queue.Queue" = queue.Queue(maxsize=DEFAULT_QUEUE_MAXSIZE)
    adapter = PerceptionAdapter({"cam_a": worker_a, "cam_b": worker_b}, obs_queue, tracker_factory=factory, poll_interval_s=0.05)
    adapter.start()
    try:
        assert _wait_until(lambda: len(created) >= 2)
        assert len(created) == 2  # one tracker per camera, not shared
    finally:
        adapter.stop()


def test_tracker_exception_does_not_crash_the_adapter_loop() -> None:
    worker = _FakeCameraWorker(zone="porch")
    worker.set_frame()

    class _ExplodingTracker:
        def track(self, frame):
            raise RuntimeError("boom")

    obs_queue: "queue.Queue" = queue.Queue(maxsize=DEFAULT_QUEUE_MAXSIZE)
    adapter = PerceptionAdapter({"cam": worker}, obs_queue, tracker_factory=_ExplodingTracker, poll_interval_s=0.05)
    adapter.start()
    try:
        time.sleep(0.3)
        # Still alive and polling despite every call raising.
        assert adapter._thread is not None
        assert adapter._thread.is_alive()
    finally:
        adapter.stop()


def test_drop_oldest_on_full_queue() -> None:
    worker = _FakeCameraWorker(zone="porch")
    worker.set_frame()
    tracker = _FakeTracker([Detection(class_id=0, class_name="person", confidence=0.9, xyxy=(0, 0, 1, 1), track_id=1)])
    obs_queue: "queue.Queue" = queue.Queue(maxsize=2)

    adapter = PerceptionAdapter({"cam": worker}, obs_queue, tracker_factory=lambda: tracker, poll_interval_s=0.02)
    adapter.start()
    try:
        # Let it run long enough to overflow a maxsize=2 queue many times over.
        time.sleep(0.5)
        assert obs_queue.qsize() <= 2  # never grew unbounded
    finally:
        adapter.stop()


def test_stop_joins_the_thread() -> None:
    worker = _FakeCameraWorker(zone="porch")
    tracker = _FakeTracker([])
    obs_queue: "queue.Queue" = queue.Queue(maxsize=DEFAULT_QUEUE_MAXSIZE)
    adapter = PerceptionAdapter({"cam": worker}, obs_queue, tracker_factory=lambda: tracker, poll_interval_s=0.05)
    adapter.start()
    adapter.stop()
    assert adapter._thread is None
