"""The only new file that imports existing vision code for the ambient
event layer (TDD Table 2) -- wraps ``CameraWorker`` + ``YoloDetector`` in a
new, independent per-camera tracking loop that runs *alongside*
``ChildSafetyMonitor``'s existing risk-assessment loop, not instead of it.

Why a new loop rather than reusing ChildSafetyMonitor's own detection
pass: that loop calls ``detector.detect()`` (no track continuity) through
ONE ``YoloDetector`` instance shared sequentially across every camera,
specifically because a single model instance isn't safe to call
concurrently (guardian.py's own comment on this). ByteTrack's tracker
state is inherently per-stream/continuous -- feeding it interleaved frames
from multiple cameras would corrupt tracking identity. AMB-004's dedup
design needs real per-camera track continuity, so this adapter gives each
camera its own detector+tracker instance and its own poll loop, reusing
the *exact* pattern already proven in ``cli.run_multi_camera_tracking``
(the ``multi-track`` command) -- an existing, working code path used in a
new orchestration context, not new vision logic (ARCH-003).

Both this adapter and ``ChildSafetyMonitor`` read from the *same*
``CameraWorker`` instances without interfering with each other: this
adapter calls ``peek_latest()`` (non-consuming), the same method
``RealtimeVoiceAgent.describe_camera`` already uses to read frames
on-demand without disturbing ``ChildSafetyMonitor``'s own
``get_latest()``-based consumption cursor.

The vision -> app-layer boundary itself (TDD Table 1: "Adapter publishes
PerceptionObservation onto a bounded (maxsize 256, drop-oldest) queue
drained by the loop") is a plain ``queue.Queue`` -- thread-safe, no
asyncio -- that ``ambient.event_processor.EventProcessor.run_forever``
drains from the agent runtime's event loop via ``asyncio.to_thread``.
Publishing is a non-blocking ``put_nowait`` with drop-oldest-on-full, so a
slow consumer can never stall frame capture.
"""
from __future__ import annotations

import logging
import queue
import threading
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable, Protocol

from ..ambient.models import PerceptionObservation
from ..detector import Detection, YoloDetector

if TYPE_CHECKING:
    from ..config import Settings
    from ..multi_camera import CameraWorker

LOGGER = logging.getLogger(__name__)

DEFAULT_QUEUE_MAXSIZE = 256


class Tracker(Protocol):
    """Structurally matches ``YoloDetector.track`` -- a Protocol so tests
    can inject a fake tracker instead of loading a real YOLO model."""

    def track(self, frame: Any) -> tuple[Any, list[Detection]]: ...


class PerceptionAdapter:
    def __init__(
        self,
        workers: dict[str, "CameraWorker"],
        observation_queue: "queue.Queue[PerceptionObservation]",
        *,
        tracker_factory: Callable[[], Tracker],
        poll_interval_s: float = 0.2,
    ) -> None:
        self._workers = workers
        self._queue = observation_queue
        self._tracker_factory = tracker_factory
        self._poll_interval_s = poll_interval_s
        self._trackers: dict[str, Tracker] = {}
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def queue(self) -> "queue.Queue[PerceptionObservation]":
        """Exposed for tests (mirrors AgentRuntime.loop/ToolExecutor.registry
        -- a real integration test needs a way to simulate what the polling
        thread would put here without loading a real YOLO model)."""
        return self._queue

    @classmethod
    def for_settings(
        cls,
        workers: dict[str, "CameraWorker"],
        settings: "Settings",
        observation_queue: "queue.Queue[PerceptionObservation]",
        *,
        poll_interval_s: float = 0.2,
    ) -> "PerceptionAdapter":
        return cls(
            workers, observation_queue,
            tracker_factory=lambda: YoloDetector(settings),
            poll_interval_s=poll_interval_s,
        )

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="perception-adapter", daemon=True)
        self._thread.start()
        LOGGER.info("Perception adapter started for %d camera(s).", len(self._workers))

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def _run(self) -> None:
        while not self._stop_event.is_set():
            for camera_id, worker in self._workers.items():
                self._poll_camera(camera_id, worker)
            self._stop_event.wait(self._poll_interval_s)
        LOGGER.info("Perception adapter stopped.")

    def _poll_camera(self, camera_id: str, worker: "CameraWorker") -> None:
        frame = worker.peek_latest()
        if frame is None:
            return

        tracker = self._trackers.get(camera_id)
        if tracker is None:
            tracker = self._tracker_factory()
            self._trackers[camera_id] = tracker

        try:
            _, detections = tracker.track(frame.image)
        except Exception as exc:
            LOGGER.warning("Perception tracking failed for camera '%s': %s", camera_id, exc)
            return

        now = datetime.now(timezone.utc)
        for detection in detections:
            if detection.track_id is None:
                continue  # nothing to key dedup on without a stable identity
            observation = PerceptionObservation(
                camera_id=camera_id,
                zone=frame.zone,
                track_id=detection.track_id,
                class_name=detection.class_name,
                confidence=detection.confidence,
                timestamp=now,
            )
            self._publish(observation)

    def _publish(self, observation: PerceptionObservation) -> None:
        try:
            self._queue.put_nowait(observation)
            return
        except queue.Full:
            pass
        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(observation)
        except queue.Full:
            LOGGER.debug("Perception observation queue still full after drop -- observation lost.")
