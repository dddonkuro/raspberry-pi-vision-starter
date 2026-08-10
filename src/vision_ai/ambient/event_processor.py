"""Observation -> semantic event: the per-track dedup state machine
(AMB-004, AMB-005), TDD §8.

Deliberately a state machine, not a rate limiter (TDD's own framing): a
rate limiter still emits duplicates on every qualifying frame, a state
machine emits an event only when a track's state actually transitions.
Per track_id: UNSEEN --(>=min_frames at >=conf_threshold)--> PRESENT
--(no observation for leave_timeout_s)--> GONE. Absence can only be
detected by the passage of time without an observation, so
``periodic_sweep()`` must be called on a timer (composition.py wires this
at ~1-2s) -- it isn't driven by incoming observations the way entry is.

Two things this deliberately does NOT implement, both documented limits
rather than oversights:

- ENRICHED attribute-change events (TDD's diagram note: "attribute change
  e.g. carrying box -- emits ENRICHED, not a new entry"). Nothing feeds
  this processor per-frame *attributes* (color, carrying-object, etc.) --
  only class/confidence/track_id from YOLO. Getting real attributes would
  mean a VLM call per frame, which is exactly what ARCH-004 (edge-efficient
  reasoning) and NFR-001 (Pi resource limits) argue against doing at frame
  rate; the existing, heavier VLM-based scene description stays reserved
  for ChildSafetyMonitor's own (unrelated, un-touched) risk-assessment path.
- PACKAGE_DELIVERED is real but conditional: stock COCO-trained YOLO (this
  deployment's default) has no "package"/"box"/"parcel" class, so this only
  ever fires if ``package_class`` is configured to a class the loaded model
  actually detects (e.g. a fine-tuned model, or "suitcase" as an admittedly
  rough proxy). Unset (the default) means this event type is inert, not
  broken -- PERSON_ENTERED_ZONE/LEFT_ZONE/VEHICLE_ARRIVED need no such
  configuration since "person"/"car"/"truck"/"bus" are stock COCO classes.
"""
from __future__ import annotations

import asyncio
import logging
import queue
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import TYPE_CHECKING

from .event_bus import EventBus
from .models import AmbientEvent, PerceptionObservation
from .store import AmbientEventStore

if TYPE_CHECKING:
    from ..config import AmbientSettings

LOGGER = logging.getLogger(__name__)


class TrackState(StrEnum):
    UNSEEN = "unseen"
    PRESENT = "present"
    GONE = "gone"


@dataclass(frozen=True)
class TrackSnapshot:
    """A currently-PRESENT track, for the ``vision.current_scene`` /
    ``vision.detected_objects`` tools (VIS-001/002, Phase 7). ``last_seen``
    is the most recent observation timestamp, not an entry time -- neither
    ``_TrackRecord`` nor ``PerceptionObservation`` carries when a track
    first appeared, only when it was last seen (see ``handle_observation``).
    """

    camera_id: str
    zone: str
    track_id: int
    class_name: str
    last_seen: datetime | None


@dataclass
class _TrackRecord:
    class_name: str
    zone: str
    camera_id: str
    state: TrackState = TrackState.UNSEEN
    consecutive_frames: int = 0
    last_seen: datetime | None = None


class EventProcessor:
    def __init__(
        self,
        bus: EventBus,
        store: AmbientEventStore,
        settings: "AmbientSettings",
        source: str = "perception",
    ) -> None:
        self._bus = bus
        self._store = store
        self._settings = settings
        self._source = source
        self._tracks: dict[tuple[str, int], _TrackRecord] = {}
        self._person_departures: dict[str, datetime] = {}  # zone -> last PERSON_LEFT_ZONE time
        self._package_present_since: dict[tuple[str, int], datetime] = {}
        self._package_fired: set[tuple[str, int]] = set()

    def current_tracks(self) -> list[TrackSnapshot]:
        """Currently-PRESENT tracks (VIS-001/002) -- read-only, synchronous
        (just a dict snapshot, no I/O), safe to call from a tool's
        ``execute()`` on the same asyncio loop this processor runs on.
        """
        return [
            TrackSnapshot(
                camera_id=camera_id, zone=record.zone, track_id=track_id,
                class_name=record.class_name, last_seen=record.last_seen,
            )
            for (camera_id, track_id), record in self._tracks.items()
            if record.state == TrackState.PRESENT
        ]

    async def run_forever(
        self, observation_queue: "queue.Queue[PerceptionObservation]", poll_timeout_s: float = 0.5
    ) -> None:
        """Drains the thread-safe queue the perception adapter publishes
        onto (TDD Table 1's "bounded queue drained by the loop"). Runs
        forever on the agent runtime's asyncio loop until cancelled.

        Uses a *timed* blocking get (``queue.Empty`` on timeout), not a
        bare blocking ``get()`` -- ``asyncio.to_thread`` runs this on the
        loop's executor, and ``ThreadPoolExecutor`` worker threads are
        non-daemon by default. An untimed ``get()`` on an empty queue would
        pin that worker thread blocked forever, which Python's own
        interpreter-exit machinery then waits on indefinitely (this hung
        the test suite before the timeout was added -- not just a
        theoretical concern).
        """
        while True:
            try:
                observation = await asyncio.to_thread(observation_queue.get, True, poll_timeout_s)
            except queue.Empty:
                continue
            try:
                await self.handle_observation(observation)
            except Exception as exc:
                LOGGER.warning("Failed to process perception observation: %s", exc)

    async def handle_observation(self, obs: PerceptionObservation) -> None:
        key = (obs.camera_id, obs.track_id)
        record = self._tracks.get(key)
        if record is None:
            record = _TrackRecord(class_name=obs.class_name, zone=obs.zone, camera_id=obs.camera_id)
            self._tracks[key] = record

        record.class_name = obs.class_name
        record.last_seen = obs.timestamp

        if record.state in (TrackState.UNSEEN, TrackState.GONE):
            if obs.confidence >= self._settings.conf_threshold:
                record.consecutive_frames += 1
            else:
                record.consecutive_frames = 0

            if record.consecutive_frames >= self._settings.min_frames:
                record.state = TrackState.PRESENT
                await self._on_entered(obs, record)

    async def periodic_sweep(self, now: datetime | None = None) -> None:
        """Detects GONE transitions (absence) and checks the
        PACKAGE_DELIVERED hold-duration condition -- neither can be
        detected from an incoming observation alone, only from elapsed
        time, so this must be called on a timer, not just from
        ``handle_observation``.
        """
        now = now or datetime.now(timezone.utc)
        for key, record in list(self._tracks.items()):
            if record.state == TrackState.PRESENT and record.last_seen is not None:
                idle_s = (now - record.last_seen).total_seconds()
                if idle_s >= self._settings.leave_timeout_s:
                    record.state = TrackState.GONE
                    record.consecutive_frames = 0
                    await self._on_left(record, now)
                    continue

            await self._check_package_delivered(key, record, now)

    async def _on_entered(self, obs: PerceptionObservation, record: _TrackRecord) -> None:
        if obs.class_name in self._settings.person_classes:
            await self._emit(
                "PERSON_ENTERED_ZONE", obs.zone, obs.camera_id, obs.class_name, obs.track_id,
                obs.timestamp, obs.confidence, debounce_s=self._settings.suppress_window_s,
            )
        elif obs.class_name in self._settings.vehicle_classes:
            await self._emit(
                "VEHICLE_ARRIVED", obs.zone, obs.camera_id, obs.class_name, obs.track_id,
                obs.timestamp, obs.confidence, debounce_s=self._settings.vehicle_debounce_s,
            )
        elif self._settings.package_class and obs.class_name == self._settings.package_class:
            self._package_present_since[(obs.camera_id, obs.track_id)] = obs.timestamp

    async def _on_left(self, record: _TrackRecord, now: datetime) -> None:
        if record.class_name in self._settings.person_classes:
            self._person_departures[record.zone] = now
            await self._emit(
                "PERSON_LEFT_ZONE", record.zone, record.camera_id, record.class_name, None,
                now, 1.0, debounce_s=self._settings.suppress_window_s,
            )

    async def _check_package_delivered(self, key: tuple[str, int], record: _TrackRecord, now: datetime) -> None:
        if not self._settings.package_class or record.class_name != self._settings.package_class:
            return
        if record.state != TrackState.PRESENT or key in self._package_fired:
            return
        present_since = self._package_present_since.get(key)
        if present_since is None or (now - present_since).total_seconds() < self._settings.package_hold_s:
            return
        departed_at = self._person_departures.get(record.zone)
        if departed_at is None:
            return
        if (now - departed_at).total_seconds() > self._settings.package_correlation_window_s:
            return

        await self._emit(
            "PACKAGE_DELIVERED", record.zone, record.camera_id, record.class_name, key[1],
            now, 1.0, debounce_s=self._settings.suppress_window_s,
        )
        self._package_fired.add(key)

    async def _emit(
        self, event_type: str, zone: str, camera_id: str, class_name: str, track_id: int | None,
        timestamp: datetime, confidence: float, *, debounce_s: float,
    ) -> None:
        event = AmbientEvent(
            id=str(uuid.uuid4()),
            event_type=event_type,
            timestamp=timestamp,
            source=self._source,
            zone=zone,
            entities=[{"class_name": class_name, "track_id": track_id}],
            attributes={"camera_id": camera_id},
            confidence=confidence,
        )
        stored, is_new = self._store.record(event, suppress_window_s=debounce_s)
        if is_new:
            self._bus.publish("ambient", stored)
