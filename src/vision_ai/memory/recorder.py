"""AmbientEvent -> VisualObservation (MEM-004): the standing "memory"
subscriber TDD §8 names alongside EventStore/RuleEngine/ProactivePolicy as
consumers of the ambient event bus, built now that Phase 7 gives it
somewhere to write.

Deliberately does **not** call a VLM per event for the caption -- doing so
would mean a network call on every PERSON_ENTERED_ZONE/VEHICLE_ARRIVED
transition, exactly what ARCH-004 (edge-efficient reasoning) and NFR-001
(Pi resource limits) already argue against for the ambient pipeline (see
``ambient/event_processor.py``'s module docstring, which makes the same
call for per-frame *attributes*). The caption is instead a short,
deterministic template built from the event's own structured fields --
cheap, always available, and exactly the kind of short generated caption
TDD §10 says gets embedded if/when MEM-006's vector search is enabled
(never the raw frame).

Thumbnail capture is best-effort and never blocks or fails the
observation write: this is a voice-only system with no tool that lets the
model *look at* a stored thumbnail today, so ``thumb_path`` (present in
TDD Listing 5's schema) is populated for a future UI/inspection use case,
not for anything ``vision.search_memory`` itself does with it yet.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

import cv2

from .models import VisualObservation
from .visual_store import VisualObservationStore

if TYPE_CHECKING:
    from ..ambient.models import AmbientEvent
    from ..multi_camera import CameraWorker

LOGGER = logging.getLogger(__name__)

_THUMBNAIL_MAX_DIMENSION = 320
_THUMBNAIL_JPEG_QUALITY = 60

_CAPTION_TEMPLATES = {
    "PERSON_ENTERED_ZONE": "person seen at {zone}",
    "PERSON_LEFT_ZONE": "person left {zone}",
    "VEHICLE_ARRIVED": "vehicle arrived at {zone}",
    "PACKAGE_DELIVERED": "package delivered at {zone}",
}


def _caption(event: "AmbientEvent") -> str:
    zone = event.zone or "an unknown area"
    template = _CAPTION_TEMPLATES.get(event.event_type)
    if template:
        return template.format(zone=zone)
    return f"{event.event_type.replace('_', ' ').lower()} at {zone}"


class VisualMemoryRecorder:
    def __init__(
        self,
        store: VisualObservationStore,
        camera_workers: "dict[str, CameraWorker] | None" = None,
        snapshot_dir: Path | None = None,
    ) -> None:
        self._store = store
        self._camera_workers = camera_workers or {}
        self._snapshot_dir = snapshot_dir

    async def run_forever(self, subscriber_queue: "asyncio.Queue[AmbientEvent]") -> None:
        while True:
            event = await subscriber_queue.get()
            try:
                self._record(event)
            except Exception as exc:
                LOGGER.warning("Failed to record visual observation for event %s: %s", event.id, exc)

    def _record(self, event: "AmbientEvent") -> None:
        entity = event.entities[0] if event.entities else {}
        observation = VisualObservation(
            id=str(uuid.uuid4()),
            event_id=event.id,
            track_id=entity.get("track_id"),
            camera=event.attributes.get("camera_id"),
            zone=event.zone,
            object_class=entity.get("class_name"),
            attributes=dict(event.attributes),
            caption=_caption(event),
            first_ts=event.timestamp,
            last_ts=event.timestamp,
            thumb_path=self._capture_thumbnail(event),
        )
        self._store.record(observation)

    def _capture_thumbnail(self, event: "AmbientEvent") -> str | None:
        if self._snapshot_dir is None:
            return None
        camera_id = event.attributes.get("camera_id")
        worker = self._camera_workers.get(camera_id) if camera_id else None
        if worker is None:
            return None
        frame = worker.get_latest()
        if frame is None:
            return None

        try:
            self._snapshot_dir.mkdir(parents=True, exist_ok=True)
            image = frame.image
            height, width = image.shape[:2]
            if max(height, width) > _THUMBNAIL_MAX_DIMENSION:
                scale = _THUMBNAIL_MAX_DIMENSION / max(height, width)
                image = cv2.resize(image, (int(width * scale), int(height * scale)))
            path = self._snapshot_dir / f"{event.id}.jpg"
            if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, _THUMBNAIL_JPEG_QUALITY]):
                return None
            return str(path)
        except Exception as exc:
            LOGGER.debug("Visual memory thumbnail capture failed for event %s: %s", event.id, exc)
            return None
