"""Visual memory models (MEM-004), matching TDD Listing 5's
``visual_observation`` schema.

One ``VisualObservation`` is created per qualifying ``AmbientEvent`` (see
``recorder.py``) -- it's the richer, memory-layer record of that same
occurrence: same entity, same moment, but carrying a human-readable
caption and (best-effort) a thumbnail path, for later querying by
``vision.search_memory`` (VIS-004) rather than proactive notification.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class VisualObservation(BaseModel):
    id: str
    event_id: str  # logical reference to AmbientEvent.id -- see
    # visual_store.py's module docstring for why this isn't a real SQL
    # FOREIGN KEY.
    track_id: int | None
    camera: str | None
    zone: str | None
    object_class: str | None
    attributes: dict[str, Any] = Field(default_factory=dict)
    caption: str
    first_ts: datetime
    last_ts: datetime
    thumb_path: str | None = None
