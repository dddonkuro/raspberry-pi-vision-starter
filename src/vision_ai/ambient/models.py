"""Ambient event models (AMB-001).

``AmbientEvent`` matches SRS Appendix A's reference model exactly (id,
event_type, timestamp, source, zone, entities, attributes, confidence) --
this is the one typed record every ambient-layer component (bus, store,
proactive policy, and eventually Phase 7's memory tools) agrees on.

``PerceptionObservation`` is a different, lower-level thing: one raw,
per-frame, per-track detection crossing the vision-thread -> asyncio-loop
boundary (TDD Table 1). It never reaches a subscriber, a tool, or storage
directly -- ``EventProcessor`` consumes a stream of these and emits
``AmbientEvent``s only at real semantic state transitions (AMB-005). Kept
as a plain frozen dataclass rather than a pydantic model since these are
produced at frame rate (tens per second across cameras) and never cross a
tool/audit boundary, unlike ``AmbientEvent``.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class AmbientEvent(BaseModel):
    id: str
    event_type: str
    timestamp: datetime
    source: str
    zone: str | None
    entities: list[dict[str, Any]]
    attributes: dict[str, Any] = Field(default_factory=dict)
    confidence: float
    occurrence_count: int = 1


@dataclass(frozen=True)
class PerceptionObservation:
    camera_id: str
    zone: str
    track_id: int
    class_name: str
    confidence: float
    timestamp: datetime
