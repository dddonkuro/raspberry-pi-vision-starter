"""Vision memory tools (VIS-001..005, Phase 7).

All five are LOW risk, read-only, no confirmation -- SRS §10.1 lists
``vision.read`` as a single scope covering this whole category, and none
of these tools change any state (SEC-003/004).

Two different "shapes" of question, deliberately kept as separate tools
rather than one do-everything tool:

- ``vision.current_scene`` / ``vision.detected_objects`` answer "what's
  happening *right now*" from ``EventProcessor``'s live in-memory track
  state (ARCH-004: structured state, not a fresh camera read).
- ``vision.describe_scene`` answers "what does that camera *actually
  look like* right now" -- the one tool in this module that does call a
  VLM (migrated verbatim from the old hardcoded ``describe_camera`` path
  in realtime_agent.py; see that module's docstring history).
- ``vision.search_memory`` / ``vision.recent_events`` answer questions
  about the *past* (VIS-004/005, MEM-004/005) from persisted storage --
  the former from ``VisualObservationStore`` (richer: captions, track
  continuity), the latter from ``AmbientEventStore`` (the raw semantic
  event stream already built in Phase 6). Both deterministic SQL, no LLM
  re-reasoning over history (AMB-007's "no raw event flooding" boundary,
  now also meaning "no re-answering from scratch what a database already
  answers exactly").
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from pydantic import Field, field_validator

from ..memory.retrieval import VisualMemoryQuery, search_visual_memory
from ..vision_providers import create_vision_provider
from .base import AssistantTool, ErrorCode, RiskLevel, ToolArgs, ToolMetadata, ToolResult
from .timeutil import validate_absolute_datetime

if TYPE_CHECKING:
    from ..ambient.event_processor import EventProcessor
    from ..ambient.store import AmbientEventStore
    from ..config import Settings
    from ..memory.visual_store import VisualObservationStore
    from ..multi_camera import CameraWorker
    from ..vision_providers import VisionProvider

LOGGER = logging.getLogger(__name__)

_UNAVAILABLE = ToolResult(
    success=False,
    message="Vision memory isn't available right now.",
    error_code=ErrorCode.PROVIDER_ERROR,
)


class VisionMemoryContext:
    """Late-bound handle to the ``EventProcessor``/``AmbientEventStore``/
    ``VisualObservationStore`` these tools need.

    Unset (``None``) at tool-registration time: the ambient/memory layers
    are built *after* ``build_agent_runtime`` returns (they need the
    ``AgentRuntime`` that function builds), the same ordering problem
    ``ReminderScheduler.on_fire`` and ``AmbientComponents.on_notify``
    already solved by being set by the caller once the thing they need
    exists -- see ``ambient/composition.py``'s module docstring. Here it's
    not a single callback but three read handles, so one small mutable
    context object holds all three; ``guardian.py`` fills them in right
    after ``build_ambient_layer``/``build_memory_layer`` run. Every tool
    below checks for ``None`` and degrades to a clear "not available"
    result rather than raising -- the same graceful-degradation shape
    NFR-003 already establishes for calendar/email/files being
    unconfigured.
    """

    def __init__(self) -> None:
        self.event_processor: "EventProcessor | None" = None
        self.ambient_store: "AmbientEventStore | None" = None
        self.visual_store: "VisualObservationStore | None" = None


class CurrentSceneArgs(ToolArgs):
    zone: str | None = None


class CurrentSceneTool(AssistantTool):
    args_model = CurrentSceneArgs

    def __init__(self, context: VisionMemoryContext) -> None:
        self._context = context
        self.metadata = ToolMetadata(
            name="vision.current_scene",
            description=(
                "Get a summary of what's currently present in each monitored zone "
                "(or one specific zone), from live tracking state -- not a fresh "
                "camera read. Use this for 'is anyone in the kitchen right now?' "
                "style questions."
            ),
            category="vision",
            read_only=True,
            requires_confirmation=False,
            permissions=("vision.read",),
            risk_level=RiskLevel.LOW,
            timeout_s=5.0,
        )

    async def execute(self, zone: str | None = None) -> ToolResult:
        if self._context.event_processor is None:
            return _UNAVAILABLE

        tracks = [t for t in self._context.event_processor.current_tracks() if zone is None or t.zone == zone]
        if not tracks:
            scope = f"in {zone}" if zone else "anywhere"
            return ToolResult(success=True, data={"zones": {}}, message=f"Nothing is currently present {scope}.")

        by_zone: dict[str, list[str]] = {}
        for track in tracks:
            by_zone.setdefault(track.zone, []).append(track.class_name)

        parts = [f"{z}: {', '.join(classes)}" for z, classes in by_zone.items()]
        return ToolResult(
            success=True,
            data={"zones": {z: classes for z, classes in by_zone.items()}},
            message="; ".join(parts),
        )


class DetectedObjectsArgs(ToolArgs):
    camera_id: str | None = None
    zone: str | None = None


class DetectedObjectsTool(AssistantTool):
    args_model = DetectedObjectsArgs

    def __init__(self, context: VisionMemoryContext) -> None:
        self._context = context
        self.metadata = ToolMetadata(
            name="vision.detected_objects",
            description=(
                "List the individual objects/people currently being tracked, "
                "optionally filtered by camera or zone. More detailed than "
                "vision.current_scene (per-track, not per-zone summary)."
            ),
            category="vision",
            read_only=True,
            requires_confirmation=False,
            permissions=("vision.read",),
            risk_level=RiskLevel.LOW,
            timeout_s=5.0,
        )

    async def execute(self, camera_id: str | None = None, zone: str | None = None) -> ToolResult:
        if self._context.event_processor is None:
            return _UNAVAILABLE

        tracks = [
            t for t in self._context.event_processor.current_tracks()
            if (camera_id is None or t.camera_id == camera_id) and (zone is None or t.zone == zone)
        ]
        data = [
            {"track_id": t.track_id, "class_name": t.class_name, "camera_id": t.camera_id, "zone": t.zone}
            for t in tracks
        ]
        if not tracks:
            return ToolResult(success=True, data={"objects": data}, message="Nothing is currently detected.")

        message = f"{len(tracks)} object(s) currently tracked: " + "; ".join(
            f"{t.class_name} ({t.zone})" for t in tracks
        )
        return ToolResult(success=True, data={"objects": data}, message=message)


class DescribeSceneArgs(ToolArgs):
    camera_id: str


class DescribeSceneTool(AssistantTool):
    """Migrated from ``RealtimeVoiceAgent._describe_camera`` (the old
    hardcoded ``describe_camera`` special case) into the shared tool
    registry -- VIS-003, "using existing attribute/VLM components where
    configured". Behavior (fuzzy id/zone matching, graceful fallbacks) is
    unchanged; only how it's dispatched is different.
    """

    args_model = DescribeSceneArgs

    def __init__(self, settings: "Settings", camera_workers: "dict[str, CameraWorker]") -> None:
        self._settings = settings
        self._camera_workers = camera_workers
        self._vision_provider: "VisionProvider | None" = None
        self.metadata = ToolMetadata(
            name="vision.describe_scene",
            description=(
                "Get a live natural-language description of what a specific "
                "camera/zone currently sees. Use this when asked what's "
                "happening right now somewhere, not for questions about past "
                "activity (use vision.search_memory/recent_events for those)."
            ),
            category="vision",
            read_only=True,
            requires_confirmation=False,
            permissions=("vision.read",),
            risk_level=RiskLevel.LOW,
            timeout_s=15.0,  # a real VLM call, not a local lookup
        )

    async def execute(self, camera_id: str) -> ToolResult:
        worker = self._camera_workers.get(camera_id)
        if worker is None:
            for candidate in self._camera_workers.values():
                if camera_id.lower() in (candidate.config.id.lower(), candidate.config.zone.lower()):
                    worker = candidate
                    break

        if worker is None:
            return ToolResult(
                success=False, message=f"No camera or zone named '{camera_id}' is configured.",
                error_code=ErrorCode.NOT_FOUND,
            )

        frame = worker.get_latest()
        if frame is None:
            return ToolResult(
                success=False, message=f"Camera '{camera_id}' has no frame available right now.",
                error_code=ErrorCode.PROVIDER_ERROR,
            )

        if self._vision_provider is None:
            try:
                self._vision_provider = create_vision_provider(self._settings)
            except Exception as exc:
                LOGGER.warning("Vision provider unavailable: %s", exc)
                return ToolResult(
                    success=False, message="Scene description is currently unavailable.",
                    error_code=ErrorCode.PROVIDER_ERROR,
                )

        description = self._vision_provider.describe(
            frame.image,
            "Describe exactly what is happening in this home-monitoring camera "
            "image in one or two sentences, focusing on people, their actions, "
            "and safety-relevant context.",
        )
        if not description:
            return ToolResult(
                success=False, message="Could not get a description of that camera right now.",
                error_code=ErrorCode.PROVIDER_ERROR,
            )
        return ToolResult(success=True, data={"camera_id": camera_id, "description": description}, message=description)


class SearchVisualMemoryArgs(ToolArgs):
    zone: str | None = None
    object_class: str | None = None
    after: str | None = None
    before: str | None = None
    text: str | None = None
    limit: int = Field(default=20, ge=1, le=100)

    @field_validator("after", "before")
    @classmethod
    def _check_bounds(cls, value: str | None) -> str | None:
        return validate_absolute_datetime(value) if value is not None else None


class SearchVisualMemoryTool(AssistantTool):
    args_model = SearchVisualMemoryArgs

    def __init__(self, context: VisionMemoryContext) -> None:
        self._context = context
        self.metadata = ToolMetadata(
            name="vision.search_memory",
            description=(
                "Search prior visual observations by zone, object type, an "
                "absolute time range (after/before, ISO-8601 with UTC offset), "
                "and/or descriptive text (best-effort match against each "
                "observation's caption). Use this for 'did anyone come to the "
                "door yesterday?' style questions about past activity."
            ),
            category="vision",
            read_only=True,
            requires_confirmation=False,
            permissions=("vision.read",),
            risk_level=RiskLevel.LOW,
            timeout_s=5.0,
        )

    async def execute(
        self,
        zone: str | None = None,
        object_class: str | None = None,
        after: str | None = None,
        before: str | None = None,
        text: str | None = None,
        limit: int = 20,
    ) -> ToolResult:
        if self._context.visual_store is None:
            return _UNAVAILABLE

        query = VisualMemoryQuery(
            zone=zone, object_class=object_class, after=after, before=before, text=text, limit=limit
        )
        observations = search_visual_memory(self._context.visual_store, query)
        data = {
            "observations": [
                {
                    "id": o.id, "zone": o.zone, "object_class": o.object_class,
                    "caption": o.caption, "first_ts": o.first_ts.isoformat(),
                }
                for o in observations
            ]
        }
        if not observations:
            return ToolResult(success=True, data=data, message="No matching visual observations were found.")

        message = f"Found {len(observations)} matching observation(s): " + "; ".join(
            f"{o.caption} ({o.first_ts.isoformat()})" for o in observations[:10]
        )
        return ToolResult(success=True, data=data, message=message)


class RecentEventsArgs(ToolArgs):
    zone: str | None = None
    event_type: str | None = None
    limit: int = Field(default=20, ge=1, le=100)


class RecentEventsTool(AssistantTool):
    args_model = RecentEventsArgs

    def __init__(self, context: VisionMemoryContext) -> None:
        self._context = context
        self.metadata = ToolMetadata(
            name="vision.recent_events",
            description=(
                "Retrieve recent meaningful vision events (people/vehicles "
                "entering or leaving a zone, packages delivered), optionally "
                "filtered by zone or event type, without replaying raw video."
            ),
            category="vision",
            read_only=True,
            requires_confirmation=False,
            permissions=("vision.read",),
            risk_level=RiskLevel.LOW,
            timeout_s=5.0,
        )

    async def execute(
        self, zone: str | None = None, event_type: str | None = None, limit: int = 20
    ) -> ToolResult:
        if self._context.ambient_store is None:
            return _UNAVAILABLE

        events = self._context.ambient_store.query_recent(limit=limit, event_type=event_type, zone=zone)
        data = {
            "events": [
                {
                    "id": e.id, "event_type": e.event_type, "zone": e.zone,
                    "timestamp": e.timestamp.isoformat(), "occurrence_count": e.occurrence_count,
                }
                for e in events
            ]
        }
        if not events:
            return ToolResult(success=True, data=data, message="No recent vision events found.")

        message = f"{len(events)} recent event(s): " + "; ".join(
            f"{e.event_type.replace('_', ' ').lower()} at {e.zone or 'an unknown area'} ({e.timestamp.isoformat()})"
            for e in events[:10]
        )
        return ToolResult(success=True, data=data, message=message)
