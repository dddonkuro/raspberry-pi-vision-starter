from __future__ import annotations

import json
import logging
import threading
import time
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import cv2
import numpy as np
import requests

from .agent.composition import build_agent_runtime
from .ambient.composition import build_ambient_layer
from .audio_providers import chat_temperature_kwargs, get_openai_client
from .automation.composition import build_automation_layer
from .memory.composition import build_memory_layer
from .config import MonitoringSettings, MonitoringTopic, Settings
from .detector import Detection, YoloDetector
from .event_store import EventStore
from .image_utils import encode_image_b64
from .multi_camera import CameraFrame, CameraWorker
from .realtime_agent import RealtimeVoiceAgent
from .vision_providers import VisionProvider, create_vision_provider

if TYPE_CHECKING:
    from .ambient.models import AmbientEvent
    from .reminders.store import Reminder
    from .voice import VoiceListener


LOGGER = logging.getLogger(__name__)


@runtime_checkable
class Speaker(Protocol):
    """Anything that can speak a short message aloud (currently always a
    ``RealtimeVoiceAgent``, kept as a Protocol so this module doesn't need
    to know its implementation details).
    """

    def speak(self, message: str, stop_event: "threading.Event | None" = None) -> None: ...


@dataclass(frozen=True)
class BehaviorAssessment:
    summary: str
    observed_behavior: str
    risk_level: str
    matched_topic_id: str | None
    should_alert: bool
    reason: str
    alert_message: str | None


@dataclass(frozen=True)
class SafetyEvent:
    camera_id: str
    zone: str
    topic: MonitoringTopic
    assessment: BehaviorAssessment
    snapshot_path: Path


class OpenAIBehaviorInspector:
    def __init__(self, settings: Settings) -> None:
        if not settings.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is required for child safety monitoring."
            )

        self.settings = settings
        self.client = get_openai_client(settings)
        # Scene "seeing" (Moondream or OpenAI vision model, per
        # VISION_PROVIDER) is decoupled from the JSON risk-assessment
        # "judgment" call below, so a more accurate third-party vision model
        # can be swapped in without changing how alerts are reasoned about.
        self.vision: VisionProvider = create_vision_provider(settings)

    def inspect(
        self,
        image: np.ndarray,
        camera_id: str,
        zone: str,
        detections: list[Detection],
    ) -> BehaviorAssessment:
        detection_lines = (
            ", ".join(
                f"{item.class_name}({item.confidence:.2f})"
                for item in detections[:12]
            )
            if detections
            else "none"
        )
        topic_lines = "\n".join(
            f"- {topic.id}: {topic.label} | {topic.description}"
            for topic in self.settings.monitoring.topics
        )

        scene_description = self.vision.describe(
            image,
            "Describe exactly what is happening in this home-monitoring camera "
            "image, in detailed and objective terms. Focus on any people "
            "(especially children): how many there are, their posture, "
            "position, actions, and proximity to furniture, stairs, ledges, "
            "the kitchen, or any hazardous objects. Be specific and factual; "
            "do not speculate beyond what is visible. If the image is dark, "
            "blurry, too low-resolution, or otherwise ambiguous, say so "
            "explicitly (e.g. 'room appears empty/dark, cannot confirm if "
            "anyone is present') instead of guessing at people or actions "
            "that might not actually be there.",
        )

        if scene_description:
            return self._assess_from_description(
                scene_description, camera_id, zone, detection_lines, topic_lines
            )

        # Vision description failed (provider error) — fall back to the
        # original single-call flow: send the image directly to the OpenAI
        # vision model for both seeing and judging.
        return self._assess_from_image(
            image, camera_id, zone, detection_lines, topic_lines
        )

    def _assess_from_description(
        self,
        scene_description: str,
        camera_id: str,
        zone: str,
        detection_lines: str,
        topic_lines: str,
    ) -> BehaviorAssessment:
        """Judge risk from a text scene description (text-only call, using
        the more capable general chat model rather than the vision model).
        """
        prompt = f"""
You are helping monitor a child for safety in a home environment.

Focus on behavior, posture, proximity, and immediate risk, not just object presence.
Only set should_alert=true when the scene matches one of the configured unsafe topics.
If you are uncertain, be conservative and return should_alert=false.

The scene description below comes from a separate vision model and can
occasionally miscount people or invent detail, especially in dark/low-light
frames. The YOLO detections are a more reliable (but not perfect) signal for
whether anyone is actually present. If the YOLO detections show zero
"person" entries, do not set should_alert=true purely on the scene
description's word alone -- treat an apparent child sighting as unconfirmed
and prefer should_alert=false unless the description is unambiguous and
detailed. If the scene description says the image is dark, blurry, or
ambiguous, do not alert based on speculation.

Camera: {camera_id}
Zone: {zone}
Scene description (from a vision model looking at the live camera frame):
{scene_description}

YOLO detections (ground-truth object counts for this same frame): {detection_lines}

Configured topics (what to watch for):
{topic_lines}

When should_alert is true, write `alert_message` yourself as a short, natural,
spoken safety instruction directed at the child in the moment, as if a calm
but firm caregiver is speaking right now. Base it on what you actually
observed (the specific furniture, hazard, or location involved) rather than a
generic template, and keep it to one short sentence suitable for
text-to-speech. When should_alert is false, set alert_message to an empty
string.

Return JSON with exactly these keys:
summary
observed_behavior
risk_level
matched_topic_id
should_alert
reason
alert_message
""".strip()

        response = self.client.chat.completions.create(
            model=self.settings.openai_chat_model,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a careful child-safety monitoring assistant that returns only valid JSON."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            **chat_temperature_kwargs(self.settings.openai_chat_model, 0.3),
        )

        return _parse_assessment(response.choices[0].message.content or "{}")

    def _assess_from_image(
        self,
        image: np.ndarray,
        camera_id: str,
        zone: str,
        detection_lines: str,
        topic_lines: str,
    ) -> BehaviorAssessment:
        """Original single-call flow: the vision model both sees the image
        and judges risk in one call. Used only as a fallback when the
        configured vision provider's ``describe()`` call fails.
        """
        image_b64 = _encode_image(image)

        prompt = f"""
You are helping monitor a child for safety in a home environment.

Focus on behavior, posture, proximity, and immediate risk, not just object presence.
Only set should_alert=true when the scene matches one of the configured unsafe topics.
If you are uncertain, be conservative and return should_alert=false.

Camera: {camera_id}
Zone: {zone}
YOLO detections: {detection_lines}

Configured topics (what to watch for):
{topic_lines}

When should_alert is true, write `alert_message` yourself as a short, natural,
spoken safety instruction directed at the child in the moment, as if a calm
but firm caregiver is speaking right now. Base it on what you actually
observed (the specific furniture, hazard, or location involved) rather than a
generic template, and keep it to one short sentence suitable for
text-to-speech. When should_alert is false, set alert_message to an empty
string.

Return JSON with exactly these keys:
summary
observed_behavior
risk_level
matched_topic_id
should_alert
reason
alert_message
""".strip()

        response = self.client.chat.completions.create(
            model=self.settings.openai_vision_model,
            temperature=0.3,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a careful child-safety monitoring assistant that returns only valid JSON."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_b64}"
                            },
                        },
                    ],
                },
            ],
        )

        return _parse_assessment(response.choices[0].message.content or "{}")


def _parse_assessment(content: str) -> BehaviorAssessment:
    payload = json.loads(content)

    return BehaviorAssessment(
        summary=str(payload.get("summary", "")),
        observed_behavior=str(payload.get("observed_behavior", "")),
        risk_level=str(payload.get("risk_level", "low")).lower(),
        matched_topic_id=(
            str(payload.get("matched_topic_id"))
            if payload.get("matched_topic_id") not in (None, "", "null")
            else None
        ),
        should_alert=bool(payload.get("should_alert", False)),
        reason=str(payload.get("reason", "")),
        alert_message=(
            str(payload.get("alert_message"))
            if payload.get("alert_message") not in (None, "", "null")
            else None
        ),
    )


class SafetyActionDispatcher:
    def __init__(
        self,
        monitoring: MonitoringSettings,
        speaker: Speaker,
        playback_lock: "threading.Lock | None" = None,
    ) -> None:
        self.monitoring = monitoring
        self.speaker = speaker
        self._last_alert_at: dict[str, float] = {}
        self._active_alert_topic: dict[str, str | None] = {}
        # Tracks, per camera, how many CONSECUTIVE analysis cycles have
        # agreed on the same unsafe topic (see MonitoringSettings
        # .alert_confirmation_frames) -- keyed by camera_id -> (topic_id, count).
        self._pending_confirmation: dict[str, tuple[str, int]] = {}
        # Shared with the voice-query handler (see cli.py's
        # run_voice_monitor) so alert speech and query responses -- which
        # may come from different TTS/Omni code paths, each with their own
        # internal lock -- are still serialized against ONE lock and never
        # play back at the same time. Defaults to a private lock when not
        # given (e.g. plain camera-only monitoring with no voice control).
        self.playback_lock = playback_lock or threading.Lock()
        # Optional: set by the caller (see cli.py's run_voice_monitor) so
        # alert speech marks the voice listener busy, preventing the
        # microphone from picking up the alert being spoken as a fake query.
        self.voice_listener: "VoiceListener | None" = None

    def confirm(self, camera_id: str, topic_id: str) -> bool:
        """Track consecutive same-topic detections for *camera_id*.

        Returns True once the topic has been observed on
        ``alert_confirmation_frames`` consecutive cycles (i.e. it's safe to
        actually fire), False while still accumulating confirmations. A
        different topic (or a gap with no alert) resets the count via
        ``clear_pending``.
        """
        pending_topic, count = self._pending_confirmation.get(camera_id, (None, 0))
        count = count + 1 if pending_topic == topic_id else 1
        self._pending_confirmation[camera_id] = (topic_id, count)
        return count >= max(1, self.monitoring.alert_confirmation_frames)

    def clear_pending(self, camera_id: str) -> None:
        """Reset the consecutive-confirmation counter (scene no longer matches)."""
        self._pending_confirmation.pop(camera_id, None)

    def should_fire(self, event_key: str, topic_id: str) -> bool:
        """Decide whether to fire an alert.

        Speaks immediately if this is the first alert or if the same topic
        is still being detected (child still in danger). Suppresses rapid
        topic switches to avoid spam.
        """
        active = self._active_alert_topic.get(event_key)
        last_alert = self._last_alert_at.get(event_key)
        now = time.monotonic()

        if active == topic_id:
            self._last_alert_at[event_key] = now
            return True

        if last_alert is None or now - last_alert >= self.monitoring.alert_cooldown_seconds:
            self._active_alert_topic[event_key] = topic_id
            self._last_alert_at[event_key] = now
            return True

        return False

    def clear_alert(self, event_key: str) -> None:
        """Clear the active alert state when danger passes."""
        self._active_alert_topic[event_key] = None

    def fire(self, event: SafetyEvent) -> None:
        event_key = f"{event.camera_id}:{event.topic.id}"
        if not self.should_fire(event_key, event.topic.id):
            return

        message = event.assessment.alert_message or event.topic.fallback_alert_message
        payload = {
            "camera_id": event.camera_id,
            "zone": event.zone,
            "topic_id": event.topic.id,
            "topic_label": event.topic.label,
            "summary": event.assessment.summary,
            "behavior": event.assessment.observed_behavior,
            "reason": event.assessment.reason,
            "snapshot_path": str(event.snapshot_path),
            "message": message,
        }

        LOGGER.warning(
            "Child-safety alert camera=%s zone=%s topic=%s summary=%s",
            event.camera_id,
            event.zone,
            event.topic.label,
            event.assessment.summary,
        )

        if self.monitoring.alert_webhook_url:
            try:
                requests.post(
                    self.monitoring.alert_webhook_url,
                    json=payload,
                    timeout=10,
                )
            except Exception as exc:
                LOGGER.warning("Alert webhook failed: %s", exc)

        self._speak_alert(message)

    def _speak_alert(self, message: str) -> None:
        """Speak an alert message without blocking the calling thread.

        ``fire()`` is called from a per-camera analysis thread that the
        monitoring loop joins on every cycle — speaking synchronously there
        would stall detection for *all* cameras for as long as the
        speaker's shared lock keeps this call waiting (e.g. behind a long
        voice-query response already in progress). Running it on its own
        daemon thread keeps the analysis loop responsive; actual audio
        output is still serialized by ``self.speaker``'s own internal use
        of ``self.playback_lock`` (the same lock instance, shared with the
        voice-query agent), so this never talks over another in-progress
        response. Pauses wake-word detection for the duration so the mic
        doesn't pick up the alert's own audio as a fake wake word.
        """
        _speak_with_listener_paused(self.speaker, self.voice_listener, message)


def _speak_with_listener_paused(
    speaker: "Speaker", listener: "VoiceListener | None", message: str
) -> None:
    """Speak *message* on its own daemon thread so the caller never blocks
    waiting for playback, pausing wake-word detection for the duration so
    the mic doesn't pick up the speech as a fake wake word. Shared by
    ``SafetyActionDispatcher`` (alerts), reminder-fired announcements, and
    ambient proactive notifications -- three call sites needing the exact
    same non-blocking-speak-with-listener-pause behavior was the point
    (Rule of Three) this stopped being three copies of the same ten lines.
    """
    def _run() -> None:
        if listener is not None:
            listener.set_paused(True)
        try:
            speaker.speak(message)
        finally:
            if listener is not None:
                listener.set_paused(False)

    threading.Thread(target=_run, daemon=True).start()


_AMBIENT_EVENT_PHRASES = {
    "PERSON_ENTERED_ZONE": "Someone entered the {zone}.",
    "PERSON_LEFT_ZONE": "Someone left the {zone}.",
    "VEHICLE_ARRIVED": "A vehicle arrived at the {zone}.",
    "PACKAGE_DELIVERED": "A package was delivered at the {zone}.",
}


def _describe_ambient_event(event: "AmbientEvent") -> str:
    template = _AMBIENT_EVENT_PHRASES.get(event.event_type, "Something happened at the {zone}.")
    return template.format(zone=event.zone or "monitored area")


def _encode_image(image: np.ndarray) -> str:
    return encode_image_b64(image, max_dimension=1024, quality=85)


class ChildSafetyMonitor:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.detector = YoloDetector(settings)
        self.inspector = OpenAIBehaviorInspector(settings)
        self.activity_logger = EventStore(
            settings.monitoring.event_log_directory,
            retention_days=settings.monitoring.event_retention_days,
        )
        self.workers = {
            config.id: CameraWorker(config)
            for config in settings.cameras
        }
        # Shared across the alert dispatcher and (when voice control is
        # active) the realtime voice agent -- see ``SafetyActionDispatcher``
        # and cli.py's run_voice_monitor.
        self.playback_lock = threading.Lock()
        # Tool-calling agent runtime (TDD §3/§7): one registry/executor/audit
        # trail shared by every tool call the voice agent makes, regardless
        # of which specific tool is invoked. Also owns reminder persistence
        # and scheduling (REM-001..005) -- see agent/composition.py.
        agent_components = build_agent_runtime(settings, get_openai_client(settings), camera_workers=self.workers)
        self.agent_runtime = agent_components.agent_runtime
        self.reminder_scheduler = agent_components.reminder_scheduler
        self._vision_context = agent_components.vision_context
        self._automation_context = agent_components.automation_context
        self.speaker = RealtimeVoiceAgent(
            settings,
            camera_workers=self.workers,
            activity_logger=self.activity_logger,
            playback_lock=self.playback_lock,
            agent_runtime=self.agent_runtime,
        )
        self.dispatcher = SafetyActionDispatcher(
            settings.monitoring, self.speaker, playback_lock=self.playback_lock
        )
        # ``self.speaker`` (the only thing that can announce a fired
        # reminder aloud) doesn't exist until just above, so this is wired
        # after construction rather than passed into build_agent_runtime --
        # same "set by the caller" pattern SafetyActionDispatcher.voice_listener
        # already uses (see cli.py's run_voice_monitor). Starting the
        # scheduler here (not in build_agent_runtime) means any reminder
        # overdue from before this process started fires with a working
        # on_fire handler already attached, not silently into a no-op.
        self.reminder_scheduler.on_fire = self._speak_reminder
        self.reminder_scheduler.start()
        # Ambient event layer (SRS §7): a second, independent per-camera
        # tracking pass (see perception/adapter.py's module docstring for
        # why it can't reuse this class's own detector) that turns raw
        # tracked detections into semantic events, on the same asyncio loop
        # the tool-calling agent already runs on. Wired the same
        # after-construction way as reminder_scheduler.on_fire, for the
        # same reason -- self.speaker doesn't exist until just above.
        assistant_dir = Path(settings.monitoring.event_log_directory).parent / "assistant"
        self.ambient = build_ambient_layer(settings, self.workers, self.agent_runtime, assistant_dir)
        self.ambient.on_notify = self._speak_ambient_notification
        # Visual memory (MEM-004, Phase 7): a second, independent subscriber
        # to the same ambient event bus, persisting queryable observations
        # for the vision.search_memory/recent_events tools. Needs
        # self.ambient's event_bus, so it's built here, after -- and the
        # vision.* tools registered earlier (inside build_agent_runtime)
        # get their store/processor references only now, for the same
        # "doesn't exist yet at registration time" reason on_notify/on_fire
        # are wired late (see tools/vision.py's VisionMemoryContext).
        self.memory = build_memory_layer(settings, self.workers, self.ambient, self.agent_runtime, assistant_dir)
        self._vision_context.event_processor = self.ambient.event_processor
        self._vision_context.ambient_store = self.ambient.event_store
        self._vision_context.visual_store = self.memory.store
        # Automation engine (Phase 8): a fourth consumer of the ambient
        # event bus (AmbientEventStore/ProactivePolicy from Phase 6,
        # VisualMemoryRecorder from Phase 7, this), plus its own cron
        # scheduler for schedule-triggered rules. start() re-arms
        # persisted schedule rules immediately, matching
        # reminder_scheduler.start()'s precedent above -- unlike
        # self.ambient.start(), there's nothing camera-related to wait for.
        self.automation = build_automation_layer(settings, self.ambient, self.agent_runtime, assistant_dir)
        self._automation_context.store = self.automation.store
        self._automation_context.engine = self.automation.engine
        self.automation.start()
        self._last_analysis_at: dict[str, float] = {
            config.id: 0.0 for config in settings.cameras
        }
        self._analysis_interval = settings.monitoring.analysis_interval_seconds
        self._snapshot_directory = Path(settings.monitoring.snapshot_directory)
        self._alert_retention_days = settings.monitoring.alert_retention_days
        self._last_snapshot_prune_at = 0.0

    def _speak_reminder(self, reminder: "Reminder") -> None:
        """Speak a due reminder aloud (see ``_speak_with_listener_paused``)."""
        _speak_with_listener_paused(self.speaker, self.dispatcher.voice_listener, f"Reminder: {reminder.title}")

    def _speak_ambient_notification(self, event: "AmbientEvent") -> None:
        """Speak a proactively-surfaced ambient event (AMB-006) aloud.
        Called from the agent runtime's event loop thread (via
        ``ambient.composition.AmbientComponents.on_notify``), same as
        ``_speak_reminder`` -- see ``_speak_with_listener_paused``.
        """
        _speak_with_listener_paused(self.speaker, self.dispatcher.voice_listener, _describe_ambient_event(event))

    def run(self) -> None:
        self._snapshot_directory.mkdir(parents=True, exist_ok=True)

        for worker in self.workers.values():
            worker.start()
        self.ambient.start()

        LOGGER.info(
            "Started child-safety monitoring for %d cameras",
            len(self.workers),
        )

        try:
            while True:
                due: list[tuple[str, CameraFrame, list[Detection]]] = []

                for camera_id, worker in self.workers.items():
                    frame = worker.get_latest()
                    if frame is None:
                        continue

                    now = time.monotonic()
                    if now - self._last_analysis_at[camera_id] < self._analysis_interval:
                        continue

                    self._last_analysis_at[camera_id] = now
                    # YOLO detection is fast/local; keep it on the main thread
                    # (a single shared model instance isn't safe to call from
                    # multiple threads concurrently).
                    _, detections = self.detector.detect(frame.image)
                    due.append((camera_id, frame, detections))

                if due:
                    # ``inspect()`` is a network-bound OpenAI call, so running
                    # cameras one after another multiplies alert latency by
                    # the number of cameras. Run them concurrently instead so
                    # the cycle time is bounded by the slowest single call.
                    threads = [
                        threading.Thread(
                            target=self._inspect_and_handle,
                            args=(camera_id, frame, detections),
                            daemon=True,
                        )
                        for camera_id, frame, detections in due
                    ]
                    for thread in threads:
                        thread.start()
                    for thread in threads:
                        thread.join()
                else:
                    time.sleep(0.05)

                self._maybe_prune_snapshots()
        except KeyboardInterrupt:
            LOGGER.info("Stopping child-safety monitoring.")
        finally:
            for worker in self.workers.values():
                worker.stop()

    def _inspect_and_handle(
        self,
        camera_id: str,
        frame: CameraFrame,
        detections: list[Detection],
    ) -> None:
        """Run the vision inspection for one camera's frame and dispatch any
        resulting alert. Safe to run concurrently across cameras: each call
        only touches per-camera-keyed state in ``dispatcher``/``activity_logger``.
        """
        try:
            assessment = self.inspector.inspect(
                frame.image,
                camera_id=camera_id,
                zone=frame.zone,
                detections=detections,
            )

            LOGGER.info(
                "camera=%s zone=%s risk=%s topic=%s summary=%s",
                camera_id,
                frame.zone,
                assessment.risk_level,
                assessment.matched_topic_id or "none",
                assessment.summary,
            )

            detection_counts: dict[str, int] = {}
            for detection in detections:
                detection_counts[detection.class_name] = (
                    detection_counts.get(detection.class_name, 0) + 1
                )

            self.activity_logger.log(
                camera_id=camera_id,
                zone=frame.zone,
                assessment=assessment,
                detection_counts=detection_counts,
            )

            if not assessment.should_alert:
                self.dispatcher.clear_alert(f"{camera_id}:*")
                self.dispatcher.clear_pending(camera_id)
                return

            topic = self._topic_by_id(assessment.matched_topic_id)
            if topic is None:
                return

            # Every configured topic requires a child to be present. YOLO is
            # a more reliable (if imperfect) "is anyone actually there?"
            # signal than the vision model's freeform description, so treat
            # a should_alert=true with zero detected people as a likely
            # hallucination and suppress it rather than fire/speak.
            if not any(detection.class_name == "person" for detection in detections):
                LOGGER.warning(
                    "camera=%s topic=%s should_alert=true but no person detected "
                    "by YOLO; suppressing as a likely false positive. summary=%s",
                    camera_id,
                    topic.id,
                    assessment.summary,
                )
                self.dispatcher.clear_alert(f"{camera_id}:*")
                self.dispatcher.clear_pending(camera_id)
                return

            # Require several consecutive cycles to agree before actually
            # firing, so a single noisy/misread frame doesn't trigger an
            # alert on its own (see MonitoringSettings.alert_confirmation_frames).
            if not self.dispatcher.confirm(camera_id, topic.id):
                return

            snapshot_path = self._save_snapshot(
                frame.image,
                camera_id=camera_id,
                topic=topic.id,
            )
            event = SafetyEvent(
                camera_id=camera_id,
                zone=frame.zone,
                topic=topic,
                assessment=assessment,
                snapshot_path=snapshot_path,
            )
            self.dispatcher.fire(event)
        except Exception as exc:
            LOGGER.error("Analysis failed for camera=%s: %s", camera_id, exc)

    def _topic_by_id(self, topic_id: str | None) -> MonitoringTopic | None:
        if topic_id is None:
            return None

        for topic in self.settings.monitoring.topics:
            if topic.id == topic_id:
                return topic

        return None

    def _save_snapshot(self, image: np.ndarray, camera_id: str, topic: str) -> Path:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        path = self._snapshot_directory / f"{timestamp}_{camera_id}_{topic}.jpg"
        if not cv2.imwrite(str(path), image):
            raise RuntimeError(f"Could not write snapshot: {path}")
        return path

    def _maybe_prune_snapshots(self) -> None:
        """Delete alert snapshot images older than ``alert_retention_days``,
        checked at most once an hour so a long-running device doesn't fill
        its SD card with alert screenshots over weeks/months.
        """
        if self._alert_retention_days <= 0:
            return

        now = time.monotonic()
        if now - self._last_snapshot_prune_at < 3600:
            return
        self._last_snapshot_prune_at = now

        cutoff = time.time() - (self._alert_retention_days * 86400)
        removed = 0
        try:
            for path in self._snapshot_directory.glob("*.jpg"):
                try:
                    if path.stat().st_mtime < cutoff:
                        path.unlink()
                        removed += 1
                except OSError:
                    continue
            if removed:
                LOGGER.info(
                    "Pruned %d alert snapshot(s) older than %d days",
                    removed,
                    self._alert_retention_days,
                )
        except Exception as exc:
            LOGGER.warning("Snapshot pruning failed: %s", exc)