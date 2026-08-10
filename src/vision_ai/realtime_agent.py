"""OpenAI Realtime API voice agent.

Replaces the previous discrete speech-to-text -> chat completion ->
text-to-speech pipeline (the old ``VoiceQueryHandler`` in voice.py, and the
TTS providers formerly in ``audio_providers.py``) with a single
low-latency, bidirectional-audio-streaming session against OpenAI's
Realtime API (``gpt-realtime``). Speech in, speech out, no discrete STT/LLM/TTS
round trips -- and the server's own VAD handles turn-taking and
barge-in/interruption natively, so no manual busy-flag/query-queue plumbing
is needed (unlike the old pipeline).

Two entry points:
  * ``speak()`` -- one-shot, non-conversational TTS used for proactive
    child-safety alerts (see guardian.py's ``SafetyActionDispatcher``) and
    the wake-word greeting. Opens a session, asks the model to say the
    given text verbatim, plays the resulting audio, and closes.
  * ``run_conversation()`` -- the full interactive assistant: greets the
    user, then streams microphone audio to the model and plays back its
    spoken replies until the user goes quiet for
    ``REALTIME_IDLE_TIMEOUT_SECONDS`` (via the session's own
    ``idle_timeout_ms`` turn-detection setting) or says goodbye.
    Function/tool calling lets the model pull today's activity log
    (``get_daily_summary``) -- still hardcoded here, since it reads the
    child-safety-specific ``EventStore`` and has no VIS-*/MEM-* requirement
    asking for it to move -- plus anything registered in the shared tool
    registry (``web.search``, ``reminder.*``, ``vision.*``, ...), announced
    and dispatched generically via ``_tool_definitions()``/``_execute_tool()``
    (TOOL-008; see agent/composition.py for what's actually registered).
    ``describe_camera`` was this module's other hardcoded special case
    through Phase 6; Phase 7 migrated it into the registry as
    ``vision.describe_scene`` (VIS-003), so it now reaches the model
    through the same generic path as every other tool.
"""
from __future__ import annotations

import base64
import json
import logging
import queue
import threading
from datetime import datetime
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import numpy as np

try:
    import sounddevice as sd
    SOUNDDEVICE_AVAILABLE = True
except (ImportError, OSError):
    sd = None
    SOUNDDEVICE_AVAILABLE = False

from .audio_providers import get_openai_client
from .event_store import EventStore
from .multi_camera import CameraWorker
from .security.authorization import Origin, Principal
from .tools.base import ErrorCode
from .voice import _resample_pcm16, _resolve_output_device, _suppress_alsa_warnings

if TYPE_CHECKING:
    from .agent.runtime import AgentRuntime
    from .config import Settings

LOGGER = logging.getLogger(__name__)

# gpt-realtime's audio format is fixed at 24 kHz mono 16-bit PCM for both
# input and output (OpenAI's `audio/pcm` format).
REALTIME_SAMPLE_RATE = 24000

_PCM_FORMAT = {"type": "audio/pcm", "rate": REALTIME_SAMPLE_RATE}

_GOODBYE_PHRASES = (
    "goodbye", "good bye", "bye", "that's all", "that will be all",
    "stop listening", "never mind", "nothing else", "that is all",
)

# No multi-user concept exists yet, so every voice tool call uses one fixed
# principal with this scope set -- named at module level (rather than
# inline in __init__) so it's directly testable without constructing a
# full RealtimeVoiceAgent (which requires PortAudio + a real API key).
# Extend this set as new tool categories are added; a tool's own
# `permissions` (ToolMetadata) is what actually gates it per-call --
# this is just what the voice surface, specifically, grants.
VOICE_PRINCIPAL_SCOPES = frozenset({
    "web.read", "reminder.read", "reminder.write",
    "calendar.read", "calendar.write",
    "email.read", "email.write", "email.send",
    "files.read", "documents.write",
    "vision.read",
    "automation.read", "automation.write",
})

SYSTEM_INSTRUCTIONS = """
You are the voice assistant for a smart home child-safety monitoring
system. You can look at a live description of any configured camera/zone
(vision.describe_scene), check what's currently present in a zone or
being tracked (vision.current_scene/vision.detected_objects), search past
visual activity (vision.search_memory) or recent vision events
(vision.recent_events) -- always prefer these over guessing when asked
about who/what was seen earlier -- review today's activity log
(get_daily_summary), search the web for anything not already known
(web_search), manage reminders (reminder.create/list/update/cancel),
manage the calendar (calendar.list_events/find_events/check_availability/
create_event/update_event/cancel_event), handle email
(email.search/read/draft/send), and read or create files in the user's
approved folders (files.list/files.read,
documents.create_word/create_powerpoint/create_pdf). You can also set up
automations (automation.create_rule/list_rules/delete_rule) that
automatically run an existing tool when an ambient event happens (e.g.
someone arrives) or on a schedule (a cron expression) -- only tools that
never need confirmation can be used this way, since nobody is there to
confirm it when it fires unattended; explain that limitation if asked to
automate something like sending an email or creating a calendar event.
When a tool needs a time you weren't given as an absolute date, work it out
yourself from the current date/time below before calling it -- these tools
expect an exact timestamp, not phrases like "in 30 minutes".

To summarize a document or answer a question about one, call files.read
(it may take more than one call for a long file -- keep calling it with the
given offset until there's no more to read), then answer from what it
returned yourself; there is no separate summarize tool.

Email always goes through a draft first: email.draft creates it (this does
not send anything), and only email.send actually sends it -- always create
the draft, tell the user what it says, and let them explicitly ask you to
send it. Never call email.send right after email.draft without the user
having said something affirmative about that specific draft in between.

Creating, changing, or cancelling a calendar event, and sending an email,
always ask for your confirmation first: the tool call will come back with a
message describing exactly what it's about to do instead of doing it. Read
that message to the user verbatim (or close to it) and ask them to
confirm. If they agree, call confirm_action with the token from that
result; if they decline or change their mind, call cancel_action with the
same token. Never call confirm_action unless the user has just said
something affirmative about that specific pending action.

Keep spoken replies short, natural, and conversational -- this is a spoken
conversation, not a written report.
""".strip()


def _language_directive(language: str) -> str:
    # The Realtime API otherwise matches whatever language it hears in the
    # input audio (or picks one arbitrarily for a greeting with no prior
    # user speech), and a session has no notion of a "default" language --
    # so this must be restated in every instructions payload sent to the
    # model, not just once at session setup.
    return f"Always speak and respond in {language}, regardless of what language you hear."


def _time_directive(local_timezone: str) -> str:
    # Without this, the model has no anchor for "now" and can't resolve
    # relative reminder phrases ("in 30 minutes", "tomorrow at 5pm") into
    # the absolute ISO-8601 timestamps reminder tools require (DATA-005) --
    # recomputed per call (not a module constant) since "now" changes.
    now = datetime.now(ZoneInfo(local_timezone))
    return (
        f"The current date and time is {now.strftime('%A, %B %d, %Y, %H:%M')} "
        f"({local_timezone}), ISO-8601: {now.isoformat()}."
    )


def _is_goodbye(text: str) -> bool:
    lower = text.strip().lower()
    return any(phrase in lower for phrase in _GOODBYE_PHRASES)


class _AudioPlayer:
    """Background playback of 24kHz mono PCM16 chunks from the Realtime API.

    Runs on its own thread so the caller's event-reading loop never blocks
    on ``stream.write()``.
    """

    def __init__(self) -> None:
        self._queue: "queue.Queue[bytes | None]" = queue.Queue()
        self._buffer = bytearray()
        self._lock = threading.Lock()
        self._closing = False
        self._done = threading.Event()
        self._device = _resolve_output_device()
        # The output device may not support the Realtime API's fixed 24kHz
        # format natively (e.g. USB headsets are commonly 44.1/48kHz-only
        # and PortAudio/ALSA won't rate-convert a raw hw: device for us) --
        # resample each chunk to whatever rate the device actually supports.
        self._output_rate = REALTIME_SAMPLE_RATE
        try:
            if self._device is not None:
                info = sd.query_devices(self._device)
                self._output_rate = int(info["default_samplerate"])
        except Exception as exc:
            LOGGER.debug("Could not query output device sample rate: %s", exc)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _callback(self, outdata: Any, frames: int, time_info: Any, status: Any) -> None:
        # Runs on PortAudio's own audio thread, not a Python thread -- must
        # stay short so it doesn't hold the GIL for long (see _capture_mic).
        if status:
            LOGGER.debug("Audio playback status: %s", status)
        needed = len(outdata)
        with self._lock:
            while len(self._buffer) < needed and not self._closing:
                try:
                    chunk = self._queue.get_nowait()
                except queue.Empty:
                    break
                if chunk is None:
                    self._closing = True
                    break
                self._buffer.extend(chunk)
            take = bytes(self._buffer[:needed])
            del self._buffer[:needed]
            finished = self._closing and not self._buffer and self._queue.empty()
        outdata[: len(take)] = take
        if len(take) < needed:
            outdata[len(take) :] = b"\x00" * (needed - len(take))
        if finished:
            raise sd.CallbackStop

    def _run(self) -> None:
        try:
            with _suppress_alsa_warnings():
                with sd.RawOutputStream(
                    samplerate=self._output_rate,
                    channels=1,
                    dtype="int16",
                    device=self._device,
                    callback=self._callback,
                ) as stream:
                    while stream.active:
                        sd.sleep(50)
        except Exception as exc:
            LOGGER.warning("Could not open audio output stream: %s", exc)
        finally:
            self._done.set()

    def feed(self, chunk: bytes) -> None:
        if self._output_rate != REALTIME_SAMPLE_RATE:
            pcm = np.frombuffer(chunk, dtype=np.int16)
            chunk = _resample_pcm16(pcm, REALTIME_SAMPLE_RATE, self._output_rate).tobytes()
        self._queue.put(chunk)

    def clear(self) -> None:
        """Drop any queued-but-not-yet-played audio (used on user barge-in)."""
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass
        with self._lock:
            self._buffer.clear()

    def close(self) -> None:
        self._queue.put(None)
        self._done.wait(timeout=3)


class RealtimeVoiceAgent:
    """Owns all spoken interaction via the OpenAI Realtime API."""

    def __init__(
        self,
        settings: "Settings",
        camera_workers: "dict[str, CameraWorker] | None" = None,
        activity_logger: "EventStore | None" = None,
        playback_lock: "threading.Lock | None" = None,
        agent_runtime: "AgentRuntime | None" = None,
    ) -> None:
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required for the realtime voice agent.")
        if not SOUNDDEVICE_AVAILABLE:
            raise RuntimeError(
                "Voice control requires PortAudio. Install with: sudo apt install portaudio19-dev"
            )

        self.settings = settings
        self._client = get_openai_client(settings)
        self.camera_workers = camera_workers or {}
        self.activity_logger = activity_logger
        # Tool calls this agent makes (currently just web_search) go through
        # the shared ToolRegistry/ToolExecutor via this bridge instead of a
        # method on this class -- see agent/runtime.py. No multi-user
        # concept exists yet, so every call uses the same local principal;
        # this is revisited once Phase 3+ needs real per-user scopes.
        self._agent_runtime = agent_runtime
        self._principal = Principal(
            user_id="local_user", scopes=VOICE_PRINCIPAL_SCOPES, origin=Origin.USER_INTERACTIVE
        )
        # Rebuilt by _tool_definitions() each session: maps the
        # Realtime-safe function name announced to the model (dots aren't
        # allowed in Realtime function names) back to the real, dotted
        # registry name _execute_tool needs to invoke.
        self._tool_name_map: dict[str, str] = {}
        # Only used to serialize `speak()` calls (proactive alerts and the
        # conversation greeting) against each other. `run_conversation()`
        # deliberately does NOT hold this for its whole duration -- a
        # child-safety alert must never wait behind an in-progress voice
        # chat, so overlapping audio in that rare case is an accepted
        # trade-off over a delayed safety alert.
        self.playback_lock = playback_lock or threading.Lock()

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def _camera_catalog_text(self) -> str:
        if not self.camera_workers:
            return "No cameras are currently configured."
        lines = [
            f"- {worker.config.id} (zone: {worker.config.zone}, name: {worker.config.name})"
            for worker in self.camera_workers.values()
        ]
        return "Configured cameras:\n" + "\n".join(lines)

    def _tool_definitions(self) -> list[dict]:
        tools: list[dict] = [
            {
                "type": "function",
                "name": "get_daily_summary",
                "description": (
                    "Get a summary of today's monitored activity and any "
                    "notable safety events across all cameras."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
            {
                "type": "function",
                "name": "confirm_action",
                "description": (
                    "Confirm and actually run a pending action (e.g. creating/"
                    "changing/cancelling a calendar event) that a previous tool "
                    "call said needs confirmation. Only call this after the user "
                    "has clearly agreed to that specific action."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "token": {
                            "type": "string",
                            "description": "The token from the pending action's result.",
                        }
                    },
                    "required": ["token"],
                },
            },
            {
                "type": "function",
                "name": "cancel_action",
                "description": "Discard a pending action the user declined or changed their mind about.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "token": {
                            "type": "string",
                            "description": "The token from the pending action's result.",
                        }
                    },
                    "required": ["token"],
                },
            },
        ]

        # Every tool in the shared ToolRegistry that this principal's scopes
        # permit is announced automatically (TOOL-008) -- adding a new
        # scoped tool (e.g. reminder.*) needs no changes here or in
        # _execute_tool. The Realtime API rejects dots in function names, so
        # registry names ("reminder.create") are mangled to Realtime-safe
        # ones ("reminder_create") and mapped back on dispatch.
        self._tool_name_map = {}
        if self._agent_runtime is not None:
            for schema in self._agent_runtime.registry.schemas_for(self._principal):
                real_name = schema["name"]
                safe_name = real_name.replace(".", "_")
                self._tool_name_map[safe_name] = real_name
                tools.append({**schema, "name": safe_name})

        return tools

    def _get_daily_summary(self) -> str:
        if self.activity_logger is None:
            return "Activity history is not available right now."

        entries = self.activity_logger.query_today(limit=500)
        if not entries:
            return "No activity has been logged yet today."

        zone_counts: dict[str, int] = {}
        notable: list[str] = []
        for entry in entries:
            zone_counts[entry["zone"]] = zone_counts.get(entry["zone"], 0) + 1
            if entry.get("risk_level") not in (None, "low"):
                notable.append(f"{entry['zone']}: {entry.get('summary', '')}")

        lines = [f"{len(entries)} observations logged today across {len(zone_counts)} zone(s)."]
        for zone, count in zone_counts.items():
            lines.append(f"- {zone}: {count} observations")
        if notable:
            lines.append("Notable events:")
            lines.extend(f"- {item}" for item in notable[-10:])
        else:
            lines.append("No notable safety events today.")
        return "\n".join(lines)

    def _invoke_registered_tool(self, real_name: str, arguments: dict[str, Any]) -> str:
        # The one bridge every registry tool call passes through, regardless
        # of which specific tool: validated, authorized, executed, and
        # audited by ToolExecutor.invoke via AgentRuntime.invoke_sync
        # (TDD §3) -- nothing here is tool-specific.
        if self._agent_runtime is None:
            LOGGER.warning("Tool '%s' called with no agent_runtime configured.", real_name)
            return "That's currently unavailable."
        result = self._agent_runtime.invoke_sync(real_name, arguments, self._principal)
        if result.error_code == ErrorCode.PENDING_CONFIRMATION:
            # The function_call_output the Realtime API expects is plain
            # text -- result.metadata["token"] would otherwise be silently
            # dropped here, making confirm_action/cancel_action impossible
            # to call (there'd be nothing for the model to pass as `token`).
            token = result.metadata.get("token", "")
            return f"{result.message} [confirmation_token: {token}]"
        if result.success:
            return result.message or "Done."
        return result.message or result.error or "That request failed."

    def _web_search(self, query: str) -> str:
        # Thin, name-stable wrapper over the generic path above -- kept as
        # its own method mainly so tests can exercise WEB-001's migration
        # in isolation (see tests/test_web_search_characterisation.py); the
        # live dispatch in _execute_tool below reaches the same code path
        # generically, via the name map, for every registered tool.
        return self._invoke_registered_tool("web.search", {"query": query})

    def _confirm_action(self, token: str) -> str:
        if self._agent_runtime is None:
            return "That's currently unavailable."
        result = self._agent_runtime.redeem_sync(token, self._principal)
        if result.success:
            return result.message or "Done."
        return result.message or result.error or "That confirmation is no longer valid."

    def _cancel_action(self, token: str) -> str:
        if self._agent_runtime is None:
            return "That's currently unavailable."
        result = self._agent_runtime.decline_sync(token, self._principal)
        if result.success:
            return result.message or "Cancelled."
        return result.message or result.error or "That confirmation is no longer valid."

    def _execute_tool(self, name: str, arguments: dict[str, Any]) -> str:
        try:
            if name == "get_daily_summary":
                return self._get_daily_summary()
            if name == "confirm_action":
                return self._confirm_action(str(arguments.get("token", "")))
            if name == "cancel_action":
                return self._cancel_action(str(arguments.get("token", "")))
            real_name = self._tool_name_map.get(name)
            if real_name is not None:
                return self._invoke_registered_tool(real_name, arguments)
            return f"Unknown tool '{name}'."
        except Exception as exc:
            LOGGER.warning("Tool '%s' failed: %s", name, exc)
            return "That request failed unexpectedly."

    # ------------------------------------------------------------------
    # One-shot speech (alerts, greeting)
    # ------------------------------------------------------------------

    def speak(self, text: str, stop_event: "threading.Event | None" = None) -> None:
        """Speak *text* verbatim via a brand-new, single-turn realtime session."""
        with self.playback_lock:
            player = _AudioPlayer()
            try:
                with self._client.realtime.connect(model=self.settings.realtime_model) as connection:
                    connection.session.update(
                        session={
                            "type": "realtime",
                            "output_modalities": ["audio"],
                            "audio": {
                                "output": {
                                    "voice": self.settings.realtime_voice,
                                    "format": _PCM_FORMAT,
                                }
                            },
                        }
                    )
                    connection.response.create(
                        response={
                            "instructions": (
                                f"{_language_directive(self.settings.realtime_language)} "
                                "Speak the following message aloud, verbatim, in a "
                                f'calm, clear voice, with no additional commentary: "{text}"'
                            )
                        }
                    )
                    for event in connection:
                        if stop_event is not None and stop_event.is_set():
                            break
                        if event.type == "response.output_audio.delta":
                            player.feed(base64.b64decode(event.delta))
                        elif event.type in ("response.done", "error"):
                            break
            except Exception as exc:
                LOGGER.warning("Realtime speak() failed (%s): %s", text, exc)
            finally:
                player.close()

    # ------------------------------------------------------------------
    # Full conversation
    # ------------------------------------------------------------------

    def run_conversation(self, mic_sample_rate: int) -> None:
        """Own the full spoken conversation until the user goes quiet or says
        goodbye. Called synchronously from ``VoiceListener``'s wake-word
        thread -- wake-word detection is naturally paused for the duration
        since that thread is blocked here.
        """
        idle_ms = max(1000, int(self.settings.realtime_idle_timeout_seconds * 1000))
        player = _AudioPlayer()
        stop_capture = threading.Event()
        call_names: dict[str, str] = {}

        try:
            with self._client.realtime.connect(model=self.settings.realtime_model) as connection:
                connection.session.update(
                    session={
                        "type": "realtime",
                        "instructions": (
                            f"{_language_directive(self.settings.realtime_language)}\n"
                            f"{_time_directive(self.settings.local_timezone)}\n\n"
                            f"{SYSTEM_INSTRUCTIONS}\n\n{self._camera_catalog_text()}"
                        ),
                        "output_modalities": ["audio"],
                        "audio": {
                            "input": {
                                "format": _PCM_FORMAT,
                                "turn_detection": {
                                    "type": "server_vad",
                                    "idle_timeout_ms": idle_ms,
                                },
                            },
                            "output": {
                                "voice": self.settings.realtime_voice,
                                "format": _PCM_FORMAT,
                            },
                        },
                        "tools": self._tool_definitions(),
                    }
                )

                capture_thread = threading.Thread(
                    target=self._capture_mic,
                    args=(connection, mic_sample_rate, stop_capture),
                    daemon=True,
                )
                capture_thread.start()

                connection.response.create(
                    response={
                        "instructions": (
                            f"{_language_directive(self.settings.realtime_language)} "
                            'Greet the user briefly, e.g. "Yes, how can I help?"'
                        )
                    }
                )
                self._drive_conversation(connection, player, call_names)
        except Exception as exc:
            LOGGER.error("Realtime conversation failed: %s", exc)
        finally:
            stop_capture.set()
            player.close()

    def _capture_mic(self, connection: Any, mic_sample_rate: int, stop_event: threading.Event) -> None:
        frame_size = max(1, int(mic_sample_rate * 0.02))  # ~20ms chunks

        def callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:
            # Runs on PortAudio's own audio thread. Blocking `stream.read()`
            # in a tight loop instead (the previous implementation) is a
            # plain CFFI ABI-mode call that never releases the GIL while
            # blocked -- looping it for the whole conversation starved every
            # other Python thread (camera workers, HTTP calls) for the
            # entire conversation. Callback mode keeps the GIL held only for
            # the brief resample+send below, not while waiting on audio.
            if status:
                LOGGER.debug("Mic capture status: %s", status)
            pcm = _resample_pcm16(indata[:, 0], mic_sample_rate, REALTIME_SAMPLE_RATE)
            try:
                connection.input_audio_buffer.append(
                    audio=base64.b64encode(pcm.tobytes()).decode("ascii")
                )
            except Exception as exc:
                LOGGER.debug("Failed to stream mic frame: %s", exc)

        try:
            with _suppress_alsa_warnings():
                with sd.InputStream(
                    device=sd.default.device[0],
                    samplerate=mic_sample_rate,
                    channels=1,
                    blocksize=frame_size,
                    dtype=np.int16,
                    callback=callback,
                ):
                    stop_event.wait()
        except Exception as exc:
            if not stop_event.is_set():
                LOGGER.warning("Microphone capture failed during conversation: %s", exc)

    def _drive_conversation(
        self, connection: Any, player: _AudioPlayer, call_names: dict[str, str]
    ) -> None:
        for event in connection:
            etype = event.type

            if etype == "response.output_audio.delta":
                player.feed(base64.b64decode(event.delta))
            elif etype == "input_audio_buffer.speech_started":
                # Server-side VAD auto-interrupts/cancels the active response
                # (native barge-in); drop any audio we already queued so
                # playback doesn't keep going over the user.
                player.clear()
            elif etype == "response.output_item.added":
                item = event.item
                if getattr(item, "type", None) == "function_call" and item.call_id:
                    call_names[item.call_id] = item.name
            elif etype == "response.function_call_arguments.done":
                name = call_names.pop(event.call_id, None)
                try:
                    arguments = json.loads(event.arguments or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                result = self._execute_tool(name or "", arguments)
                connection.conversation.item.create(
                    item={
                        "type": "function_call_output",
                        "call_id": event.call_id,
                        "output": result,
                    }
                )
                connection.response.create()
            elif etype == "conversation.item.input_audio_transcription.completed":
                LOGGER.info("Heard: %s", event.transcript)
                if _is_goodbye(event.transcript):
                    return
            elif etype == "input_audio_buffer.timeout_triggered":
                LOGGER.info("Conversation idle timeout reached; ending conversation.")
                return
            elif etype == "error":
                LOGGER.warning("Realtime conversation error: %s", getattr(event, "error", event))
