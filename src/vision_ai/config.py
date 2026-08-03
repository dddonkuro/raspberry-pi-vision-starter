from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml
from dotenv import load_dotenv


@dataclass(frozen=True)
class CameraConfig:
    id: str
    name: str
    zone: str
    type: str
    enabled: bool = True

    url: str | None = None
    device: int = 0

    width: int = 640
    height: int = 480
    fps: int = 15

    frame_skip: int = 0
    rtsp_transport: str = "tcp"
    # RTSP streams decoded via FFmpeg tend to accumulate internal demuxer
    # buffering the longer a connection stays open — `CAP_PROP_BUFFERSIZE`
    # is not reliably honored by the FFmpeg backend for network sources —
    # so frames can silently drift further and further behind real time the
    # longer the process runs (unlike USB/V4L2 cameras, which aren't
    # affected). Proactively reconnecting periodically resets this drift.
    # Only applies to `type: rtsp`; 0 disables periodic reconnects.
    rtsp_reconnect_seconds: int = 300


@dataclass(frozen=True)
class MonitoringTopic:
    id: str
    label: str
    description: str
    # Used only if the LLM call fails or omits an alert_message; the normal
    # path is a message generated dynamically per-event by the vision model.
    fallback_alert_message: str


@dataclass(frozen=True)
class MonitoringSettings:
    analysis_interval_seconds: float
    alert_cooldown_seconds: int
    # How many consecutive analysis cycles must agree the same topic is
    # unsafe before an alert actually fires. Each cycle is an independent,
    # memoryless snapshot judgment from the vision model, so a single
    # hallucinated/misread frame (e.g. a dim frame misread as "child
    # reaching for something") used to trigger an immediate alert. Requiring
    # >1 consecutive agreeing frames filters out one-off noise at the cost
    # of a small extra delay (roughly this many analysis_interval_seconds).
    # Set to 1 to restore the old immediate-fire behavior.
    alert_confirmation_frames: int
    snapshot_directory: str
    event_log_directory: str
    alert_webhook_url: str | None
    topics: tuple[MonitoringTopic, ...]
    # How long to keep persisted data before it's pruned automatically, so a
    # long-running device doesn't fill up its SD card over weeks/months.
    event_retention_days: int
    alert_retention_days: int


@dataclass(frozen=True)
class Settings:
    cameras: tuple[CameraConfig, ...]

    yolo_model: str
    yolo_image_size: int
    yolo_confidence: float
    yolo_classes: tuple[str, ...]
    yolo_tracker: str
    log_level: str
    openai_api_key: str | None
    openai_base_url: str | None
    openai_vision_model: str
    openai_chat_model: str
    monitoring: MonitoringSettings

    # Whether general/open-ended voice queries (news, current events, web
    # lookups) use OpenAI's built-in web_search tool for up-to-date answers,
    # instead of relying solely on the model's training data.
    enable_web_search: bool

    # Scene-description vision provider selection: "openai" (default vision
    # model), "moondream" (third-party vision-specific model, often more
    # accurate for scene description; see https://docs.moondream.ai/openai),
    # Qwen3-VL: open-source vision-language model, self-hosted via
    # Ollama/vLLM/any OpenAI-compatible server -- no per-request API cost).
    vision_provider: str
    moondream_api_key: str | None
    moondream_base_url: str
    moondream_vision_model: str
    qwen_vl_base_url: str
    qwen_vl_model: str
    qwen_vl_api_key: str | None

    # Real-time voice agent (OpenAI Realtime API, e.g. `gpt-realtime`):
    # replaces the old audio-to-text -> LLM -> text-to-speech pipeline with
    # a single low-latency, bidirectional-audio-streaming session. Speech
    # in, speech out, no discrete STT/TTS round trips. Triggered by the
    # local wake-word engine below; the model's own function/tool calling
    # decides when a query needs a camera scene description (Qwen/vision
    # provider), the day's activity log, or a live web search, versus
    # answering directly from the conversation itself.
    realtime_model: str
    realtime_voice: str
    # How long the realtime session waits for the user to say something
    # before ending the conversation and going back to wake-word listening.
    realtime_idle_timeout_seconds: float
    # The Realtime API otherwise infers reply language from whatever it
    # hears (background noise, another language spoken nearby, etc.) and
    # has no memory of a "default" language, so this is asserted explicitly
    # in every session/response instructions sent to the model.
    realtime_language: str

    # Voice provider selection (speech-to-text only -- used solely for the
    # optional cloud-STT wake-word fallback below when the local
    # openWakeWord engine isn't available; actual query audio is streamed
    # directly to/from the realtime voice agent above, no separate STT/TTS
    # step).
    stt_provider: str  # "openai" | "deepgram"

    # Deepgram credentials and model selection (STT fallback only)
    deepgram_api_key: str | None
    deepgram_stt_model: str   # e.g. "nova-2"

    # Local (offline) wake-word detection via openWakeWord. Runs entirely
    # on-device with no cloud STT calls and no account/API key required;
    # falls back to cloud-STT-based fuzzy wake-word matching if the
    # `openwakeword` package isn't installed.
    wake_word_model: str        # bundled keyword name (e.g. "hey_jarvis") or path to a custom .onnx/.tflite model
    wake_word_threshold: float  # detection score threshold (0-1)

    # Voice conversation behavior
    mic_sample_rate_cache_path: str

    @classmethod
    def load(cls) -> "Settings":
        load_dotenv()

        config_path = Path(
            os.getenv("CAMERA_CONFIG", "config/cameras.yaml")
        )

        if not config_path.exists():
            raise FileNotFoundError(
                f"Camera configuration not found: {config_path}"
            )

        with config_path.open("r", encoding="utf-8") as file:
            raw_config = yaml.safe_load(file) or {}

        raw_cameras = raw_config.get("cameras", [])

        cameras = tuple(
            CameraConfig(
                id=str(item["id"]),
                name=str(item.get("name", item["id"])),
                zone=str(item.get("zone", item["id"])),
                type=str(item["type"]).lower(),
                enabled=bool(item.get("enabled", True)),
                url=item.get("url"),
                device=int(item.get("device", 0)),
                width=int(item.get("width", 640)),
                height=int(item.get("height", 480)),
                fps=int(item.get("fps", 15)),
                frame_skip=max(0, int(item.get("frame_skip", 0))),
                rtsp_transport=str(
                    item.get("rtsp_transport", "tcp")
                ).lower(),
                rtsp_reconnect_seconds=int(
                    item.get("rtsp_reconnect_seconds", 300)
                ),
            )
            for item in raw_cameras
            if item.get("enabled", True)
        )

        if not cameras:
            raise ValueError("No enabled cameras were configured.")

        camera_ids = [camera.id for camera in cameras]

        if len(camera_ids) != len(set(camera_ids)):
            raise ValueError("Camera IDs must be unique.")

        monitoring = _load_monitoring_settings()

        class_names = tuple(
            value.strip()
            for value in os.getenv("YOLO_CLASSES", "").split(",")
            if value.strip()
        )

        return cls(
            cameras=cameras,
            yolo_model=os.getenv("YOLO_MODEL", "yolo26s.pt"),
            yolo_image_size=int(
                os.getenv("YOLO_IMAGE_SIZE", "320")
            ),
            yolo_confidence=float(
                os.getenv("YOLO_CONFIDENCE", "0.25")
            ),
            yolo_classes=class_names,
            yolo_tracker=os.getenv(
                "YOLO_TRACKER",
                "bytetrack.yaml",
            ),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            openai_base_url=os.getenv("OPENAI_BASE_URL") or None,
            openai_vision_model=os.getenv(
                "OPENAI_VISION_MODEL",
                "gpt-4o-mini",
            ),
            openai_chat_model=os.getenv(
                "OPENAI_CHAT_MODEL",
                "gpt-5",
            ),
            monitoring=monitoring,
            enable_web_search=os.getenv("ENABLE_WEB_SEARCH", "true").lower()
            in ("1", "true", "yes"),
            vision_provider=os.getenv("VISION_PROVIDER", "moondream").lower(),
            moondream_api_key=os.getenv("MOONDREAM_API_KEY") or None,
            moondream_base_url=os.getenv(
                "MOONDREAM_BASE_URL", "https://api.moondream.ai/v1"
            ),
            moondream_vision_model=os.getenv(
                "MOONDREAM_VISION_MODEL", "moondream3.1-9B-A2B"
            ),
            qwen_vl_base_url=os.getenv(
                "QWEN_VL_BASE_URL", "http://localhost:11434/v1"
            ),
            qwen_vl_model=os.getenv("QWEN_VL_MODEL", "qwen3-vl:8b"),
            qwen_vl_api_key=os.getenv("QWEN_VL_API_KEY") or None,
            realtime_model=os.getenv("REALTIME_MODEL", "gpt-realtime"),
            realtime_voice=os.getenv("REALTIME_VOICE", "marin"),
            realtime_idle_timeout_seconds=float(
                os.getenv("REALTIME_IDLE_TIMEOUT_SECONDS", "20")
            ),
            realtime_language=os.getenv("REALTIME_LANGUAGE", "English"),
            stt_provider=os.getenv("STT_PROVIDER", "openai").lower(),
            deepgram_api_key=os.getenv("DEEPGRAM_API_KEY") or None,
            deepgram_stt_model=os.getenv("DEEPGRAM_STT_MODEL", "nova-2"),
            wake_word_model=os.getenv("WAKE_WORD_MODEL", "hey_jarvis"),
            wake_word_threshold=float(os.getenv("WAKE_WORD_THRESHOLD", "0.5")),
            mic_sample_rate_cache_path=os.getenv(
                "MIC_SAMPLE_RATE_CACHE_PATH", "artifacts/.mic_sample_rate"
            ),
        )


def _default_topics() -> tuple[MonitoringTopic, ...]:
    return (
        MonitoringTopic(
            id="climbing_furniture",
            label="climbing furniture",
            description=(
                "A child is climbing, balancing on, or about to jump from a table, couch, chair, or other furniture."
            ),
            fallback_alert_message="Please get down right now. Keep your feet on the floor.",
        ),
        MonitoringTopic(
            id="kitchen_access",
            label="kitchen access",
            description=(
                "A child is entering the kitchen, approaching the stove, oven, knives, hot liquids, or another unsafe kitchen area."
            ),
            fallback_alert_message="Stop and leave the kitchen now.",
        ),
        MonitoringTopic(
            id="unsafe_edge",
            label="unsafe edge or height",
            description=(
                "A child is on a ledge, stairs, countertop, window, or any elevated surface where a fall could happen."
            ),
            fallback_alert_message="Move away from the edge and come down carefully.",
        ),
        MonitoringTopic(
            id="hazardous_object",
            label="hazardous object",
            description=(
                "A child is near sharp objects, cleaning chemicals, cords, glass, or another dangerous household item."
            ),
            fallback_alert_message="Step away from the dangerous object immediately.",
        ),
    )


def _load_monitoring_settings() -> MonitoringSettings:
    config_path = Path(os.getenv("MONITORING_CONFIG", "config/monitoring.yaml"))
    raw_config: dict[str, object] = {}

    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as file:
            loaded = yaml.safe_load(file) or {}
            if isinstance(loaded, dict):
                raw_config = loaded

    raw_monitoring = raw_config.get("monitoring", {})
    if not isinstance(raw_monitoring, dict):
        raw_monitoring = {}

    raw_topics = raw_monitoring.get("topics", [])
    topics: tuple[MonitoringTopic, ...]

    if raw_topics:
        topics = tuple(
            MonitoringTopic(
                id=str(item.get("id", item.get("label", "topic"))),
                label=str(item.get("label", item.get("id", "topic"))),
                description=str(item.get("description", "")),
                fallback_alert_message=str(
                    item.get(
                        "fallback_alert_message",
                        item.get("alert_message", "Please stop immediately."),
                    )
                ),
            )
            for item in raw_topics
            if isinstance(item, dict)
        )
    else:
        topics = _default_topics()

    return MonitoringSettings(
        analysis_interval_seconds=float(
            raw_monitoring.get(
                "analysis_interval_seconds",
                os.getenv("MONITOR_ANALYSIS_INTERVAL_SECONDS", "2.0"),
            )
        ),
        alert_cooldown_seconds=int(
            raw_monitoring.get(
                "alert_cooldown_seconds",
                os.getenv("ALERT_COOLDOWN_SECONDS", "90"),
            )
        ),
        alert_confirmation_frames=int(
            raw_monitoring.get(
                "alert_confirmation_frames",
                os.getenv("ALERT_CONFIRMATION_FRAMES", "2"),
            )
        ),
        snapshot_directory=str(
            raw_monitoring.get(
                "snapshot_directory",
                os.getenv("SNAPSHOT_DIRECTORY", "artifacts/alerts"),
            )
        ),
        event_log_directory=str(
            raw_monitoring.get(
                "event_log_directory",
                os.getenv("EVENT_DIRECTORY", "artifacts/events"),
            )
        ),
        alert_webhook_url=str(
            raw_monitoring.get(
                "alert_webhook_url",
                os.getenv("ALERT_WEBHOOK_URL", ""),
            )
        )
        or None,
        topics=topics,
        event_retention_days=int(
            raw_monitoring.get(
                "event_retention_days",
                os.getenv("EVENT_RETENTION_DAYS", "30"),
            )
        ),
        alert_retention_days=int(
            raw_monitoring.get(
                "alert_retention_days",
                os.getenv("ALERT_RETENTION_DAYS", "14"),
            )
        ),
    )
