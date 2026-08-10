# Current Architecture (Phase 0 Inventory)

Factual map of the repository as found, produced per SRS §21 / TDD §16 step 1 (CA-001: Inspect First) before any refactoring. This document does not propose changes — see `PROPOSED_ARCHITECTURE.md` for that.

Repo root: `smart-home-child-monitoring-system/`. Single Python package: `src/vision_ai/` (14 modules, ~4,006 lines). No tests exist. No `docs/` directory. Git history is 4 commits; the most recent added `guardian.py`, `realtime_agent.py`, `voice.py`, `wake_word.py`, `audio_providers.py`, `vision_providers.py`, `event_store.py` in one commit.

## 1. Entry point

- Console scripts (`pyproject.toml:36-38`): `vision-ai` and `child-monitor` both map to `vision_ai.cli:main`.
- `main()`: `cli.py:271-299` — `argparse` dispatcher. Loads `Settings.load()`, configures logging, branches on subcommand.
- Subcommands (`cli.py:237-268`): `camera-test`, `detect`, `track`, `export-ncnn`, `audio-devices`, `wake-word-test`, `monitor`, `voice-monitor`, `multi-track`.
- No systemd unit, no Docker/entrypoint script, no process supervision. `scripts/bootstrap.sh` only sets up the `uv` venv. README instructs running `uv run child-monitor voice-monitor` directly in a foreground shell.
- Two production run modes: `run_child_monitor` (`cli.py:179-180`, camera-only) and `run_voice_monitor` (`cli.py:183-234`, camera + wake-word + realtime voice, one process).

## 2. LLM interaction / tool-calling

All via the `openai` SDK (`openai[realtime]>=1.109,<2`). No other LLM SDK present.

- Shared client factory: `get_openai_client()` (`audio_providers.py:37-45`), `lru_cache`'d singleton keyed on `(api_key, base_url)`.
- **Path A — plain chat.completions, no tool-calling**: `OpenAIBehaviorInspector` (`guardian.py:63-269`) calls `chat.completions.create(response_format={"type": "json_object"})` for structured risk assessment. Hand-parsed JSON, no function calling.
- **Path B — OpenAI Realtime API with function/tool calling**: `RealtimeVoiceAgent` (`realtime_agent.py`) — the only real tool-calling implementation today.
  - Tools defined as raw dicts in `_tool_definitions()` (`realtime_agent.py:225-277`): `describe_camera` (conditional on cameras existing), `get_daily_summary`, `web_search`. No class/decorator-based registry; schemas live inline in one method.
  - Dispatch: single if/elif chain in `_execute_tool(name, arguments)` (`realtime_agent.py:348-359`). Exceptions are caught and turned into a user-facing string, not propagated.
  - Tool-call lifecycle driven by hand-rolled event loop over Realtime server-sent events, `_drive_conversation()` (`realtime_agent.py:504-545`).
  - No agent-loop abstraction, no multi-step planning, no retries/validation layer, no shared registry usable outside this class.
  - `SYSTEM_INSTRUCTIONS` (`realtime_agent.py:67-74`) is a hardcoded, single, non-configurable system prompt.

## 3. Web search

Not abstracted — one of three hardcoded Realtime tool functions, `_web_search()` (`realtime_agent.py:334-346`). Delegates to OpenAI's hosted Responses-API `web_search` tool (not a custom implementation). Gated by `settings.enable_web_search` (`config.py:90`, env `ENABLE_WEB_SEARCH`, default true). Only reachable from the voice/Realtime path — no equivalent from the non-voice guardian path or any standalone surface.

## 4. Camera / RTSP / vision pipeline

Two parallel camera-reading implementations, not unified:

- `CameraSource` (`camera.py:20-93`) — synchronous, used only by `camera-test`/`detect`/`track` CLI commands.
- `CameraWorker` (`multi_camera.py:27-217`) — threaded, continuous-capture, latest-frame-wins, used by the production paths (`multi-track`, `monitor`, `voice-monitor`). One `threading.Thread` per camera, `threading.Lock`-guarded latest frame, `get_latest()` (consuming) vs `peek_latest()` (non-consuming, used by voice tool queries).
- Both support `usb` (OpenCV `CAP_V4L2`) and `rtsp` (OpenCV `CAP_FFMPEG`); `CameraWorker` adds periodic RTSP reconnects and per-camera retry/reconnect on exception.

Detection: Ultralytics YOLO (default `yolo26s.pt`, fallback `yolo26n.pt`), `YoloDetector` (`detector.py:25-127`) wraps `.predict()` and `.track()` (ByteTrack, persist=True). Always forced `device="cpu"`.

**Important**: in the production monitor/voice-monitor path (`ChildSafetyMonitor.run`, `guardian.py:470-527`), only `detector.detect()` (no tracking) runs, on the main thread, sequentially across cameras — explicitly because a single shared model instance isn't thread-safe for concurrent calls. Tracking (ByteTrack) is only exercised by the separate `track`/`multi-track` CLI commands, not the monitoring/voice pipeline.

Attribute/behavior extraction is not done by YOLO — all "is this unsafe behavior" judgment is delegated to a vision-provider free-text scene description, fed into `OpenAIBehaviorInspector`. Three interchangeable providers behind `VisionProvider` Protocol (`vision_providers.py`): OpenAI, Moondream, Qwen3-VL, selected via `VISION_PROVIDER` env (default `moondream`). YOLO's person count is used only as a hallucination-veto against the vision-model output.

Zones: `CameraConfig.zone` is a free-text label per camera (defaults to camera id), threaded through frames/logs/prompts. **No geometric/polygon zone concept** — "zone" is a per-camera human label, not an in-frame spatial subdivision.

Threading/async: entirely `threading`-based. `grep -rn "asyncio"` across `src/` returns zero hits.

## 5. Persistence

SQLite (`event_store.py`), stdlib `sqlite3`, single file `artifacts/events/events.db`. One table (`event_store.py:46-61`):

```
events(id PK, timestamp, camera_id, zone, risk_level, matched_topic_id,
       summary, observed_behavior, detections[json])
```

No migrations framework — schema created idempotently via `CREATE TABLE IF NOT EXISTS` on every init, no version column. Per-thread connections via `threading.local()`, WAL mode. Retention pruning every 200 writes (default 30 days). One-time legacy `.jsonl` import on first run with an empty table.

Other persisted state: alert snapshot JPEGs (`artifacts/alerts/`, pruned hourly, default 14-day retention), a single cached mic sample rate file, one-off `camera-test.jpg`.

No relational/document DB beyond SQLite. No vector store / embeddings anywhere. No persisted "memory" concept beyond the flat events log. No reminders/scheduling table (no reminders feature exists at all).

## 6. Configuration

Central `Settings` frozen dataclass (`config.py:71-258`), loaded once via `Settings.load()` from `cli.main()`. No Pydantic — validation is ad hoc.

Layered sources:
1. `.env` via `python-dotenv` — primary mechanism for secrets/tunables. `.env.example` documents all variables; real `.env` is gitignored.
2. YAML: `config/cameras.yaml` (per-camera list) and `config/monitoring.yaml` (analysis interval, alert cooldown, topics).
3. Plain env vars as fallback for monitoring settings not present in YAML.

Secrets: API keys (`OPENAI_API_KEY`, `MOONDREAM_API_KEY`, `QWEN_VL_API_KEY`, `DEEPGRAM_API_KEY`) read from env only, never YAML — correctly separated.

**Flag**: `config/cameras.yaml` is tracked in git (not gitignored, unlike `.env`) and currently contains live RTSP credentials in plaintext (e.g. `admin:123456@<ip>`). This is a pre-existing secret-handling issue, independent of the refactor, and conflicts with SEC-002 (secret isolation) once this becomes the assistant's configuration surface.

## 7. Concurrency model

Purely `threading`-based, one OS process, no multiprocessing, no asyncio anywhere.

- One thread per camera (`CameraWorker`).
- `ChildSafetyMonitor.run()` main loop: on the main thread for `monitor`, spawned as a daemon thread for `voice-monitor` (so the main thread is free for the voice listener).
- Per-cycle LLM inspection: a new short-lived thread pool created and joined every analysis interval (not persistent).
- Alert speech: detached daemon thread per alert.
- `VoiceListener`: background daemon thread for wake-word detection, blocks synchronously once triggered.
- `RealtimeVoiceAgent`: separate mic-capture thread + event-stream-driving thread + audio-playback thread, plus PortAudio's own native callback threads.
- Coordination is ad hoc: a single shared `threading.Lock` serializes spoken audio (alerts vs. conversation); a back-reference lets alert speech pause wake-word listening; `CameraWorker` instances are passed by reference into both the safety monitor and the voice agent so both read from the same live objects, each guarded only by its own internal lock.

**There is no central event bus, queue, or pub/sub mechanism anywhere in the codebase.** Vision and conversation coexist via shared mutable state, not message passing.

## 8. Directory structure

```
smart-home-child-monitoring-system/
├── .env / .env.example
├── config/
│   ├── cameras.yaml          # tracked in git, contains plaintext RTSP creds (flag)
│   ├── cameras.example.yaml
│   └── monitoring.yaml
├── models/                   # wake-word ONNX/TFLite models
├── scripts/
├── src/vision_ai/            # entire application, one flat package
│   ├── audio_providers.py    # STT providers + OpenAI client factory
│   ├── camera.py             # sync single-camera reader (CLI-only)
│   ├── cli.py                # argparse entry point
│   ├── config.py             # Settings dataclass + loader
│   ├── detector.py           # YOLO wrapper
│   ├── event_store.py        # SQLite activity log
│   ├── guardian.py           # ChildSafetyMonitor: main loop, alert dispatch, risk LLM
│   ├── image_utils.py
│   ├── logging_config.py
│   ├── multi_camera.py       # threaded CameraWorker (production path)
│   ├── realtime_agent.py     # OpenAI Realtime voice agent + tool-calling
│   ├── vision_providers.py   # OpenAI/Moondream/Qwen3-VL scene description
│   ├── voice.py              # wake-word detection loop
│   └── wake_word.py          # openWakeWord engine wrapper
├── artifacts/                # runtime output
├── pyproject.toml
└── README.md
```

No `tests/`, no `docs/`, no CI config.

## 9. Dependencies

- LLM: `openai[realtime]>=1.109,<2` only.
- Vision: `ultralytics`, `torch`, `torchvision`, `opencv-python-headless`, `lap` (ByteTrack).
- Audio: `sounddevice`, `openwakeword`, `onnxruntime`, `scipy`.
- Scheduling: **none** (no APScheduler/celery/cron).
- DB: stdlib `sqlite3` only, no ORM/driver.
- Other: `python-dotenv`, `pyyaml`, `requests`, `psutil`.
- `[tool.uv].environments` restricts to `linux + aarch64` — the project is pinned to Raspberry Pi / aarch64 at dependency-resolution level.
- Python `>=3.11,<3.12`.

## 10. Existing reminders/scheduling/voice conversation flow

**Scheduling/reminders: none exist.** No cron-like scheduler, no reminder/calendar concept. The only scheduling-adjacent behavior is the fixed-interval polling loop in `ChildSafetyMonitor.run()` and alert cooldown/confirmation-frame timers — rate-limiting, not user-facing scheduling.

Voice/conversation flow (added in the most recent commit):

- **Wake word**: `VoiceListener` — local offline detection via openWakeWord, with a cloud-STT fuzzy-match fallback when the local engine is unavailable.
- **STT**: pluggable `OpenAISttProvider` / `DeepgramSttProvider`, selected via `STT_PROVIDER`. Per the module's own docstring, this layer is now used **only** for the wake-word cloud-fallback path, not for actual conversation transcription.
- **Conversation**: fully on OpenAI's Realtime API (`RealtimeVoiceAgent`) — one bidirectional audio-streaming session, server-side VAD for turn-taking/barge-in, replacing a prior discrete STT→chat→TTS pipeline.
- "Configurable providers" (per the commit message) = `VISION_PROVIDER` and `STT_PROVIDER` selection, plus Realtime session parameters (`REALTIME_MODEL`, `REALTIME_VOICE`, etc.).
- Conversation memory/context is entirely session-scoped — nothing about a conversation persists once `run_conversation()` returns. The only persistent record of app activity is the unrelated safety-monitoring events table.

## Flags for the record

1. `vision_providers.describe_with_fallback()` is fully implemented but has no call sites — dead code.
2. `config/cameras.yaml` is git-tracked and contains plaintext RTSP credentials — a live secret in version control, independent of this refactor but worth fixing given SEC-002.
3. `models/hey_agoo.onnx`/`.tflite` is a custom wake-word model; whether it's the live-configured wake word depends on the (unread, gitignored) real `.env` value.
4. Stale `__pycache__` bytecode references a `omni_provider.py` module with no corresponding source or git history — harmless, safe to ignore/clean up.
5. No automated tests exist anywhere in the repo — any refactor has no regression safety net from the codebase itself (relevant to TDD §16 step 2, characterisation tests).
6. Web search is reachable only from the voice/Realtime path, not from the guardian/risk-assessment path.
