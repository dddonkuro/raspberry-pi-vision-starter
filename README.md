# Smart Home Child Monitoring System

This project turns a camera and YOLO starter into a child-safety monitor for a home you control.

It combines three layers:

- Camera capture from USB or RTSP sources.
- YOLO detection for object context.
- An OpenAI-compatible vision model that describes behavior and decides whether an alert is warranted.

When the scene looks unsafe, the monitor can save a snapshot, fire a webhook, and speak a warning through the OpenAI Realtime voice agent.

## What It Does

- Watches one or more enabled cameras.
- Runs object detection on each frame.
- Sends the image and context to a vision model.
- Compares the result against configured unsafe child-safety topics.
- Alerts only when the behavior matches a concern.

The starter topics cover common home hazards such as climbing furniture, entering the kitchen, unsafe heights, and dangerous household objects.

## Requirements

- Python 3.11.
- `uv` for environment management.
- A working camera source, either USB or RTSP.
- An OpenAI API key for monitoring and spoken alerts.

The bootstrap script is tailored for Linux aarch64. On other systems, use the `uv` commands below directly.

## Quick Start

```bash
cp .env.example .env
cp config/cameras.example.yaml config/cameras.yaml
chmod 600 .env
./scripts/bootstrap.sh
```

Then set at least:

```dotenv
OPENAI_API_KEY=sk-...
```

Recommended optional settings:

```dotenv
ALERT_WEBHOOK_URL=https://your-home-automation-endpoint.example/child-alert
REALTIME_MODEL=gpt-realtime
REALTIME_VOICE=marin
```

If you want to use another OpenAI-compatible vision server, set:

```dotenv
OPENAI_BASE_URL=https://your-compatible-server.example/v1
```

## Run Modes

Run the main safety monitor:

```bash
uv run child-monitor monitor
```

Run with voice control (wake-word listening and voice queries):

```bash
uv run child-monitor voice-monitor
```

Other useful CLI commands:

```bash
uv run child-monitor camera-test
uv run child-monitor detect
uv run child-monitor track
uv run child-monitor multi-track
uv run child-monitor export-ncnn
```

## Voice Control Features

The `voice-monitor` mode adds three capabilities:

### 1. Wake-Word Detection

The system listens continuously for a configured wake word (`WAKE_WORD_MODEL`,
default `hey_jarvis` -- spoken as "hey jarvis" or just "jarvis"). When you
say it, wake-word listening pauses and a conversation with the voice agent
begins.

By default this is done by periodically recording a short audio chunk and
sending it to the cloud STT provider for fuzzy text matching. For lower
latency, lower cost, and fully-offline detection, configure the local
**openWakeWord** engine instead (see below) — it spots the wake word
on-device, frame by frame, with no network round trip.

### 2. Camera Queries

Ask questions about what's happening in the cameras:
- "How many people are sitting on the couch?"
- "What's in the living room?"
- "Is anyone in the kitchen?"
- "Show me the warehouse zone"

The system inspects the requested camera/zone and responds with a spoken answer.

### 3. Voice Chat

Ask general questions and have a conversation:
- "Tell me about the house"
- "Is everyone safe?"
- "What's the status of all cameras?"

The system uses the latest camera observations as context for its responses.

### Local Wake-Word Detection (openWakeWord)

The project uses [openWakeWord](https://github.com/dscripka/openWakeWord) for
local wake-word spotting rather than
[Picovoice Porcupine](https://picovoice.ai/platform/porcupine/): openWakeWord
is fully open-source and requires no account, API key, or company/business
information to use, while Porcupine's console sign-up asks for company
details that aren't available for a personal project. openWakeWord ships
pretrained keywords (e.g. `hey_jarvis`, `alexa`, `hey_mycroft`) that work out
of the box, and a fully custom word can still be trained for free via a
Google Colab notebook (just needs a Google account) if none of those fit.

It's enabled automatically — no signup needed:

1. Install the project's dependencies (`openwakeword` + `onnxruntime` are
   already listed in `pyproject.toml`).
2. Set `WAKE_WORD_MODEL` to a bundled keyword name (default: `hey_jarvis`),
   or the path to a custom `.onnx`/`.tflite` model if you've trained one.
3. Optionally tune `WAKE_WORD_THRESHOLD` (default `0.5`) if you see too many
   missed or false activations.

If `openwakeword` isn't installed or the model fails to load, the system
automatically falls back to the cloud-STT-based wake-word detection
described above — no configuration is required to keep working.

#### Testing a Custom-Trained Wake Word

After training a custom keyword (e.g. via the openWakeWord Colab notebook),
verify it works before wiring it into `voice-monitor`:

1. Copy the trained `.onnx` (or `.tflite`) model file into `models/`.
2. Point `WAKE_WORD_MODEL` at it in `.env`, e.g.
   `WAKE_WORD_MODEL=models/my_custom_word.onnx`.
3. Run `uv run child-monitor wake-word-test`. It loads the model, opens the
   microphone, and prints a live score meter for every ~80ms frame — say the
   wake word and watch the score rise; a detection is reported explicitly
   once it crosses `WAKE_WORD_THRESHOLD`.
4. Adjust `WAKE_WORD_THRESHOLD` if activations are missed (lower it) or too
   frequent/false (raise it), then re-run the test.

Once satisfied, run `uv run child-monitor voice-monitor` as usual — it picks
up the same `WAKE_WORD_MODEL`/`WAKE_WORD_THRESHOLD` settings.

### Barge-In (Interrupting the Assistant)

During a voice conversation (`RealtimeVoiceAgent.run_conversation`), OpenAI's
Realtime API uses server-side voice-activity detection to interrupt the
assistant automatically as soon as you start talking — there's no separate
opt-in flag or client-side echo-cancellation logic to configure. Tune
`REALTIME_IDLE_TIMEOUT_SECONDS` (default `20`) to control how long the
conversation waits in silence before ending and returning to wake-word
listening.

### Voice Control Setup

Ensure you have:
- A **USB microphone** (recommended).
- A Bluetooth speaker (for audio output).
- `OPENAI_API_KEY` set (required for the Realtime voice agent).

Speech-to-speech is handled entirely by OpenAI's Realtime API — no separate
Whisper/TTS calls.

**Microphone Setup:**
- The system requires a microphone that appears as an audio input device to the system.
- **Bluetooth Microphones**: If your Bluetooth speaker has a built-in microphone, it may not be automatically exposed as an audio input device by PipeWire (a known limitation on Raspberry Pi). In this case, use a dedicated USB microphone instead.
- The detected working sample rate is cached in `artifacts/.mic_sample_rate`
  (configurable via `MIC_SAMPLE_RATE_CACHE_PATH`) so subsequent startups skip
  re-probing every candidate rate.
- To check available audio devices, run:
  ```bash
  uv run child-monitor audio-devices
  ```
- This will show all available input/output devices and help diagnose audio configuration issues.

**Troubleshooting:**
- If `voice-monitor` fails with "No audio input device found", you need to connect a USB microphone.
- If audio output (TTS) isn't working, check that your Bluetooth speaker is connected and the default output device is set correctly.

## Command Guide

`audio-devices`

- Lists all available audio input and output devices.
- Shows which microphones and speakers are detected by the system.
- Helps diagnose audio configuration issues before running `voice-monitor`.

`wake-word-test`

- Loads the configured `WAKE_WORD_MODEL` and live-tests it against the microphone.
- Prints a live detection score meter and reports each time the wake word is detected.
- Use this to verify a custom-trained model and tune `WAKE_WORD_THRESHOLD` before running `voice-monitor`.

`camera-test`

- Opens the first enabled camera.
- Saves one frame to `artifacts/camera-test.jpg`.
- Useful for checking camera access before enabling the monitor.

`detect`

- Runs YOLO detection on the first enabled camera.
- Prints detections to the terminal.

`track`

- Runs YOLO detection with ByteTrack on the first enabled camera.
- Useful when you want track IDs in the output.

`multi-track`

- Tracks objects across all enabled cameras at once.
- Logs per-camera detections and track IDs.

`monitor`

- Runs the full child-safety pipeline.
- Detects objects, asks the vision model to assess behavior, and triggers alerts when needed.

`export-ncnn`

- Exports the YOLO model to NCNN format.
- Helpful for deployment scenarios that need the converted model.

## Configuration

### Environment Variables

The project loads `.env` automatically.

Important values include:

- `OPENAI_API_KEY`: required for the monitor and TTS.
- `OPENAI_BASE_URL`: optional OpenAI-compatible endpoint.
- `OPENAI_VISION_MODEL`: vision model used for scene assessment.
- `OPENAI_CHAT_MODEL`: general-purpose text model used for open-ended voice
  queries (chat, reasoning, live web search, daily-activity summaries),
  separate from `OPENAI_VISION_MODEL`. Defaults to `gpt-5`.
- `ENABLE_WEB_SEARCH`: when `true` (default), general voice queries can use
  OpenAI's Responses API `web_search` tool to answer questions like "what's
  the weather" or "top news today"; falls back to a plain chat completion if
  the request fails or this is disabled.
- `VISION_PROVIDER`: scene-description backend, `openai`, `moondream`, or
  `qwen3-vl` (default `moondream`). Moondream is a vision-language model
  reached via an OpenAI-compatible API for more detailed/accurate scene
  descriptions; if selected without `MOONDREAM_API_KEY` set, the app
  automatically falls back to the OpenAI vision provider. `qwen3-vl` is a
  free, open-source, self-hosted vision-language model — no per-request API
  cost, recommended once development stabilizes since this app runs
  continuously (see [Qwen3-VL (self-hosted vision provider)](#qwen3-vl-self-hosted-vision-provider)).
- `MOONDREAM_API_KEY`, `MOONDREAM_BASE_URL`, `MOONDREAM_VISION_MODEL`:
  Moondream credentials/endpoint/model, used only when `VISION_PROVIDER=moondream`.
- `QWEN_VL_BASE_URL`, `QWEN_VL_MODEL`, `QWEN_VL_API_KEY`: Qwen3-VL
  endpoint/model/credentials, used only when `VISION_PROVIDER=qwen3-vl`.
- `EVENT_RETENTION_DAYS`, `ALERT_RETENTION_DAYS`: how long activity-log
  entries (SQLite, under `EVENT_DIRECTORY`) and alert snapshot images (under
  `monitoring.snapshot_directory`) are kept before automatic pruning.
  Defaults `30` and `14`; set to `0` to disable pruning.
- `REALTIME_MODEL`: OpenAI Realtime API model used for spoken alerts and
  voice conversations (default `gpt-realtime`).
- `REALTIME_VOICE`: voice used for Realtime API speech (default `marin`).
- `REALTIME_IDLE_TIMEOUT_SECONDS`: how long a voice conversation waits in
  silence before ending and returning to wake-word listening (default `20`).
- `REALTIME_LANGUAGE`: language the Realtime voice agent always replies in
  (default `English`). Without an explicit language pinned, the model has
  no fixed default and can drift to whatever language it hears (background
  noise, another speaker nearby, etc.) and then keep responding in it for
  the rest of the conversation; set this if you want a different fixed
  reply language.
- `YOLO_MODEL`: YOLO weights path, defaulting to `yolo26s.pt` (YOLO26,
  Ultralytics' latest generation -- more accurate than YOLO11 at comparable
  speed; requires `ultralytics>=8.4.0`). Use `yolo26n.pt` for the
  lightest/fastest variant, or `yolo26m.pt`/`yolo26l.pt` for higher accuracy
  if the device has CPU headroom to spare.
- `YOLO_CLASSES`: optional comma-separated class filter.
- `LOG_LEVEL`: logging verbosity.
- `STT_PROVIDER`: `openai` or `deepgram`, used only for the cloud-STT wake-word fallback (see below).
- `WAKE_WORD_MODEL`, `WAKE_WORD_THRESHOLD`: local wake-word detection (see [Local Wake-Word Detection](#local-wake-word-detection-openwakeword)).
- `MIC_SAMPLE_RATE_CACHE_PATH`: where the detected microphone sample rate is cached.

The sample values live in [`.env.example`](.env.example).

### Camera Settings

Camera definitions live in [config/cameras.yaml](config/cameras.yaml), which is usually copied from [config/cameras.example.yaml](config/cameras.example.yaml).

Each camera entry supports:

- `type`: `usb` or `rtsp`.
- `enabled`: whether the camera is active.
- `device`: USB device index.
- `url`: RTSP URL.
- `width`, `height`, and `fps`: USB capture settings.
- `frame_skip`: skip rate for lighter processing.
- `zone`: label used in logs and alerts.
- `rtsp_transport`: RTSP transport protocol (default `tcp`).
- `rtsp_reconnect_seconds`: for `type: rtsp` only — proactively reconnects
  the stream after this many seconds (default `300`) to flush FFmpeg's
  internal demuxer buffering. Without this, RTSP frames (unlike USB) can
  silently drift further and further behind real time the longer the
  connection stays open, making a zone appear "stuck" describing a scene
  that's no longer current. Set to `0` to disable.

### Monitoring Settings

Behavior topics and alert timing live in [config/monitoring.yaml](config/monitoring.yaml).

You can tune:

- `analysis_interval_seconds`: how often each camera is analyzed.
- `alert_cooldown_seconds`: minimum time between alerts for *different* topics on the same camera (set to 0 for testing to allow rapid alerts).
- `snapshot_directory`: where alert images are stored.
- `alert_confirmation_frames`: how many consecutive analysis cycles must agree on the same unsafe topic before an alert actually fires, to filter out one-off misreads (default `2`; set to `1` to fire immediately on first detection).
- `topics`: the unsafe behavior definitions.

**Alert Repetition:** The system speaks continuously as long as the same unsafe behavior persists. For example, if a child is climbing furniture and stays on it, you will hear repeated warnings. The alert clears only when the child returns to safe behavior.

### Qwen3-VL (self-hosted vision provider)

[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) is a free, open-source,
Apache-2.0-licensed vision-language model. Since this monitor runs
continuously (a scene-description call on every analysis cycle, per
camera), using `openai` or `moondream` accumulates ongoing API cost.
`qwen3-vl` avoids that entirely by calling a self-hosted model instead —
useful once development stabilizes, while the paid providers remain
available as drop-in options for higher accuracy.

To use it:

1. Install [Ollama](https://ollama.com/) (or run vLLM/SGLang/LM Studio —
   anything exposing an OpenAI-compatible `/v1/chat/completions` endpoint).
2. Pull and run a Qwen3-VL model, e.g. `ollama run qwen3-vl:8b` (use `:2b`
   or `:4b` on lower-power hardware; the Raspberry Pi itself will likely be
   too slow for real-time inference on anything above `:2b`/`:4b` without a
   GPU — running Ollama on a separate, more capable machine on the local
   network and pointing `QWEN_VL_BASE_URL` at it is recommended).
3. Set `VISION_PROVIDER=qwen3-vl` and, if not using the default local port,
   `QWEN_VL_BASE_URL`/`QWEN_VL_MODEL` in `.env`.

No API key is required for a local Ollama server. If the server is
unreachable or errors, `describe()` calls fail gracefully (logged as a
warning) the same way the other providers do — this never crashes the app,
it just means that cycle's scene description is unavailable.

## Alert Behavior

When the monitor decides a scene is unsafe, it:

1. Logs the assessment.
2. Saves a snapshot under `artifacts/alerts/`.
3. Sends a webhook if `ALERT_WEBHOOK_URL` is configured.
4. Speaks the configured warning through the OpenAI Realtime voice agent.

The spoken alert is generated and played back live over the Realtime API
session (`RealtimeVoiceAgent.speak()`, see [realtime_agent.py](src/vision_ai/realtime_agent.py)) through the local audio output device -- no separate TTS model call or `ffplay` step.

## Output Files

- `artifacts/camera-test.jpg` from `camera-test`.
- `artifacts/alerts/` for monitor snapshots (auto-pruned after `ALERT_RETENTION_DAYS`, default 14).
- `artifacts/events/events.db` — SQLite database of every analysis result (not just alerts), queried by voice queries like "summarize today's activity"; auto-pruned after `EVENT_RETENTION_DAYS`, default 30. Any pre-existing `artifacts/events/*.jsonl` files from before this database existed are imported into it automatically, once, the first time it's created.

These paths are ignored by Git so local runs do not pollute commits.

## Example Workflow

1. Copy `.env.example` to `.env` and set `OPENAI_API_KEY`.
2. Copy `config/cameras.example.yaml` to `config/cameras.yaml` and point it at your cameras.
3. Optionally customize `config/monitoring.yaml` for the unsafe topics you care about.
4. Run `uv run child-monitor camera-test` to verify the camera.
5. Run `uv run child-monitor monitor` for the full monitor loop.

## Troubleshooting

- If the monitor cannot open a camera, verify the device index or RTSP URL in `config/cameras.yaml`.
- If you see OpenCV H.264 decoding errors, the stream is usually unstable or the URL is wrong.
- If alerts work but speech does not, run `uv run child-monitor audio-devices` to confirm an output device is detected and check that it's the one you expect to hear from.
- If the monitor exits immediately, confirm that at least one camera is enabled in `config/cameras.yaml`.
- If the OpenAI request fails, check `OPENAI_API_KEY` and `OPENAI_BASE_URL`.
- If the voice agent replies in the wrong language, set `REALTIME_LANGUAGE` explicitly (see [Environment Variables](#environment-variables)).

## Commit Readiness

The repo already ignores `.env`, generated artifacts, build outputs, and the generated camera config. Before committing, make sure you do not stage any local secrets or runtime outputs.

## Project Layout

```text
.
├── config/
│   ├── cameras.example.yaml
│   ├── cameras.yaml
│   └── monitoring.yaml
├── scripts/
├── src/
│   └── vision_ai/
│       ├── audio_providers.py
│       ├── camera.py
│       ├── cli.py
│       ├── config.py
│       ├── detector.py
│       ├── event_store.py
│       ├── guardian.py
│       ├── image_utils.py
│       ├── logging_config.py
│       ├── multi_camera.py
│       ├── realtime_agent.py
│       ├── vision_providers.py
│       ├── voice.py
│       └── wake_word.py
├── artifacts/
├── .env.example
├── pyproject.toml
└── README.md
```
