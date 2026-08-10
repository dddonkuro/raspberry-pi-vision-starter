from __future__ import annotations

import argparse
import asyncio
import logging
import threading
import time
from pathlib import Path

import cv2

from .camera import CameraSource
from .config import Settings
from .detector import YoloDetector
from .guardian import ChildSafetyMonitor
from .logging_config import configure_logging
from .multi_camera import CameraWorker

try:
    from .voice import VoiceListener
    VOICE_AVAILABLE = True
except ImportError:
    VOICE_AVAILABLE = False

LOGGER = logging.getLogger(__name__)


def _primary_camera(settings: Settings):
    return settings.cameras[0]


def camera_test(settings: Settings) -> None:
    destination = Path("artifacts/camera-test.jpg")
    destination.parent.mkdir(parents=True, exist_ok=True)

    with CameraSource(_primary_camera(settings)) as camera:
        frame = camera.read()

    if not cv2.imwrite(str(destination), frame):
        raise RuntimeError(f"Could not write {destination}")

    print(f"Camera test passed. Frame shape: {frame.shape}")
    print(f"Saved: {destination.resolve()}")


def run_multi_camera_tracking(settings: Settings) -> None:
    workers = {
        config.id: CameraWorker(config)
        for config in settings.cameras
    }
    processed_counts = {
        config.id: 0
        for config in settings.cameras
    }

    for worker in workers.values():
        worker.start()

    # Each detector has independent ByteTrack state.
    detectors: dict[str, YoloDetector] = {}

    LOGGER.info(
        "Started multi-camera tracking for %d cameras",
        len(workers),
    )
    try:
        while True:
            processed_any = False

            for camera_id, worker in workers.items():
                frame = worker.get_latest()

                if frame is None:
                    continue

                processed_any = True

                detector = detectors.get(camera_id)
                if detector is None:
                    detector = YoloDetector(settings)
                    detectors[camera_id] = detector

                _, detections = detector.track(frame.image)

                processed_counts[camera_id] += 1
                count = processed_counts[camera_id]

                if count % 30 == 0:
                    LOGGER.info(
                        "camera=%s zone=%s processed=%d detections=%d",
                        camera_id,
                        frame.zone,
                        count,
                        len(detections),
                    )

                for detection in detections:
                    LOGGER.info(
                        "camera=%s zone=%s frame=%d "
                        "class=%s confidence=%.3f "
                        "track_id=%s box=%s",
                        camera_id,
                        frame.zone,
                        frame.sequence,
                        detection.class_name,
                        detection.confidence,
                        detection.track_id,
                        tuple(round(value, 1) for value in detection.xyxy),
                    )

            if not processed_any:
                time.sleep(0.005)
    except KeyboardInterrupt:
        LOGGER.info("Stopping multi-camera tracking.")
    finally:
        for worker in workers.values():
            worker.stop()


def run_stream(settings: Settings, tracking: bool) -> None:
    detector = YoloDetector(settings)
    mode = "tracking" if tracking else "detection"
    LOGGER.info("Starting %s. Press Ctrl+C to stop.", mode)

    try:
        with CameraSource(_primary_camera(settings)) as camera:
            for frame in camera.frames():
                _, detections = (
                    detector.track(frame.image)
                    if tracking
                    else detector.detect(frame.image)
                )

                for item in detections:
                    track = (
                        f" track_id={item.track_id}"
                        if item.track_id is not None
                        else ""
                    )
                    LOGGER.info(
                        "frame=%d class=%s confidence=%.3f%s box=%s",
                        frame.index,
                        item.class_name,
                        item.confidence,
                        track,
                        tuple(round(value, 1) for value in item.xyxy),
                    )
    except KeyboardInterrupt:
        LOGGER.info("Stopped by user.")


def export_ncnn(settings: Settings) -> None:
    detector = YoloDetector(settings)
    output = detector.export_ncnn()
    print(f"NCNN model exported to: {output}")


def check_audio_devices() -> None:
    """List and diagnose audio devices."""
    if VOICE_AVAILABLE:
        from .voice import list_audio_devices
        list_audio_devices()
    else:
        print("Voice module not available. Install PortAudio first:")
        print("  sudo apt install portaudio19-dev")
        print("  uv sync")


def test_wake_word(settings: Settings) -> None:
    """Live-test the configured openWakeWord model against the microphone."""
    if not VOICE_AVAILABLE:
        raise RuntimeError(
            "Voice features require PortAudio. Install it with: sudo apt install portaudio19-dev"
        )

    from .voice import run_wake_word_test
    run_wake_word_test(settings)


def _require_google_oauth_config(settings: Settings, command: str) -> None:
    if not (settings.google_client_id and settings.google_client_secret and settings.token_encryption_key):
        raise RuntimeError(
            "GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET, and TOKEN_ENCRYPTION_KEY must all be "
            f"set in .env before running {command}."
        )


async def _run_oauth_device_flow(
    settings: Settings, *, provider_key: str, scope: str, device_code_url: str, token_url: str, label: str
) -> None:
    """Shared device-authorization-grant (RFC 8628) setup flow, used by
    both calendar-auth and email-auth -- they differ only in which
    provider/scope/endpoint they target, not in the flow itself. Device
    flow, not a browser-redirect flow: this runs headless, so the user
    visits a URL on any other device and types in a short code rather than
    the Pi needing to receive a redirect.
    """
    import httpx

    from .integrations.oauth import (
        DeviceFlowDenied,
        DeviceFlowPending,
        TokenStore,
        poll_device_token,
        request_device_code,
    )

    assistant_dir = Path(settings.monitoring.event_log_directory).parent / "assistant"
    token_store = TokenStore(assistant_dir, settings.token_encryption_key.encode("utf-8"))

    async with httpx.AsyncClient() as client:
        auth = await request_device_code(client, device_code_url, settings.google_client_id, scope)
        print(f"1. Go to: {auth.verification_url}")
        print(f"2. Enter this code: {auth.user_code}")
        print("Waiting for you to finish there...")

        deadline = time.monotonic() + auth.expires_in_s
        interval = auth.interval_s
        while time.monotonic() < deadline:
            await asyncio.sleep(interval)
            try:
                body = await poll_device_token(
                    client, token_url, settings.google_client_id,
                    settings.google_client_secret, auth.device_code,
                )
            except DeviceFlowPending as exc:
                if str(exc) == "slow_down":
                    interval += 5
                continue
            except DeviceFlowDenied as exc:
                raise RuntimeError(f"{label} authorization failed: {exc}") from exc

            token_store.save(
                provider=provider_key, account=None, scopes=scope,
                access_token=body["access_token"], refresh_token=body["refresh_token"],
                expires_in_s=float(body.get("expires_in", 3600)),
            )
            print(f"{label} authorized successfully.")
            return

        raise RuntimeError("Device authorization timed out before you completed it. Try again.")


def calendar_auth(settings: Settings) -> None:
    """One-time interactive OAuth device-flow setup for Google Calendar (INT-005)."""
    _require_google_oauth_config(settings, "calendar-auth")
    from .integrations.google_calendar import DEVICE_CODE_URL, PROVIDER_KEY, SCOPE, TOKEN_URL

    asyncio.run(_run_oauth_device_flow(
        settings, provider_key=PROVIDER_KEY, scope=SCOPE,
        device_code_url=DEVICE_CODE_URL, token_url=TOKEN_URL, label="Google Calendar",
    ))


def email_auth(settings: Settings) -> None:
    """One-time interactive OAuth device-flow setup for Gmail (INT-005).
    Uses the same GOOGLE_CLIENT_ID/SECRET as calendar-auth, but is its own
    authorization grant (own scope, own stored token) -- see
    integrations/gmail.py's module docstring for why.
    """
    _require_google_oauth_config(settings, "email-auth")
    from .integrations.gmail import DEVICE_CODE_URL, PROVIDER_KEY, SCOPE, TOKEN_URL

    asyncio.run(_run_oauth_device_flow(
        settings, provider_key=PROVIDER_KEY, scope=SCOPE,
        device_code_url=DEVICE_CODE_URL, token_url=TOKEN_URL, label="Gmail",
    ))


def run_child_monitor(settings: Settings) -> None:
    ChildSafetyMonitor(settings).run()


def run_voice_monitor(settings: Settings) -> None:
    if not VOICE_AVAILABLE:
        raise RuntimeError(
            "Voice features require PortAudio. Install it with: sudo apt install portaudio19-dev"
        )

    monitor = ChildSafetyMonitor(settings)
    # Same RealtimeVoiceAgent instance the alert dispatcher speaks through --
    # it already knows about monitor.workers/activity_logger for tool calls.
    agent = monitor.speaker

    def _on_wake_word() -> None:
        try:
            agent.run_conversation(mic_sample_rate=voice_listener.sample_rate)
        except Exception as exc:
            LOGGER.error("Realtime conversation failed: %s", exc)

    voice_listener = VoiceListener(settings, on_wake_word=_on_wake_word)

    # Let the safety-alert dispatcher pause wake-word detection while it
    # speaks an alert, so the microphone doesn't pick up the alert's own
    # audio as a fake wake word.
    monitor.dispatcher.voice_listener = voice_listener

    # Start camera/vision monitoring immediately and independently of voice
    # control. Voice-listener startup does synchronous mic detection and
    # sample-rate probing (can take a few seconds) and can fail entirely
    # (e.g. no microphone attached) — neither should delay or block the
    # safety-monitoring flow, which is this command's primary purpose.
    monitor_thread = threading.Thread(target=monitor.run, daemon=True)
    monitor_thread.start()

    try:
        voice_listener.start()
        LOGGER.info("Voice monitor started. Listening for wake words...")
    except Exception as exc:
        LOGGER.error(
            "Voice control failed to start (%s). Continuing with camera "
            "monitoring only; wake-word control is unavailable this run.",
            exc,
        )

    try:
        # Not gated on voice_listener.is_running: if voice control failed to
        # start above, this keeps the process (and camera-only monitoring on
        # its daemon thread) alive instead of returning immediately.
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        LOGGER.info("Stopping voice monitor.")
    finally:
        voice_listener.stop()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Raspberry Pi USB/RTSP vision starter"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("camera-test", help="Read and save one camera frame")
    subparsers.add_parser("detect", help="Run YOLO detection")
    subparsers.add_parser("track", help="Run YOLO with ByteTrack")
    subparsers.add_parser("export-ncnn", help="Export YOLO model to NCNN")
    subparsers.add_parser(
        "audio-devices",
        help="List and diagnose available audio input/output devices",
    )
    if VOICE_AVAILABLE:
        subparsers.add_parser(
            "wake-word-test",
            help="Live-test the configured WAKE_WORD_MODEL against the microphone",
        )
    subparsers.add_parser(
        "monitor",
        help="Monitor the home for unsafe child behavior and trigger alerts",
    )
    if VOICE_AVAILABLE:
        subparsers.add_parser(
            "voice-monitor",
            help="Run monitor with voice control for queries and conversations",
        )
    subparsers.add_parser(
    	"multi-track",
    	help="Track objects across multiple cameras",
    )
    subparsers.add_parser(
        "calendar-auth",
        help="One-time Google Calendar authorization (device-code flow)",
    )
    subparsers.add_parser(
        "email-auth",
        help="One-time Gmail authorization (device-code flow)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = Settings.load()
    configure_logging(settings.log_level)

    if args.command == "camera-test":
        camera_test(settings)
    elif args.command == "detect":
        run_stream(settings, tracking=False)
    elif args.command == "track":
        run_stream(settings, tracking=True)
    elif args.command == "multi-track":
        run_multi_camera_tracking(settings)
    elif args.command == "monitor":
        run_child_monitor(settings)
    elif args.command == "voice-monitor":
        run_voice_monitor(settings)
    elif args.command == "audio-devices":
        check_audio_devices()
    elif args.command == "wake-word-test":
        test_wake_word(settings)
    elif args.command == "export-ncnn":
        export_ncnn(settings)
    elif args.command == "calendar-auth":
        calendar_auth(settings)
    elif args.command == "email-auth":
        email_auth(settings)
    else:
        raise RuntimeError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    main()
