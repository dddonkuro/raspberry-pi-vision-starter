from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2

from .camera import CameraSource
from .config import Settings
from .detector import YoloDetector
from .logging_config import configure_logging
from .multi_camera import CameraWorker

LOGGER = logging.getLogger(__name__)


def camera_test(settings: Settings) -> None:
    destination = Path("artifacts/camera-test.jpg")
    destination.parent.mkdir(parents=True, exist_ok=True)

    with CameraSource(settings) as camera:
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

    # Each detector has independent ByteTrack state.
    detectors = {
        config.id: YoloDetector(settings)
        for config in settings.cameras
    }

    processed_counts = {
        config.id: 0
        for config in settings.cameras
    }

    for worker in workers.values():
        worker.start()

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

                detector = detectors[camera_id]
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
        with CameraSource(settings) as camera:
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
    	"multi-track",
    	help="Track objects across multiple cameras",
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
    elif args.command == "export-ncnn":
        export_ncnn(settings)
    else:
        raise RuntimeError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    main()
