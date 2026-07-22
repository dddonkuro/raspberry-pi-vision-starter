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


@dataclass(frozen=True)
class Settings:
    cameras: tuple[CameraConfig, ...]

    yolo_model: str
    yolo_image_size: int
    yolo_confidence: float
    yolo_classes: tuple[str, ...]
    yolo_tracker: str
    log_level: str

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
            )
            for item in raw_cameras
            if item.get("enabled", True)
        )

        if not cameras:
            raise ValueError("No enabled cameras were configured.")

        camera_ids = [camera.id for camera in cameras]

        if len(camera_ids) != len(set(camera_ids)):
            raise ValueError("Camera IDs must be unique.")

        class_names = tuple(
            value.strip()
            for value in os.getenv("YOLO_CLASSES", "").split(",")
            if value.strip()
        )

        return cls(
            cameras=cameras,
            yolo_model=os.getenv("YOLO_MODEL", "yolo11n.pt"),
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
        )
