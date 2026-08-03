from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from ultralytics import YOLO

from .config import Settings


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]
    track_id: int | None = None


class YoloDetector:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        LOGGER.info("Loading YOLO model: %s", settings.yolo_model)
        try:
            self.model = YOLO(settings.yolo_model)
        except Exception as exc:
            # YOLO26n: same generation as the default (YOLO26s), just the
            # smallest/most-likely-to-load variant if a custom model fails.
            fallback = "yolo26n.pt"
            if settings.yolo_model == fallback:
                raise
            LOGGER.warning(
                "Failed to load YOLO model %s (%s). Falling back to %s.",
                settings.yolo_model,
                exc,
                fallback,
            )
            self.model = YOLO(fallback)
        self.class_ids = self._resolve_class_ids(settings.yolo_classes)
        LOGGER.info(
            "Loaded model=%s requested_classes=%s resolved_ids=%s",
            settings.yolo_model,
            settings.yolo_classes or "ALL",
            self.class_ids or "ALL",
        )

    def _resolve_class_ids(self, requested: tuple[str, ...]) -> list[int] | None:
        if not requested:
            return None

        names: dict[int, str] = self.model.names
        normalized = {name.lower(): class_id for class_id, name in names.items()}
        unknown = [name for name in requested if name.lower() not in normalized]
        if unknown:
            raise ValueError(
                f"Unknown YOLO classes: {unknown}. Available: {sorted(normalized)}"
            )
        return [normalized[name.lower()] for name in requested]

    @staticmethod
    def _parse(result: Any) -> list[Detection]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        class_ids = boxes.cls.int().cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        coordinates = boxes.xyxy.cpu().tolist()
        track_ids = (
            boxes.id.int().cpu().tolist()
            if boxes.id is not None
            else [None] * len(class_ids)
        )

        return [
            Detection(
                class_id=class_id,
                class_name=result.names[class_id],
                confidence=float(confidence),
                xyxy=tuple(float(value) for value in xyxy),
                track_id=track_id,
            )
            for class_id, confidence, xyxy, track_id in zip(
                class_ids,
                confidences,
                coordinates,
                track_ids,
                strict=True,
            )
        ]

    def detect(self, frame: np.ndarray) -> tuple[Any, list[Detection]]:
        result = self.model.predict(
            source=frame,
            imgsz=self.settings.yolo_image_size,
            conf=self.settings.yolo_confidence,
            classes=self.class_ids,
            device="cpu",
            verbose=False,
        )[0]
        return result, self._parse(result)

    def track(self, frame: np.ndarray) -> tuple[Any, list[Detection]]:
        result = self.model.track(
            source=frame,
            imgsz=self.settings.yolo_image_size,
            conf=self.settings.yolo_confidence,
            classes=self.class_ids,
            tracker=self.settings.yolo_tracker,
            persist=True,
            device="cpu",
            verbose=False,
        )[0]
        return result, self._parse(result)

    def export_ncnn(self) -> str:
        exported = self.model.export(
            format="ncnn",
            imgsz=self.settings.yolo_image_size,
            device="cpu",
        )
        return str(exported)
