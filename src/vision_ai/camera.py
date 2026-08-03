from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np

from .config import CameraConfig


@dataclass
class Frame:
    index: int
    image: np.ndarray


class CameraSource:
    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self.capture: cv2.VideoCapture | None = None

    def open(self) -> None:
        if self.config.type == "usb":
            capture = cv2.VideoCapture(
                self.config.device,
                cv2.CAP_V4L2,
            )
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
            capture.set(cv2.CAP_PROP_FPS, self.config.fps)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        elif self.config.type == "rtsp":
            if not self.config.url:
                raise ValueError(f"Camera {self.config.id} has no RTSP URL.")

            # OpenCV's FFmpeg backend reads this variable when opening RTSP.
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                f"rtsp_transport;{self.config.rtsp_transport}"
            )
            capture = cv2.VideoCapture(
                self.config.url,
                cv2.CAP_FFMPEG,
            )
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            raise ValueError(f"Unsupported camera type: {self.config.type}")

        if not capture.isOpened():
            capture.release()
            raise RuntimeError(
                f"Unable to open {self.config.type} camera source."
            )

        self.capture = capture

    def read(self) -> np.ndarray:
        if self.capture is None:
            raise RuntimeError("Camera is not open.")

        for _ in range(20):
            ok, frame = self.capture.read()
            if ok and frame is not None:
                return frame

            time.sleep(0.1)

        raise RuntimeError("Camera opened, but a frame could not be read.")

    def frames(self) -> Iterator[Frame]:
        index = 0
        while True:
            image = self.read()
            if self.config.frame_skip and index % (self.config.frame_skip + 1):
                index += 1
                continue
            yield Frame(index=index, image=image)
            index += 1

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def __enter__(self) -> "CameraSource":
        self.open()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
