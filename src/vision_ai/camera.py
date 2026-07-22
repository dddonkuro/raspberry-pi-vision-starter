from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np

from .config import Settings


@dataclass
class Frame:
    index: int
    image: np.ndarray


class CameraSource:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.capture: cv2.VideoCapture | None = None

    def open(self) -> None:
        if self.settings.camera_type == "usb":
            capture = cv2.VideoCapture(
                self.settings.usb_device,
                cv2.CAP_V4L2,
            )
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.usb_width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.usb_height)
            capture.set(cv2.CAP_PROP_FPS, self.settings.usb_fps)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            # OpenCV's FFmpeg backend reads this variable when opening RTSP.
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                f"rtsp_transport;{self.settings.rtsp_transport}"
            )
            capture = cv2.VideoCapture(
                self.settings.rtsp_url,
                cv2.CAP_FFMPEG,
            )
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not capture.isOpened():
            capture.release()
            raise RuntimeError(
                f"Unable to open {self.settings.camera_type} camera source."
            )

        self.capture = capture

    def read(self) -> np.ndarray:
        if self.capture is None:
            raise RuntimeError("Camera is not open.")

        ok, frame = self.capture.read()
        if not ok or frame is None:
            raise RuntimeError("Camera opened, but a frame could not be read.")
        return frame

    def frames(self) -> Iterator[Frame]:
        index = 0
        while True:
            image = self.read()
            if self.settings.frame_skip and index % (self.settings.frame_skip + 1):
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
