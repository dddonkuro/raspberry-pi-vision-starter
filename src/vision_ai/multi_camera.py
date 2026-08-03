from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .config import CameraConfig


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CameraFrame:
    camera_id: str
    zone: str
    sequence: int
    captured_at: float
    image: np.ndarray


class CameraWorker:
    """
    Continuously reads one camera.

    Only the latest frame is retained. This avoids a growing queue when
    inference is slower than the camera's incoming frame rate.
    """

    def __init__(self, config: CameraConfig) -> None:
        self.config = config

        self._capture: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        self._latest_frame: CameraFrame | None = None
        self._last_consumed_sequence = -1
        self._sequence = 0

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run,
            name=f"camera-{self.config.id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

        if self._thread is not None:
            self._thread.join(timeout=5)

        self._release()

    def get_latest(self) -> CameraFrame | None:
        with self._lock:
            frame = self._latest_frame

            if frame is None:
                return None

            if frame.sequence == self._last_consumed_sequence:
                return None

            self._last_consumed_sequence = frame.sequence
            return frame

    def peek_latest(self) -> CameraFrame | None:
        """Return the most recent frame without marking it as consumed.

        ``get_latest`` uses a single "consumed" cursor intended for one
        continuous consumer (the monitoring loop). A second on-demand reader
        (e.g. voice queries) calling ``get_latest`` on the same worker would
        almost always get ``None``, since the monitoring loop typically
        consumes each new frame before the on-demand reader asks for one.
        Use ``peek_latest`` for any reader that just needs "whatever is
        currently visible" rather than "a frame I haven't seen yet".
        """
        with self._lock:
            return self._latest_frame

    def _open(self) -> cv2.VideoCapture:
        if self.config.type == "usb":
            capture = cv2.VideoCapture(
                self.config.device,
                cv2.CAP_V4L2,
            )

            capture.set(
                cv2.CAP_PROP_FRAME_WIDTH,
                self.config.width,
            )
            capture.set(
                cv2.CAP_PROP_FRAME_HEIGHT,
                self.config.height,
            )
            capture.set(
                cv2.CAP_PROP_FPS,
                self.config.fps,
            )
        elif self.config.type == "rtsp":
            if not self.config.url:
                raise ValueError(
                    f"Camera {self.config.id} has no RTSP URL."
                )

            # `fflags;nobuffer|flags;low_delay|max_delay;0` tells FFmpeg's
            # demuxer to minimize its own internal buffering — without
            # this, RTSP frames can drift further and further behind real
            # time the longer the connection stays open, since
            # `CAP_PROP_BUFFERSIZE` below isn't reliably honored for
            # network sources the way it is for USB/V4L2 cameras.
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                f"rtsp_transport;{self.config.rtsp_transport}"
                "|fflags;nobuffer|flags;low_delay|max_delay;0"
            )

            capture = cv2.VideoCapture(
                self.config.url,
                cv2.CAP_FFMPEG,
            )
        else:
            raise ValueError(
                f"Unsupported camera type: {self.config.type}"
            )

        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not capture.isOpened():
            capture.release()
            raise RuntimeError(
                f"Could not open camera {self.config.id}"
            )

        return capture

    def _run(self) -> None:
        retry_delay = 2.0
        received_frames = 0
        capture_opened_at = 0.0

        while not self._stop_event.is_set():
            try:
                if self._capture is None:
                    LOGGER.info(
                        "Opening camera=%s zone=%s",
                        self.config.id,
                        self.config.zone,
                    )
                    self._capture = self._open()
                    capture_opened_at = time.monotonic()
                elif (
                    self.config.type == "rtsp"
                    and self.config.rtsp_reconnect_seconds > 0
                    and time.monotonic() - capture_opened_at
                    > self.config.rtsp_reconnect_seconds
                ):
                    # Proactively cycle the connection to flush any FFmpeg
                    # internal buffering that has accumulated (see note in
                    # `_open()`), rather than waiting for a read failure.
                    LOGGER.info(
                        "Reconnecting camera=%s zone=%s (periodic RTSP refresh "
                        "after %ds to avoid frame drift).",
                        self.config.id,
                        self.config.zone,
                        self.config.rtsp_reconnect_seconds,
                    )
                    self._release()
                    continue

                ok, image = self._capture.read()

                if not ok or image is None:
                    raise RuntimeError("Frame read failed")

                received_frames += 1

                skip_interval = self.config.frame_skip + 1
                if received_frames % skip_interval != 0:
                    continue

                frame = CameraFrame(
                    camera_id=self.config.id,
                    zone=self.config.zone,
                    sequence=self._sequence,
                    captured_at=time.time(),
                    image=image,
                )

                self._sequence += 1

                with self._lock:
                    self._latest_frame = frame

            except Exception as exc:
                LOGGER.warning(
                    "Camera %s failed: %s. Reconnecting in %.1fs.",
                    self.config.id,
                    exc,
                    retry_delay,
                )
                self._release()
                self._stop_event.wait(retry_delay)

    def _release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
