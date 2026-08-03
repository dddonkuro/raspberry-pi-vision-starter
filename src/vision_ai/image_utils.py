"""Shared image-encoding helpers for sending camera frames to vision APIs."""
from __future__ import annotations

import base64

import cv2
import numpy as np


def encode_image_b64(
    image: np.ndarray,
    *,
    max_dimension: int = 1024,
    quality: int = 85,
) -> str:
    """Downscale (if needed) and JPEG-encode *image* as a base64 string.

    Downscaling before sending to a vision API keeps request payloads and
    latency down without materially hurting the model's ability to judge
    behavior/context; every caller should go through this helper rather
    than encoding at full camera resolution.
    """
    height, width = image.shape[:2]
    scale = min(1.0, max_dimension / max(height, width))
    if scale < 1.0:
        resized = cv2.resize(
            image,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = image

    ok, buffer = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Could not encode frame as JPEG.")

    return base64.b64encode(buffer.tobytes()).decode("ascii")
