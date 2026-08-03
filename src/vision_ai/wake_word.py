"""Local (offline) wake-word detection using openWakeWord.

Why openWakeWord (and not Picovoice Porcupine):
  - Fully open-source (Apache-2.0) and requires no account, API key, or
    company/business information to use — just `pip install openwakeword`.
    Porcupine requires signing up for a Picovoice AccessKey, and its console
    sign-up flow asks for company details that aren't available for a
    personal project.
  - Runs entirely on-device with no per-request network calls, same as
    Porcupine would have.
  - Ships pretrained keywords (e.g. "hey_jarvis", "alexa", "hey_mycroft")
    that work out of the box. A fully custom word can still be trained for
    free via a Google Colab notebook (needs only a Google account) if the
    bundled keywords aren't a good fit.

When unavailable (package not installed, or model loading fails), callers
should fall back to the cloud-STT-based fuzzy wake-word matching that this
project used previously.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

try:
    import openwakeword
    from openwakeword.model import Model as _OpenWakeWordModel
    OPENWAKEWORD_AVAILABLE = True
except ImportError:
    openwakeword = None
    _OpenWakeWordModel = None
    OPENWAKEWORD_AVAILABLE = False

if TYPE_CHECKING:
    from .config import Settings

LOGGER = logging.getLogger(__name__)

# openWakeWord's native streaming frame size: 80 ms of mono 16-bit PCM at
# 16 kHz. Feeding multiples of this size is most efficient; other sizes are
# supported but add up to one extra frame of detection latency.
_SAMPLE_RATE = 16000
_FRAME_LENGTH = 1280


class OpenWakeWordEngine:
    """Thin wrapper around an ``openwakeword.model.Model`` instance.

    Feed it consecutive frames of int16 mono PCM, each ``frame_length``
    samples long, captured at ``sample_rate`` Hz.
    """

    def __init__(self, model: "_OpenWakeWordModel", threshold: float) -> None:
        self._model = model
        self._threshold = threshold
        self._closed = False

    @property
    def sample_rate(self) -> int:
        return _SAMPLE_RATE

    @property
    def frame_length(self) -> int:
        return _FRAME_LENGTH

    def process(self, pcm: np.ndarray) -> int:
        """Feed one frame of int16 PCM.

        Returns ``0`` if the wake word was detected in this frame (only a
        single wake-word model is supported), otherwise ``-1``.
        """
        predictions = self._model.predict(pcm)
        if any(score >= self._threshold for score in predictions.values()):
            return 0
        return -1

    def scores(self, pcm: np.ndarray) -> dict[str, float]:
        """Feed one frame of int16 PCM and return the raw per-model scores.

        Unlike :meth:`process`, this doesn't apply ``threshold`` — useful for
        diagnostics/tuning (e.g. ``wake-word-test``) where seeing the live
        score is more informative than a bare detected/not-detected signal.
        """
        return dict(self._model.predict(pcm))

    @property
    def threshold(self) -> float:
        return self._threshold

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True


def create_wake_word_engine(settings: "Settings") -> OpenWakeWordEngine | None:
    """Build a local openWakeWord wake-word engine from ``settings``.

    Returns ``None`` when ``openwakeword`` isn't installed or the model
    fails to load — callers should fall back to cloud-STT-based fuzzy
    wake-word matching in that case rather than failing outright.
    """
    if not OPENWAKEWORD_AVAILABLE:
        LOGGER.info(
            "openwakeword not installed — falling back to cloud STT-based "
            "wake-word detection. Install it (see pyproject.toml) for free, "
            "fully-offline wake-word spotting with no account required."
        )
        return None

    try:
        keyword = settings.wake_word_model
        is_custom_path = keyword.endswith((".onnx", ".tflite"))

        if not is_custom_path:
            # Bundled pretrained keyword — download it (and the shared
            # feature-extraction models) once, cached on disk afterwards.
            openwakeword.utils.download_models(model_names=[keyword])

        # openWakeWord requires the inference framework to match the model
        # file format — a hardcoded "onnx" raises "The onnx inference
        # framework is selected, but tflite models were provided!" whenever
        # a custom .tflite model is configured. Bundled pretrained keywords
        # (no file extension) ship as onnx.
        inference_framework = "tflite" if keyword.endswith(".tflite") else "onnx"

        model = _OpenWakeWordModel(
            wakeword_models=[keyword],
            inference_framework=inference_framework,
        )
        LOGGER.info(
            "Local openWakeWord engine ready (keyword=%s, framework=%s, "
            "threshold=%.2f, sample_rate=%d Hz, frame_length=%d).",
            keyword,
            inference_framework,
            settings.wake_word_threshold,
            _SAMPLE_RATE,
            _FRAME_LENGTH,
        )
        return OpenWakeWordEngine(model, settings.wake_word_threshold)
    except Exception as exc:
        LOGGER.warning(
            "Failed to initialize openWakeWord engine (%s); falling back to "
            "cloud STT-based wake-word detection.",
            exc,
        )
        return None
