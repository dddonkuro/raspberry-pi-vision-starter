"""Audio provider abstractions for speech-to-text.

Text-to-speech and speech synthesis now live entirely in
``realtime_agent.py`` (OpenAI Realtime API, native speech-in/speech-out).
The STT providers here are kept only for the local wake-word engine's
cloud-STT fallback (fuzzy wake-word matching when ``openwakeword`` isn't
available) -- see ``voice.py``'s ``_wait_for_wake_word_stt``.

Adding a new STT provider:
  1. Implement ``SttProvider`` (duck-typing — no base class required).
  2. Handle the new provider name in ``create_stt_provider``.
  3. Set ``STT_PROVIDER=<name>`` in your .env.
"""
from __future__ import annotations

import functools
import logging
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from .config import Settings

LOGGER = logging.getLogger(__name__)


@functools.lru_cache(maxsize=None)
def _cached_openai_client(api_key: str | None, base_url: str | None):
    from openai import OpenAI

    return OpenAI(api_key=api_key, base_url=base_url or None)


def get_openai_client(settings: "Settings"):
    """Return a shared ``OpenAI`` client for these credentials.

    Every OpenAI-backed provider (vision inspection, TTS, STT, voice-query
    chat) previously constructed its own ``OpenAI()`` client, each opening
    its own HTTP connection pool. Sharing one client per (api_key, base_url)
    pair avoids that redundant setup.
    """
    return _cached_openai_client(settings.openai_api_key, settings.openai_base_url)


# Reasoning-model families that only support the default temperature (1) and
# reject any other value with a 400 error on chat.completions.create.
_FIXED_TEMPERATURE_MODEL_PREFIXES = ("gpt-5", "o1", "o3", "o4")


def chat_temperature_kwargs(model: str, temperature: float) -> dict[str, float]:
    """Return ``{"temperature": temperature}`` unless *model* is a reasoning
    model (gpt-5/o1/o3/o4 families) that only supports the default value,
    in which case an empty dict is returned so the API call omits the
    parameter entirely instead of raising a 400.
    """
    lower = model.lower()
    if any(lower.startswith(prefix) for prefix in _FIXED_TEMPERATURE_MODEL_PREFIXES):
        return {}
    return {"temperature": temperature}


# ---------------------------------------------------------------------------
# Protocols (structural typing — any class with the right methods qualifies)
# ---------------------------------------------------------------------------

@runtime_checkable
class SttProvider(Protocol):
    """Speech-to-text provider."""

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str | None:
        """Transcribe *audio* (float32, mono) recorded at *sample_rate* Hz."""
        ...


# ---------------------------------------------------------------------------
# Shared audio utilities
# ---------------------------------------------------------------------------

def save_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Save a float32 mono numpy array as a 16-bit PCM WAV file."""
    import wave

    peak = np.max(np.abs(audio))
    if peak == 0:
        audio_int16 = np.zeros_like(audio, dtype=np.int16)
    else:
        audio_int16 = np.int16(audio / peak * 32767)

    with wave.open(str(path), "w") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio_int16.tobytes())


# ---------------------------------------------------------------------------
# OpenAI providers
# ---------------------------------------------------------------------------

class OpenAISttProvider:
    """STT via OpenAI Whisper API."""

    def __init__(self, settings: Settings) -> None:
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAI STT.")

        self._client = get_openai_client(settings)

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str | None:
        try:
            wav_path = Path(tempfile.mktemp(suffix=".wav", prefix="vision-ai-stt-"))
            save_wav(wav_path, audio, sample_rate)
            with open(wav_path, "rb") as f:
                result = self._client.audio.transcriptions.create(
                    model="whisper-1",
                    file=f,
                    language="en",
                )
            wav_path.unlink(missing_ok=True)
            text = result.text.strip()
            return text if text else None
        except Exception as exc:
            LOGGER.warning("OpenAI Whisper transcription failed: %s", exc)
            return None


# ---------------------------------------------------------------------------
# Deepgram providers
# ---------------------------------------------------------------------------

class DeepgramSttProvider:
    """STT via Deepgram Nova API.

    Models: nova-2 (default), nova-2-general, nova-2-conversationalai, etc.
    """

    _ENDPOINT = "https://api.deepgram.com/v1/listen"

    def __init__(self, settings: Settings) -> None:
        import requests as _requests

        if not settings.deepgram_api_key:
            raise RuntimeError("DEEPGRAM_API_KEY is required for Deepgram STT.")

        self._api_key = settings.deepgram_api_key
        self._model = settings.deepgram_stt_model
        self._requests = _requests

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str | None:
        try:
            return self._transcribe_or_raise(audio, sample_rate)
        except Exception as exc:
            LOGGER.warning("Deepgram STT transcription failed: %s", exc)
            return None

    def _transcribe_or_raise(self, audio: np.ndarray, sample_rate: int) -> str | None:
        """Like ``transcribe()``, but propagates failures instead of
        swallowing them. Used by ``SttProviderWithFallback`` to detect when
        to fall back to another provider instead of just logging and
        giving up. Still returns ``None`` (not an error) for legitimately
        empty transcripts, e.g. silence.
        """
        wav_path = Path(tempfile.mktemp(suffix=".wav", prefix="vision-ai-stt-"))
        save_wav(wav_path, audio, sample_rate)
        audio_bytes = wav_path.read_bytes()
        wav_path.unlink(missing_ok=True)

        response = self._requests.post(
            self._ENDPOINT,
            params={
                "model": self._model,
                "language": "en",
                "smart_format": "true",
            },
            headers={
                "Authorization": f"Token {self._api_key}",
                "Content-Type": "audio/wav",
            },
            data=audio_bytes,
            # Kept short (rather than a more generous 30s) so a slow or
            # unreachable Deepgram endpoint fails over to the fallback
            # provider quickly instead of stalling the whole reply.
            timeout=10,
        )
        response.raise_for_status()

        data = response.json()
        transcript = (
            data
            .get("results", {})
            .get("channels", [{}])[0]
            .get("alternatives", [{}])[0]
            .get("transcript", "")
            .strip()
        )
        return transcript if transcript else None


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------

_STT_REGISTRY: dict[str, type] = {
    "openai": OpenAISttProvider,
    "deepgram": DeepgramSttProvider,
}


class SttProviderWithFallback:
    """Wraps a primary STT provider with an OpenAI fallback used whenever
    the primary raises (observed in practice: Deepgram connection timeouts
    from this network) -- otherwise a transient outage silently drops that
    turn's transcription instead of degrading gracefully.
    """

    def __init__(self, primary_call, fallback: SttProvider) -> None:
        self._primary_call = primary_call
        self._fallback = fallback

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str | None:
        try:
            return self._primary_call(audio, sample_rate)
        except Exception as exc:
            LOGGER.warning(
                "Primary STT provider failed (%s); falling back to OpenAI STT.", exc
            )
            return self._fallback.transcribe(audio, sample_rate)


def create_stt_provider(settings: Settings) -> SttProvider:
    """Return the configured STT provider.

    The provider is selected by ``settings.stt_provider`` (env: ``STT_PROVIDER``).
    Defaults to ``openai``. Third-party providers (currently: Deepgram) are
    automatically wrapped with an OpenAI fallback when ``OPENAI_API_KEY`` is
    set, so a transient third-party outage doesn't silently drop a turn.
    """
    name = settings.stt_provider.lower()
    cls = _STT_REGISTRY.get(name)
    if cls is None:
        available = ", ".join(_STT_REGISTRY)
        raise ValueError(
            f"Unknown STT_PROVIDER '{name}'. Available: {available}"
        )
    LOGGER.debug("Using STT provider: %s", name)
    provider = cls(settings)
    if name == "deepgram" and settings.openai_api_key:
        return SttProviderWithFallback(provider._transcribe_or_raise, OpenAISttProvider(settings))
    return provider
