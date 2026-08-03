"""Vision provider abstractions for scene description.

Used by both the child-safety inspector (``guardian.py``) and voice camera
queries (``voice.py``) to turn a raw camera frame into an accurate,
natural-language description of what's happening in the scene. That
description is then handed to a text-only LLM call for judgment/reasoning
(risk assessment, conversational answers), keeping "seeing" and "reasoning"
decoupled so either can be swapped independently.

Adding a new provider:
  1. Implement a class with a ``describe(image, prompt) -> str | None``
     method (duck-typing — no base class required).
  2. Handle the new provider name in ``create_vision_provider``.
  3. Set ``VISION_PROVIDER=<name>`` in your .env.

Built-in providers: "openai" (paid, hosted), "moondream" (paid, hosted,
vision-specialist model), and "qwen3-vl" (free, open-source, self-hosted —
see ``Qwen3VLVisionProvider`` below). Since this app runs continuously,
"qwen3-vl" is worth using once development stabilizes to avoid ongoing
per-request API costs, while "openai"/"moondream" remain available for
higher accuracy or when no local GPU/server is available.
"""
from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

from .image_utils import encode_image_b64

if TYPE_CHECKING:
    from .config import Settings

LOGGER = logging.getLogger(__name__)


@runtime_checkable
class VisionProvider(Protocol):
    """Scene-description vision provider."""

    def describe(self, image: np.ndarray, prompt: str) -> str | None:
        """Return a natural-language description/answer for *image* given
        *prompt*, or None if the call failed.
        """
        ...


def _encode(image: np.ndarray) -> str:
    return encode_image_b64(image, max_dimension=1024, quality=85)


class OpenAIVisionProvider:
    """Scene description via the configured OpenAI vision model."""

    def __init__(self, settings: "Settings") -> None:
        from .audio_providers import get_openai_client

        self._client = get_openai_client(settings)
        self._model = settings.openai_vision_model

    def describe(self, image: np.ndarray, prompt: str) -> str | None:
        try:
            image_b64 = _encode(image)
            response = self._client.chat.completions.create(
                model=self._model,
                temperature=0.3,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                            },
                        ],
                    }
                ],
            )
            return response.choices[0].message.content
        except Exception as exc:
            LOGGER.warning("OpenAI vision description failed: %s", exc)
            return None


@functools.lru_cache(maxsize=None)
def _cached_moondream_client(api_key: str | None, base_url: str):
    from openai import OpenAI

    return OpenAI(api_key=api_key, base_url=base_url)


class MoondreamVisionProvider:
    """Scene description via Moondream's OpenAI-compatible API.

    See https://docs.moondream.ai/openai. Moondream is a small,
    vision-specific model that tends to produce more accurate, detailed
    scene descriptions than general-purpose multimodal models, at lower
    cost/latency — useful specifically for the "what's happening in this
    image" step, while a general text LLM still handles judgment/reasoning.
    """

    def __init__(self, settings: "Settings") -> None:
        if not settings.moondream_api_key:
            raise RuntimeError(
                "MOONDREAM_API_KEY is required for the Moondream vision provider."
            )

        self._client = _cached_moondream_client(
            settings.moondream_api_key, settings.moondream_base_url
        )
        self._model = settings.moondream_vision_model

    def describe(self, image: np.ndarray, prompt: str) -> str | None:
        try:
            image_b64 = _encode(image)
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                            },
                        ],
                    }
                ],
            )
            return response.choices[0].message.content
        except Exception as exc:
            LOGGER.warning("Moondream vision description failed: %s", exc)
            return None


@functools.lru_cache(maxsize=None)
def _cached_qwen_vl_client(api_key: str | None, base_url: str):
    from openai import OpenAI

    # Local OpenAI-compatible servers (Ollama, vLLM, LM Studio, etc.) don't
    # require a real API key, but the OpenAI SDK still requires a non-empty
    # string be passed. Also tolerate a bare host (e.g. Ollama's own client
    # convention of https://ollama.com with no /v1) since the openai SDK
    # needs the /v1 suffix explicitly.
    base_url = base_url.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"
    return OpenAI(api_key=api_key or "not-needed", base_url=base_url)


class Qwen3VLVisionProvider:
    """Scene description via a self-hosted Qwen3-VL model.

    Qwen3-VL (https://github.com/QwenLM/Qwen3-VL) is an open-source
    vision-language model from Alibaba's Qwen team, Apache-2.0 licensed.
    Since this app runs continuously, using a free, locally/self-hosted
    model here avoids paying for a vision API call on every analysis cycle
    once development stabilizes — "openai"/"moondream" remain available
    when higher accuracy or offloading compute elsewhere is preferred.

    Point this at any OpenAI-compatible server serving a Qwen3-VL model,
    e.g. Ollama (``ollama run qwen3-vl:8b``, exposes
    ``http://localhost:11434/v1`` automatically — no API key needed) or a
    vLLM/SGLang OpenAI-compatible server on a separate, more powerful
    machine on the local network. Configure via ``QWEN_VL_BASE_URL``,
    ``QWEN_VL_MODEL``, and optionally ``QWEN_VL_API_KEY``.
    """

    def __init__(self, settings: "Settings") -> None:
        self._client = _cached_qwen_vl_client(
            settings.qwen_vl_api_key, settings.qwen_vl_base_url
        )
        self._model = settings.qwen_vl_model

    def describe(self, image: np.ndarray, prompt: str) -> str | None:
        try:
            image_b64 = _encode(image)
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                            },
                        ],
                    }
                ],
            )
            return response.choices[0].message.content
        except Exception as exc:
            LOGGER.warning(
                "Qwen3-VL vision description failed (is the server at %s "
                "running and serving %s?): %s",
                self._client.base_url,
                self._model,
                exc,
            )
            return None


@functools.lru_cache(maxsize=None)
def _fallback_openai_provider(settings: "Settings") -> "OpenAIVisionProvider":
    return OpenAIVisionProvider(settings)


def describe_with_fallback(
    provider: VisionProvider,
    image: np.ndarray,
    prompt: str,
    settings: "Settings",
) -> str | None:
    """Call ``provider.describe()``, falling back to the OpenAI vision
    provider if it fails (returns ``None``/empty).

    Self-hosted providers (Qwen3-VL/Moondream) can fail for reasons that
    have nothing to do with the camera itself (e.g. the local Ollama server
    isn't running) — without a fallback, callers have no scene description
    at all for that frame, which downstream LLM reasoning steps then tend
    to phrase as "the camera feed isn't available", misleadingly implying a
    hardware/connectivity problem when the camera is actually online. A
    no-op if *provider* already *is* the OpenAI provider.
    """
    description = provider.describe(image, prompt)
    if description:
        return description
    if isinstance(provider, OpenAIVisionProvider):
        return None
    return _fallback_openai_provider(settings).describe(image, prompt)


def create_vision_provider(settings: "Settings") -> VisionProvider:
    """Return the configured scene-description vision provider.

    Selected by ``settings.vision_provider`` (env: ``VISION_PROVIDER``,
    ``openai``, ``moondream``, or ``qwen3-vl``). Falls back to the OpenAI
    provider with a warning if Moondream is selected but
    ``MOONDREAM_API_KEY`` isn't set, so a missing key never prevents the
    app from starting.
    """
    name = settings.vision_provider.lower()

    if name == "moondream":
        if settings.moondream_api_key:
            LOGGER.info(
                "Using Moondream vision provider (model=%s) for scene description.",
                settings.moondream_vision_model,
            )
            return MoondreamVisionProvider(settings)
        LOGGER.warning(
            "VISION_PROVIDER=moondream but MOONDREAM_API_KEY is not set; "
            "falling back to the OpenAI vision provider."
        )
        return OpenAIVisionProvider(settings)

    if name in ("qwen3-vl", "qwen", "qwen3vl"):
        LOGGER.info(
            "Using Qwen3-VL vision provider (model=%s, base_url=%s) for scene "
            "description — self-hosted, no per-request API cost.",
            settings.qwen_vl_model,
            settings.qwen_vl_base_url,
        )
        return Qwen3VLVisionProvider(settings)

    if name != "openai":
        LOGGER.warning("Unknown VISION_PROVIDER '%s'; falling back to 'openai'.", name)

    return OpenAIVisionProvider(settings)
