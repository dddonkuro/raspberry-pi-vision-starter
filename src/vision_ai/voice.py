from __future__ import annotations

import difflib
import logging
import math
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.signal import resample_poly

try:
    import sounddevice as sd
    SOUNDDEVICE_AVAILABLE = True
except (ImportError, OSError):
    sd = None
    SOUNDDEVICE_AVAILABLE = False

from .audio_providers import SttProvider, create_stt_provider
from .config import Settings
from .wake_word import OpenWakeWordEngine, create_wake_word_engine

LOGGER = logging.getLogger(__name__)

# Fallback wake words used only when a spoken phrase can't be inferred from
# WAKE_WORD_MODEL (e.g. a custom .onnx/.tflite path).
DEFAULT_WAKE_WORDS = ["john", "hey john"]


def _default_wake_words(settings: Settings) -> list[str]:
    """Derive the spoken wake-word phrase(s) to fuzzy-match on from
    ``settings.wake_word_model``.

    This keeps the cloud-STT-based fallback wake-word detection in sync with
    whatever keyword the local openWakeWord engine is configured for (e.g.
    "hey_jarvis" -> ["hey jarvis", "jarvis"]), so falling back to STT never
    means listening for the wrong word.
    """
    model = settings.wake_word_model
    if model.endswith((".onnx", ".tflite")):
        # Custom model path — no phrase can be inferred from it.
        return list(DEFAULT_WAKE_WORDS)

    phrase = model.replace("_", " ").replace("-", " ").strip().lower()
    words = {phrase}
    if phrase.startswith("hey "):
        words.add(phrase[len("hey "):])
    else:
        words.add(f"hey {phrase}")
    return sorted(words)


@contextmanager
def _suppress_alsa_warnings():
    """Context manager to suppress ALSA library warnings during audio operations.

    Redirecting stderr is best-effort setup only; the actual ``yield`` lives
    in its own try/finally with no surrounding ``except`` so that exceptions
    raised by the wrapped audio code (e.g. a PortAudio stream error) always
    propagate normally to the caller instead of being swallowed/turned into
    a "generator didn't stop after throw()" RuntimeError.
    """
    if not SOUNDDEVICE_AVAILABLE:
        yield
        return

    old_stderr_fileno = None
    try:
        # Save stderr file descriptor and redirect it to /dev/null
        old_stderr_fileno = os.dup(sys.stderr.fileno())
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull_fd, sys.stderr.fileno())
        os.close(devnull_fd)
    except Exception:
        # If suppression setup fails, proceed without it rather than
        # aborting the audio operation itself.
        old_stderr_fileno = None

    try:
        yield
    finally:
        if old_stderr_fileno is not None:
            try:
                os.dup2(old_stderr_fileno, sys.stderr.fileno())
                os.close(old_stderr_fileno)
            except Exception:
                pass


def _resolve_output_device() -> int | None:
    """Pick the playback device to use for TTS/greeting/alert audio.

    ``sd.default.device[1]`` (PortAudio's overall default output) is often
    the Pi's onboard bcm2835 headphone jack regardless of what's actually
    plugged in, which is silent if nothing is connected to it. If the
    configured *input* device (e.g. a USB headset) also exposes output
    channels, prefer that one instead, since it's almost certainly the
    physical speaker the user is actually listening on.
    """
    if not SOUNDDEVICE_AVAILABLE:
        return None
    try:
        input_index = sd.default.device[0]
        if input_index is not None and input_index >= 0:
            info = sd.query_devices(input_index)
            if info["max_output_channels"] > 0:
                return input_index
    except Exception as exc:
        LOGGER.debug("Could not inspect input device for output channels: %s", exc)
    return sd.default.device[1]


def _resample_pcm16(pcm: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample mono int16 PCM from ``orig_sr`` to ``target_sr``.

    Needed because openWakeWord's model requires 16 kHz audio, but many USB
    microphones refuse to open a capture stream at 16 kHz directly (only
    supporting their native rate, e.g. 48 kHz) — see
    `/memories/repo/voice-debugging.md`. Capturing at the microphone's own
    supported rate and resampling here avoids that "Invalid sample rate" /
    "Illegal combination of I/O devices" failure class entirely.
    """
    if orig_sr == target_sr:
        return pcm
    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    resampled = resample_poly(pcm.astype(np.float32), up, down)
    return np.clip(np.round(resampled), -32768, 32767).astype(np.int16)


def _levenshtein_distance(s1: str, s2: str) -> int:
    """Calculate edit distance between two strings (Levenshtein distance)."""
    if len(s1) < len(s2):
        return _levenshtein_distance(s2, s1)
    
    if len(s2) == 0:
        return len(s1)
    
    prev_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        curr_row = [i + 1] + [0] * len(s2)
        for j, c2 in enumerate(s2):
            insert_cost = prev_row[j + 1] + 1
            delete_cost = curr_row[j] + 1
            replace_cost = prev_row[j] + (c1 != c2)
            curr_row[j + 1] = min(insert_cost, delete_cost, replace_cost)
        prev_row = curr_row
    
    return prev_row[-1]


class VoiceListener:
    """Captures microphone audio and detects wake words.

    Once a wake word is detected, ``on_wake_word`` is called synchronously
    (blocking this listener's background thread) — in practice this is
    ``RealtimeVoiceAgent.run_conversation``, which owns the entire
    conversation (speech in, speech out, tool calls) via the OpenAI
    Realtime API until the user stops talking or says goodbye. Once that
    call returns, this listener resumes waiting for the next wake word.
    """

    def __init__(
        self,
        settings: Settings,
        sample_rate: int = 16000,
        chunk_duration: float = 2.0,
        wake_words: list[str] | None = None,
        on_wake_word: Callable[[], None] | None = None,
        stt_provider: SttProvider | None = None,
        wake_word_engine: OpenWakeWordEngine | None = None,
    ) -> None:
        if not SOUNDDEVICE_AVAILABLE:
            raise RuntimeError(
                "Voice control requires PortAudio. Install with: sudo apt install portaudio19-dev"
            )

        self.settings = settings
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.wake_words = [w.lower() for w in (wake_words or _default_wake_words(settings))]
        self.on_wake_word = on_wake_word
        self._stt: SttProvider = stt_provider or create_stt_provider(settings)
        # Local, offline wake-word engine (openWakeWord). None means "not
        # configured/available" — wake-word detection falls back to the
        # cloud-STT-based fuzzy matching below.
        self._wake_engine: OpenWakeWordEngine | None = (
            wake_word_engine
            if wake_word_engine is not None
            else create_wake_word_engine(settings)
        )

        self.is_running = False
        self._thread: threading.Thread | None = None
        # Set while something else (e.g. a safety alert) is being spoken
        # through the same speaker, so the mic doesn't pick up that audio
        # and misfire wake-word detection.
        self._paused = threading.Event()

    def set_paused(self, paused: bool) -> None:
        """Mute wake-word detection without stopping the listener thread."""
        if paused:
            self._paused.set()
        else:
            self._paused.clear()

    def start(self) -> None:
        """Start the voice listener in a background thread."""
        if self.is_running:
            return

        if not self._has_input_device():
            raise RuntimeError(
                "No audio input device found.\n\n"
                "SOLUTION: Connect a USB microphone to the Raspberry Pi.\n\n"
                "Note: The Bluetooth speaker's built-in microphone is not currently\n"
                "exposed to the system by PipeWire. For now, use a dedicated USB\n"
                "microphone (recommended and usually more reliable).\n\n"
                "To check available devices, run:\n"
                "  uv run child-monitor audio-devices"
            )

        # Detect supported sample rate for the microphone
        supported_sr = self._find_supported_sample_rate()
        if supported_sr is None:
            raise RuntimeError(
                "Microphone detected but could not determine a supported sample rate.\n"
                "The microphone may be incompatible or not properly configured."
            )

        self.sample_rate = supported_sr

        self.is_running = True
        self._thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._thread.start()
        wake_mode = "local openWakeWord engine" if self._wake_engine is not None else "cloud STT fuzzy matching"
        LOGGER.info(
            "Voice listener started at %d Hz (wake-word detection: %s). Say a wake word to begin.",
            self.sample_rate,
            wake_mode,
        )

    def _has_input_device(self) -> bool:
        """Check if any audio input device is available.
        
        Retries a few times to handle devices that may appear after startup.
        """
        if not SOUNDDEVICE_AVAILABLE:
            return False

        max_retries = 3
        for attempt in range(max_retries):
            try:
                devices = sd.query_devices()
                for device in devices:
                    if device["max_input_channels"] > 0:
                        return True
            except Exception:
                pass

            # If no device found yet, wait a moment before retrying
            if attempt < max_retries - 1:
                time.sleep(0.5)

        return False

    def _find_supported_sample_rate(self) -> int | None:
        """Find a sample rate supported by the microphone.

        Probing all candidate rates opens/closes a stream for each one,
        which is slow (noticeable at every startup). The winning rate is
        cached on disk and re-validated with a single probe on subsequent
        runs, only falling back to the full scan if the cached rate no
        longer works (e.g. a different microphone was plugged in).
        """
        if not SOUNDDEVICE_AVAILABLE:
            return None

        cache_path = Path(self.settings.mic_sample_rate_cache_path)
        cached_sr = self._read_cached_sample_rate(cache_path)
        if cached_sr is not None and self._probe_sample_rate(cached_sr):
            LOGGER.info("Using cached microphone sample rate: %d Hz", cached_sr)
            return cached_sr

        # Try common sample rates in order of preference
        sample_rates = [48000, 44100, 32000, 24000, 22050, 16000, 11025, 8000]

        for sr in sample_rates:
            if self._probe_sample_rate(sr):
                LOGGER.info("Microphone supports sample rate: %d Hz", sr)
                self._write_cached_sample_rate(cache_path, sr)
                return sr

        return None

    def _probe_sample_rate(self, sr: int) -> bool:
        """Try opening a stream at *sr* Hz; return True if it succeeds."""
        try:
            # Explicitly specify the default input device to avoid conflicts
            with _suppress_alsa_warnings():
                with sd.InputStream(
                    device=sd.default.device[0],  # Use default input device
                    samplerate=sr,
                    channels=1,
                    blocksize=int(sr * 0.1),
                    dtype=np.float32,
                ):
                    pass
            return True
        except Exception:
            return False

    @staticmethod
    def _read_cached_sample_rate(cache_path: Path) -> int | None:
        try:
            return int(cache_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return None

    @staticmethod
    def _write_cached_sample_rate(cache_path: Path, sample_rate: int) -> None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(str(sample_rate), encoding="utf-8")
        except OSError as exc:
            LOGGER.debug("Could not write mic sample-rate cache: %s", exc)

    def stop(self) -> None:
        """Stop the voice listener."""
        self.is_running = False
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None
        if self._wake_engine is not None:
            self._wake_engine.close()

    def _listen_loop(self) -> None:
        """Background thread loop: wake-word detection, then hand off the
        entire conversation to ``on_wake_word`` (blocking) before resuming.
        """
        try:
            while self.is_running:
                if not self._wait_for_wake_word():
                    # Either stopped, or the local engine failed and we
                    # should retry (possibly now via the STT fallback).
                    continue

                LOGGER.info("Wake word detected. Starting realtime conversation.")
                if self.on_wake_word:
                    try:
                        self.on_wake_word()
                    except Exception as exc:
                        LOGGER.warning("Wake word callback failed: %s", exc)
                LOGGER.info("Conversation ended. Waiting for wake word.")

        except Exception as exc:
            LOGGER.error("Voice listener error: %s", exc)
        finally:
            self.is_running = False

    def _wait_for_wake_word(self) -> bool:
        """Block until a wake word is heard.

        Returns True once detected, or False if the listener was stopped
        (or, for the local engine, if it failed and should be retried).
        """
        if self._wake_engine is not None:
            return self._wait_for_wake_word_local()
        return self._wait_for_wake_word_stt()

    def _wait_for_wake_word_local(self) -> bool:
        """Locally spot the wake word via openWakeWord — no cloud STT calls,
        much lower latency than waiting for a full audio chunk plus a
        network round trip.

        Captures at the microphone's own supported rate (``self.sample_rate``)
        rather than the engine's fixed 16 kHz, since many USB microphones
        refuse to open a stream at 16 kHz directly, and resamples each frame
        before feeding it to the model.
        """
        assert self._wake_engine is not None
        engine_rate = self._wake_engine.sample_rate
        engine_frame_length = self._wake_engine.frame_length
        capture_rate = self.sample_rate
        capture_frame_length = max(
            1, round(engine_frame_length * capture_rate / engine_rate)
        )

        try:
            with _suppress_alsa_warnings():
                with sd.InputStream(
                    device=sd.default.device[0],
                    samplerate=capture_rate,
                    channels=1,
                    blocksize=capture_frame_length,
                    dtype=np.int16,
                ) as stream:
                    LOGGER.debug("Listening for wake word (local openWakeWord engine)...")

                    # Freshly opening a capture stream right after the
                    # previous one closes (e.g. immediately after a
                    # conversation ends) tends to produce a click/pop or
                    # other transient noise in the first few frames on some
                    # audio backends. Feed a handful of warm-up frames to
                    # the model (so its internal rolling buffer has real
                    # context) but ignore their detections, otherwise that
                    # startup transient gets misread as the wake word and
                    # conversation mode re-triggers with nothing said.
                    warmup_frames = 5
                    for _ in range(warmup_frames):
                        frame, _ = stream.read(capture_frame_length)
                        pcm = _resample_pcm16(frame[:, 0], capture_rate, engine_rate)
                        self._wake_engine.process(pcm)

                    while self.is_running:
                        frame, _ = stream.read(capture_frame_length)
                        if self._paused.is_set():
                            continue
                        pcm = _resample_pcm16(frame[:, 0], capture_rate, engine_rate)
                        if self._wake_engine.process(pcm) >= 0:
                            return True
            return False
        except Exception as exc:
            LOGGER.warning(
                "Local wake-word engine failed (%s); falling back to cloud "
                "STT-based wake-word detection for this session.",
                exc,
            )
            self._wake_engine.close()
            self._wake_engine = None
            return False

    def _wait_for_wake_word_stt(self) -> bool:
        """Fallback wake-word detection: capture a short chunk of audio and
        transcribe it via the cloud STT provider, fuzzy-matching the
        configured wake words in the transcript.
        """
        while self.is_running:
            if self._paused.is_set():
                time.sleep(0.1)
                continue

            LOGGER.debug("Listening for wake word...")
            audio = self._capture_audio()

            if audio is None or len(audio) == 0:
                continue

            if not self._has_speech(audio):
                # Skip the (paid, network round-trip) transcription call
                # entirely when the captured clip is just ambient noise.
                continue

            text = self._transcribe(audio)
            if text is None:
                continue

            LOGGER.info("Heard: %s", text)

            if self._contains_wake_word(text):
                return True

        return False

    def _capture_audio(
        self, timeout: float = 3.0, prompt: str | None = None
    ) -> np.ndarray | None:
        """Capture audio from microphone until silence is detected."""
        if prompt:
            LOGGER.info(prompt)

        frames = []
        silence_threshold = 0.02
        silence_duration = 1.0
        frame_size = int(self.sample_rate * 0.1)
        silent_frames = 0
        max_duration = int(timeout * self.sample_rate)

        try:
            # Explicitly use the default input device to avoid device conflicts
            with _suppress_alsa_warnings():
                with sd.InputStream(
                    device=sd.default.device[0],  # Use default input device
                    samplerate=self.sample_rate,
                    channels=1,
                    blocksize=frame_size,
                    dtype=np.float32,
                ) as stream:
                    start_time = time.time()

                    while time.time() - start_time < timeout:
                        frame, _ = stream.read(frame_size)

                        if len(frames) * frame_size > max_duration:
                            break

                        frames.append(frame)

                        rms = np.sqrt(np.mean(frame**2))

                        if rms < silence_threshold:
                            silent_frames += 1
                        else:
                            silent_frames = 0

                        if (
                            len(frames) > 10
                            and silent_frames > int(silence_duration * self.sample_rate / frame_size)
                        ):
                            break

            if not frames:
                return None

            audio = np.concatenate(frames).flatten()
            return audio

        except Exception as exc:
            LOGGER.warning("Audio capture failed: %s", exc)
            return None

    def _transcribe(self, audio: np.ndarray) -> str | None:
        """Transcribe audio using the configured STT provider."""
        return self._stt.transcribe(audio, self.sample_rate)

    @staticmethod
    def _has_speech(audio: np.ndarray, threshold: float = 0.02) -> bool:
        """Cheap local energy check so silent/ambient-noise clips never get
        sent to the (paid, network round-trip) STT API.
        """
        if audio.size == 0:
            return False
        rms = float(np.sqrt(np.mean(np.square(audio))))
        return rms >= threshold

    def _contains_wake_word(self, text: str) -> bool:
        """Check if text contains a wake word using fuzzy matching.
        
        Uses combination of similarity (SequenceMatcher) and edit distance
        (Levenshtein) to handle speech recognition variations robustly.
        """
        lower = text.lower()
        # Remove punctuation from entire text for better matching
        lower_clean = lower.translate(str.maketrans('', '', '.,!?;:"\''))
        
        # Split cleaned text into words for word-level matching
        text_words = lower_clean.split()
        
        for wake_word in self.wake_words:
            # Try exact substring match first (fastest)
            if wake_word in lower_clean:
                return True
            
            # For single-word wake words, check each text word for similarity
            if " " not in wake_word:
                single_word_threshold = 0.70
                for text_word in text_words:
                    similarity = difflib.SequenceMatcher(None, text_word, wake_word).ratio()
                    if similarity >= single_word_threshold:
                        LOGGER.debug("Wake word match: '%s' matched '%s' (similarity: %.2f)", 
                                   text_word, wake_word, similarity)
                        return True
            else:
                # For multi-word wake words, check if phrase words match individually
                wake_words_split = wake_word.split()
                
                # Try to find a window of text words that match the wake phrase
                if len(text_words) >= len(wake_words_split):
                    for i in range(len(text_words) - len(wake_words_split) + 1):
                        text_phrase_words = text_words[i:i+len(wake_words_split)]
                        
                        # Check if all words in the window match their corresponding wake words
                        # Use both similarity and edit distance for robustness
                        all_match = True
                        for text_word, wake_phrase_word in zip(text_phrase_words, wake_words_split):
                            # Check similarity
                            similarity = difflib.SequenceMatcher(None, text_word, wake_phrase_word).ratio()
                            # Check edit distance (normalized by average length)
                            edit_dist = _levenshtein_distance(text_word, wake_phrase_word)
                            avg_len = (len(text_word) + len(wake_phrase_word)) / 2
                            normalized_edit_dist = edit_dist / avg_len if avg_len > 0 else 1.0
                            
                            # Accept if similarity is good OR edit distance is small
                            similarity_match = similarity >= 0.50
                            edit_dist_match = normalized_edit_dist <= 0.70  # Allow up to 70% distance
                            
                            if not (similarity_match or edit_dist_match):
                                all_match = False
                                break
                        
                        if all_match:
                            phrase = " ".join(text_phrase_words)
                            LOGGER.debug("Wake word match: '%s' matched '%s'", phrase, wake_word)
                            return True
        
        return False


def run_wake_word_test(settings: Settings, duration: float | None = None) -> None:
    """Live-test the configured openWakeWord model (``WAKE_WORD_MODEL``)
    against microphone input, independent of the rest of the voice pipeline.

    Prints a live score meter each frame (~80ms) and a clear message
    whenever the score crosses ``WAKE_WORD_THRESHOLD``. Useful for
    verifying a newly trained custom model, or for tuning the threshold,
    before wiring it into ``voice-monitor``.
    """
    if not SOUNDDEVICE_AVAILABLE:
        raise RuntimeError(
            "Voice control requires PortAudio. Install with: sudo apt install portaudio19-dev"
        )

    engine = create_wake_word_engine(settings)
    if engine is None:
        raise RuntimeError(
            "Could not load the local openWakeWord engine for "
            f"WAKE_WORD_MODEL={settings.wake_word_model!r}. Check that "
            "`openwakeword` and `onnxruntime` are installed (see "
            "pyproject.toml) and, for a custom model, that the path exists "
            "and points to a valid .onnx/.tflite file. See logs above for "
            "the underlying error."
        )

    listener = VoiceListener(settings, wake_word_engine=engine)
    if not listener._has_input_device():
        raise RuntimeError(
            "No audio input device found. Connect a USB microphone and "
            "check `uv run child-monitor audio-devices`."
        )
    supported_sr = listener._find_supported_sample_rate()
    if supported_sr is None:
        raise RuntimeError(
            "Microphone detected but could not determine a supported sample rate."
        )
    listener.sample_rate = supported_sr

    engine_rate = engine.sample_rate
    engine_frame_length = engine.frame_length
    capture_rate = listener.sample_rate
    capture_frame_length = max(
        1, round(engine_frame_length * capture_rate / engine_rate)
    )

    print(
        f"Testing WAKE_WORD_MODEL={settings.wake_word_model!r} "
        f"(threshold={engine.threshold:.2f}) at {capture_rate} Hz mic input.\n"
        "Say the wake word... Press Ctrl+C to stop.\n"
    )

    start = time.monotonic()
    detections = 0
    try:
        with _suppress_alsa_warnings():
            with sd.InputStream(
                device=sd.default.device[0],
                samplerate=capture_rate,
                channels=1,
                blocksize=capture_frame_length,
                dtype=np.int16,
            ) as stream:
                while duration is None or (time.monotonic() - start) < duration:
                    frame, _ = stream.read(capture_frame_length)
                    pcm = _resample_pcm16(frame[:, 0], capture_rate, engine_rate)
                    scores = engine.scores(pcm)
                    label, score = max(scores.items(), key=lambda kv: kv[1])
                    bar = "#" * min(40, int(score * 40))
                    print(f"\r{label:<20} {score:5.2f} |{bar:<40}|", end="", flush=True)
                    if score >= engine.threshold:
                        detections += 1
                        print(
                            f"\n>>> WAKE WORD DETECTED (label={label}, score={score:.2f}) <<<"
                        )
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()
        print(f"\nStopped. Total detections: {detections}")


def list_audio_devices() -> None:
    """Print available audio input and output devices."""
    if not SOUNDDEVICE_AVAILABLE:
        print("PortAudio not available. Install with: sudo apt install portaudio19-dev")
        return

    try:
        devices = sd.query_devices()
        print("\n=== Audio Devices ===\n")
        print("INPUT DEVICES (for microphone):")
        has_input = False
        for i, device in enumerate(devices):
            if device["max_input_channels"] > 0:
                print(f"  {i}: {device['name']} ({device['max_input_channels']} channels)")
                has_input = True

        if not has_input:
            print("  (No input devices found!)\n")
            print("  SOLUTION: Connect a USB microphone to the Raspberry Pi.")
            print("  \n  Note: The Bluetooth speaker's built-in microphone is not")
            print("  automatically exposed to the system. To use it, install and")
            print("  configure bluealsa (if available on your platform), or use a")
            print("  dedicated USB microphone (recommended).\n")
        else:
            print()

        print("OUTPUT DEVICES (for speakers):")
        for i, device in enumerate(devices):
            if device["max_output_channels"] > 0:
                print(f"  {i}: {device['name']} ({device['max_output_channels']} channels)")

        print(f"\nDefault input device: {sd.default.device[0]}")
        print(f"Default output device: {sd.default.device[1]}\n")

    except Exception as exc:
        print(f"Failed to query audio devices: {exc}")

