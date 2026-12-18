"""Silero VAD pre-filter in front of whisper.cpp.

whisper.cpp transcribes whatever it is given, including long pauses, room hum
and background noise. That makes segments slower and can even produce invented
text on silence. Before audio reaches the recogniser this module therefore

1. decodes the upload to 16 kHz mono PCM with ffmpeg,
2. runs the Silero VAD ONNX model (snakers4/silero-vad, ``silero_vad.onnx``)
   over 512-sample windows,
3. keeps only the detected speech stretches, padded by a few milliseconds, and
4. writes them as one 16 kHz WAV for whisper.cpp.

The filter is optional. A request can switch it off with ``vad=0``/``vad=false``
or on with ``vad=1``; without that field the deployment default
``SPEECHINT_VAD_ENABLED`` applies (on by default). If ffmpeg, the ONNX model or
onnxruntime is unavailable, the original audio is passed through unchanged so
recognition never fails because of the VAD.

The model interface is the one published with silero-vad v6:

* input  ``input`` float32 ``[batch, 576]`` – 64 samples of context + 512 new
* input  ``state`` float32 ``[2, batch, 128]``
* input  ``sr``    int64 scalar (16000)
* output ``output`` float32 ``[batch, 1]`` speech probability
* output ``stateN`` float32 ``[2, batch, 128]``
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import logging
import math
import os
import shutil
import subprocess
import threading
import wave
from pathlib import Path
from typing import Any, Optional, Sequence

from .config import VadSettings

log = logging.getLogger("speechint.vad")

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 512
CONTEXT_SAMPLES = 64
STATE_SHAPE = (2, 1, 128)
#: Silero VAD always runs on the CPU in the gateway, even when whisper.cpp
#: is offloaded to a GPU via WHISPER_IMAGE_TAG (main-cuda, server-vulkan, …).
CPU_PROVIDERS = ("CPUExecutionProvider",)
#: Silence inserted between separated speech stretches so words from different
#: parts of the segment do not run together.
SPEECH_GAP_MS = 100

_TRUE_VALUES = {"1", "true", "yes", "on", "ja", "an", "enabled"}
_FALSE_VALUES = {"0", "false", "no", "off", "nein", "aus", "disabled"}

_sessions: dict[str, Any] = {}
_session_lock = threading.Lock()


class VadError(RuntimeError):
    """Raised when audio cannot be decoded or the VAD cannot be evaluated."""


def reset() -> None:
    """Drop cached ONNX sessions (used by tests)."""

    with _session_lock:
        _sessions.clear()


def parse_toggle(raw: Any, default: bool) -> bool:
    """Read a ``vad`` request field; unknown or empty values keep the default."""

    if isinstance(raw, bool):
        return raw
    text = str(raw or "").strip().lower()
    if text in _TRUE_VALUES:
        return True
    if text in _FALSE_VALUES:
        return False
    return default


def _ffmpeg_path(ffmpeg: str) -> Optional[str]:
    if not ffmpeg:
        return None
    candidate = Path(ffmpeg)
    if candidate.is_absolute() or os.sep in ffmpeg or (os.altsep and os.altsep in ffmpeg):
        return str(candidate) if candidate.is_file() else None
    return shutil.which(ffmpeg)


def available(settings: VadSettings) -> bool:
    """Whether the VAD can run in this process (model, ffmpeg and runtime)."""

    if not Path(settings.model_path).is_file():
        return False
    if _ffmpeg_path(settings.ffmpeg) is None:
        return False
    return (
        importlib.util.find_spec("onnxruntime") is not None
        and importlib.util.find_spec("numpy") is not None
    )


def describe(settings: VadSettings) -> dict:
    """Public VAD capabilities for ``GET /v1/config``."""

    return {
        "enabled": settings.enabled,
        "available": available(settings),
        "model": "silero-vad",
        "threshold": settings.threshold,
        "min_speech_duration_ms": settings.min_speech_ms,
        "min_silence_duration_ms": settings.min_silence_ms,
        "speech_pad_ms": settings.speech_pad_ms,
        "sample_rate": settings.sample_rate,
    }


def log_status(settings: VadSettings) -> None:
    """Report the VAD setup once, at gateway startup."""

    is_available = available(settings)
    if settings.enabled and not is_available:
        log.warning(
            "Silero VAD ist aktiviert, aber nicht verfügbar (Modell: %s, ffmpeg: %s) – "
            "Audio wird unverändert an Whisper gegeben.",
            settings.model_path,
            _ffmpeg_path(settings.ffmpeg) or settings.ffmpeg,
        )
    elif settings.enabled:
        log.info(
            "Silero VAD aktiviert (Schwelle %.2f, min. Sprache %d ms, min. Stille %d ms).",
            settings.threshold,
            settings.min_speech_ms,
            settings.min_silence_ms,
        )
    else:
        log.info("Silero VAD deaktiviert (SPEECHINT_VAD_ENABLED=false).")


def public_summary(result: dict) -> dict:
    """Response view of a filter result; never includes the audio bytes."""

    summary: dict[str, Any] = {
        "applied": bool(result.get("applied")),
        "speech_detected": bool(result.get("speech_detected")),
    }
    if result.get("reason"):
        summary["reason"] = str(result["reason"])
    if result.get("applied"):
        summary.update(
            {
                "original_ms": int(result.get("original_ms") or 0),
                "speech_ms": int(result.get("speech_ms") or 0),
                "removed_ms": int(result.get("removed_ms") or 0),
                "segments": int(result.get("segments") or 0),
            }
        )
    return summary


def _get_session(model_path: str) -> Any:
    with _session_lock:
        session = _sessions.get(model_path)
        if session is not None:
            return session

        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        options.log_severity_level = 3
        session = onnxruntime.InferenceSession(
            model_path,
            sess_options=options,
            providers=list(CPU_PROVIDERS),
        )
        _sessions[model_path] = session
        return session


def decode_pcm(content: bytes, ffmpeg: str = "ffmpeg", *, timeout: float = 60.0) -> Any:
    """Decode an arbitrary audio container to 16 kHz mono float32 PCM.

    ffmpeg reads the upload from stdin and writes raw little-endian 16-bit PCM
    to stdout, so no temporary files or shell quoting are involved.
    """

    import numpy as np

    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-i",
        "pipe:0",
        "-vn",
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "pipe:1",
    ]
    try:
        completed = subprocess.run(
            command,
            input=content,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise VadError("ffmpeg nicht gefunden.") from exc
    except subprocess.TimeoutExpired as exc:
        raise VadError("ffmpeg hat nicht rechtzeitig geantwortet.") from exc
    except OSError as exc:
        raise VadError(f"ffmpeg konnte nicht gestartet werden: {exc}") from exc

    if completed.returncode != 0 or not completed.stdout:
        lines = [
            line.strip()
            for line in completed.stderr.decode("utf-8", "replace").splitlines()
            if line.strip()
        ]
        detail = lines[-1] if lines else f"ffmpeg endete mit Status {completed.returncode}."
        raise VadError(detail)

    raw = completed.stdout
    if len(raw) % 2:
        raw = raw[:-1]
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return samples


def speech_probabilities(samples: Any, settings: VadSettings, *, session: Any = None) -> list[float]:
    """Run the Silero ONNX model over the audio and return per-window probabilities."""

    import numpy as np

    if session is None:
        session = _get_session(settings.model_path)

    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    total = int(audio.size)
    if total == 0:
        return []

    window = settings.window_samples
    padded_length = int(math.ceil(total / window)) * window
    if padded_length != total:
        audio = np.concatenate([audio, np.zeros(padded_length - total, dtype=np.float32)])

    state = np.zeros(STATE_SHAPE, dtype=np.float32)
    context = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)
    sample_rate = np.array(settings.sample_rate, dtype=np.int64)

    probabilities: list[float] = []
    for start in range(0, padded_length, window):
        chunk = audio[start : start + window].reshape(1, window)
        model_input = np.concatenate([context, chunk], axis=1)
        outputs = session.run(
            None,
            {"input": model_input, "state": state, "sr": sample_rate},
        )
        probabilities.append(float(np.asarray(outputs[0]).reshape(-1)[0]))
        state = outputs[1]
        context = model_input[:, -CONTEXT_SAMPLES:]

    return probabilities


def speech_timestamps_from_probs(
    speech_probs: Sequence[float],
    *,
    threshold: float = 0.5,
    neg_threshold: Optional[float] = None,
    min_speech_ms: int = 250,
    min_silence_ms: int = 100,
    speech_pad_ms: int = 30,
    audio_length_samples: Optional[int] = None,
    sample_rate: int = SAMPLE_RATE,
    window_samples: int = WINDOW_SAMPLES,
) -> list[dict[str, int]]:
    """Turn Silero speech probabilities into padded speech sample ranges.

    This mirrors ``get_speech_timestamps_from_probs()`` from silero-vad: speech
    starts above ``threshold``, ends once the probability stays below
    ``neg_threshold`` for ``min_silence_ms``, chunks shorter than
    ``min_speech_ms`` are dropped and both sides are padded by ``speech_pad_ms``.
    """

    if audio_length_samples is None:
        audio_length_samples = len(speech_probs) * window_samples
    if neg_threshold is None:
        neg_threshold = max(threshold - 0.15, 0.01)

    min_speech_samples = sample_rate * min_speech_ms / 1000.0
    speech_pad_samples = sample_rate * speech_pad_ms / 1000.0
    min_silence_samples = sample_rate * min_silence_ms / 1000.0

    triggered = False
    speeches: list[dict[str, int]] = []
    current_start = 0
    temp_end = 0

    for index, speech_prob in enumerate(speech_probs):
        cur_sample = window_samples * index

        if speech_prob >= threshold and temp_end:
            temp_end = 0

        if speech_prob >= threshold and not triggered:
            triggered = True
            current_start = cur_sample
            continue

        if speech_prob < neg_threshold and triggered:
            if not temp_end:
                temp_end = cur_sample
            if cur_sample - temp_end < min_silence_samples:
                continue
            end = temp_end
            if end - current_start > min_speech_samples:
                speeches.append({"start": current_start, "end": end})
            triggered = False
            current_start = 0
            temp_end = 0

    if triggered and audio_length_samples - current_start > min_speech_samples:
        speeches.append({"start": current_start, "end": audio_length_samples})

    for index, speech in enumerate(speeches):
        if index == 0:
            speech["start"] = int(max(0, speech["start"] - speech_pad_samples))
        if index != len(speeches) - 1:
            silence_duration = speeches[index + 1]["start"] - speech["end"]
            if silence_duration < 2 * speech_pad_samples:
                speech["end"] += int(silence_duration // 2)
                speeches[index + 1]["start"] = int(
                    max(0, speeches[index + 1]["start"] - silence_duration // 2)
                )
            else:
                speech["end"] = int(
                    min(audio_length_samples, speech["end"] + speech_pad_samples)
                )
                speeches[index + 1]["start"] = int(
                    max(0, speeches[index + 1]["start"] - speech_pad_samples)
                )
        else:
            speech["end"] = int(min(audio_length_samples, speech["end"] + speech_pad_samples))

    return speeches


def _encode_wav(
    audio: Any,
    speeches: Sequence[dict[str, int]],
    *,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[bytes, int, int]:
    """Concatenate the speech ranges, add short pauses and encode a WAV."""

    import numpy as np

    total = int(audio.size)
    gap = np.zeros(int(sample_rate * SPEECH_GAP_MS / 1000), dtype=np.float32)
    pieces: list[Any] = []
    kept_samples = 0
    used_segments = 0

    for speech in speeches:
        start = max(0, int(speech["start"]))
        end = min(total, int(speech["end"]))
        if end <= start:
            continue
        if pieces and gap.size:
            pieces.append(gap)
        pieces.append(audio[start:end])
        kept_samples += end - start
        used_segments += 1

    if not pieces:
        return b"", 0, 0

    joined = np.concatenate(pieces)
    pcm = np.clip(np.round(joined * 32767.0), -32768, 32767).astype("<i2")

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return buffer.getvalue(), kept_samples, used_segments


def _empty_result(reason: str = "") -> dict[str, Any]:
    return {
        "applied": False,
        "speech_detected": False,
        "reason": reason,
        "audio": None,
        "filename": "segment.wav",
        "mime": "audio/wav",
        "original_ms": 0,
        "speech_ms": 0,
        "removed_ms": 0,
        "segments": 0,
    }


def filter_audio_sync(content: bytes, settings: VadSettings) -> dict[str, Any]:
    """Synchronously run the full VAD pipeline; failures fall back to no-op."""

    if not content:
        return _empty_result("Leeres Segment.")

    if not available(settings):
        return _empty_result(
            "Silero VAD ist nicht verfügbar (Modell, ffmpeg oder onnxruntime fehlt)."
        )

    try:
        audio = decode_pcm(content, settings.ffmpeg)
    except VadError as exc:
        log.warning("Audio konnte für Silero VAD nicht dekodiert werden: %s", exc)
        return _empty_result(str(exc))

    total_samples = int(audio.size)
    if total_samples == 0:
        return _empty_result("Audio enthält keine verwertbaren Samples.")

    original_ms = int(round(total_samples * 1000 / settings.sample_rate))
    if total_samples < settings.sample_rate * settings.min_speech_ms / 1000.0:
        # Too short to contain a valid speech chunk; let whisper decide.
        return _empty_result("Segment ist zu kurz für Silero VAD.")

    try:
        probabilities = speech_probabilities(audio, settings)
        speeches = speech_timestamps_from_probs(
            probabilities,
            threshold=settings.threshold,
            neg_threshold=settings.neg_threshold,
            min_speech_ms=settings.min_speech_ms,
            min_silence_ms=settings.min_silence_ms,
            speech_pad_ms=settings.speech_pad_ms,
            audio_length_samples=total_samples,
            sample_rate=settings.sample_rate,
            window_samples=settings.window_samples,
        )
        if not speeches:
            return {
                **_empty_result(),
                "applied": True,
                "speech_detected": False,
                "original_ms": original_ms,
                "removed_ms": original_ms,
            }

        wav_bytes, kept_samples, segments = _encode_wav(
            audio, speeches, sample_rate=settings.sample_rate
        )
    except Exception as exc:  # pragma: no cover - depends on runtime/model
        log.warning("Silero VAD fehlgeschlagen – Audio bleibt unverändert: %s", exc)
        return _empty_result(str(exc))

    if not wav_bytes:
        return _empty_result("Silero VAD lieferte keine Sprachsegmente.")

    speech_ms = int(round(kept_samples * 1000 / settings.sample_rate))
    return {
        **_empty_result(),
        "applied": True,
        "speech_detected": True,
        "audio": wav_bytes,
        "filename": "segment.wav",
        "mime": "audio/wav",
        "original_ms": original_ms,
        "speech_ms": speech_ms,
        "removed_ms": max(0, original_ms - speech_ms),
        "segments": segments,
    }


async def filter_audio(content: bytes, settings: VadSettings) -> dict[str, Any]:
    """Run :func:`filter_audio_sync` without blocking the event loop."""

    return await asyncio.to_thread(filter_audio_sync, content, settings)
