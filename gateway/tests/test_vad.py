"""Unit tests for the Silero VAD pre-filter and its timestamp logic."""

from __future__ import annotations

import io
import sys
import wave

import pytest

from app import vad
from app.config import VadSettings

WINDOW = 512
FRAME_MS = 32  # 512 samples at 16 kHz


def speech_probs(*runs: tuple[int, float]) -> list[float]:
    """Build a probability sequence from (frame_count, probability) runs."""

    probabilities: list[float] = []
    for count, probability in runs:
        probabilities.extend([probability] * count)
    return probabilities


# ── request toggle parsing ────────────────────────────────────────────────────


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "on", "yes", "ja", "enabled", True])
def test_parse_toggle_accepts_truthy_values(raw):
    assert vad.parse_toggle(raw, False) is True


@pytest.mark.parametrize("raw", ["0", "false", "FALSE", "off", "no", "nein", "disabled", False])
def test_parse_toggle_accepts_falsy_values(raw):
    assert vad.parse_toggle(raw, True) is False


@pytest.mark.parametrize("raw", ["", None, "vielleicht", "2"])
def test_parse_toggle_falls_back_to_default_for_unknown_values(raw):
    assert vad.parse_toggle(raw, True) is True
    assert vad.parse_toggle(raw, False) is False


# ── configuration view ────────────────────────────────────────────────────────


def test_describe_reports_model_and_thresholds(monkeypatch):
    monkeypatch.setattr(vad, "available", lambda settings: True)
    settings = VadSettings(
        enabled=True,
        threshold=0.6,
        min_speech_ms=300,
        min_silence_ms=150,
        speech_pad_ms=40,
    )

    described = vad.describe(settings)

    assert described == {
        "enabled": True,
        "available": True,
        "model": "silero-vad",
        "threshold": 0.6,
        "min_speech_duration_ms": 300,
        "min_silence_duration_ms": 150,
        "speech_pad_ms": 40,
        "sample_rate": 16000,
    }


def test_available_is_false_for_a_missing_model(tmp_path):
    settings = VadSettings(model_path=str(tmp_path / "missing.onnx"))

    assert vad.available(settings) is False


def test_silero_session_is_created_cpu_only(monkeypatch):
    created: list[dict] = []

    class FakeOptions:
        inter_op_num_threads = 0
        intra_op_num_threads = 0
        log_severity_level = 0

    class FakeInferenceSession:
        def __init__(self, path, **kwargs):
            created.append({"path": path, **kwargs})

    fake_ort = type(
        "FakeOrt",
        (),
        {"SessionOptions": FakeOptions, "InferenceSession": FakeInferenceSession},
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    vad.reset()

    vad._get_session("/models/silero_vad.onnx")

    assert created[0]["providers"] == ["CPUExecutionProvider"]
    assert "cuda" not in str(created[0]["providers"]).lower()
    vad.reset()


# ── speech timestamp extraction ───────────────────────────────────────────────


def test_timestamps_keep_speech_pad_it_and_drop_short_blips():
    # 5 silent frames, 10 speech frames (320 ms), 10 silent frames,
    # a 2-frame blip (64 ms, too short) and trailing silence.
    probs = speech_probs(
        (5, 0.0),
        (10, 0.9),
        (10, 0.0),
        (2, 0.9),
        (33, 0.0),
    )
    total_samples = len(probs) * WINDOW

    speeches = vad.speech_timestamps_from_probs(
        probs,
        threshold=0.5,
        min_speech_ms=250,
        min_silence_ms=100,
        speech_pad_ms=30,
        audio_length_samples=total_samples,
    )

    assert len(speeches) == 1
    pad = int(16000 * 30 / 1000)
    assert speeches[0]["start"] == 5 * WINDOW - pad
    assert speeches[0]["end"] == 15 * WINDOW + pad


def test_timestamps_treat_a_short_dip_as_part_of_the_same_utterance():
    # One speech stretch with a single quiet frame (32 ms < min silence 100 ms).
    probs = speech_probs(
        (4, 0.0),
        (10, 0.9),
        (1, 0.0),
        (10, 0.9),
        (10, 0.0),
    )

    speeches = vad.speech_timestamps_from_probs(
        probs,
        threshold=0.5,
        min_speech_ms=250,
        min_silence_ms=100,
        speech_pad_ms=30,
        audio_length_samples=len(probs) * WINDOW,
    )

    assert len(speeches) == 1
    assert speeches[0]["start"] == 4 * WINDOW - 480
    assert speeches[0]["end"] == 25 * WINDOW + 480


def test_timestamps_separate_two_utterances_with_a_long_pause():
    probs = speech_probs(
        (3, 0.0),
        (10, 0.9),
        (10, 0.0),
        (10, 0.9),
        (6, 0.0),
    )
    total_samples = len(probs) * WINDOW

    speeches = vad.speech_timestamps_from_probs(
        probs,
        threshold=0.5,
        min_speech_ms=250,
        min_silence_ms=100,
        speech_pad_ms=30,
        audio_length_samples=total_samples,
    )

    assert len(speeches) == 2
    assert speeches[0]["start"] == 3 * WINDOW - 480
    assert speeches[0]["end"] == 13 * WINDOW + 480
    assert speeches[1]["start"] == 23 * WINDOW - 480
    assert speeches[1]["end"] == 33 * WINDOW + 480


def test_timestamps_include_trailing_speech_up_to_the_end():
    probs = speech_probs((4, 0.0), (20, 0.9))
    total_samples = len(probs) * WINDOW

    speeches = vad.speech_timestamps_from_probs(
        probs,
        threshold=0.5,
        min_speech_ms=250,
        min_silence_ms=100,
        speech_pad_ms=30,
        audio_length_samples=total_samples,
    )

    assert len(speeches) == 1
    assert speeches[0]["start"] == 4 * WINDOW - 480
    assert speeches[0]["end"] == total_samples


def test_timestamps_are_empty_for_silence_only():
    probs = speech_probs((100, 0.01))

    assert vad.speech_timestamps_from_probs(probs) == []


def test_public_summary_does_not_leak_audio_bytes():
    result = {
        "applied": True,
        "speech_detected": True,
        "reason": "",
        "audio": b"RIFFsecret",
        "original_ms": 1000,
        "speech_ms": 400,
        "removed_ms": 600,
        "segments": 1,
    }

    summary = vad.public_summary(result)

    assert "audio" not in summary
    assert summary["original_ms"] == 1000
    assert summary["speech_ms"] == 400


# ── filter pipeline (needs numpy) ─────────────────────────────────────────────


def test_filter_returns_empty_for_empty_content():
    result = vad.filter_audio_sync(b"", VadSettings())

    assert result["applied"] is False
    assert result["speech_detected"] is False


def test_filter_is_a_noop_when_unavailable(monkeypatch):
    monkeypatch.setattr(vad, "available", lambda settings: False)

    result = vad.filter_audio_sync(b"audio", VadSettings())

    assert result["applied"] is False
    assert "nicht verfügbar" in result["reason"]


def test_encode_wav_concatenates_segments_with_a_short_gap():
    np = pytest.importorskip("numpy")
    audio = np.ones(16000, dtype=np.float32) * 0.5
    speeches = [{"start": 1000, "end": 3000}, {"start": 7000, "end": 9000}]

    wav_bytes, kept_samples, segments = vad._encode_wav(audio, speeches)

    assert segments == 2
    assert kept_samples == 4000
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 16000
        frames = wav.getnframes()
    # 4000 speech samples plus one 100 ms gap (1600 samples).
    assert frames == 4000 + 1600
