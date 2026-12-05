"""DSP helpers and the Windows-only guard. No device is opened."""

import array
import sys

import numpy as np
import pytest

from meeting_copilot import audio as audio_mod
from meeting_copilot.audio import (
    AudioChunk,
    AudioUnsupportedError,
    PcmStream,
    WasapiCapturer,
    downmix_int16,
    pcm16_samples,
    pcm_to_float32_mono,
    resample_linear_int16,
    resample_mono,
    rms_int16,
    samples_to_pcm16,
    to_float32_mono_16k,
)


def test_downmix_averages_channels():
    pcm = samples_to_pcm16(array.array("h", [1000, -1000, 2000, 0]))
    mono = pcm16_samples(downmix_int16(pcm, 2))
    assert list(mono) == [0, 1000]


def test_resample_48k_to_16k_shortens_by_about_three():
    pcm = samples_to_pcm16(array.array("h", [1000] * 480))
    out = pcm16_samples(resample_linear_int16(pcm, 48000, 16000))
    assert abs(len(out) - 160) <= 1
    assert resample_linear_int16(pcm, 16000, 16000) == pcm


def test_rms_silence_and_speech():
    silence = samples_to_pcm16(array.array("h", [0] * 80))
    speech = samples_to_pcm16(array.array("h", [8000] * 80))
    assert rms_int16(silence) == 0
    assert rms_int16(speech) > 250


def test_wasapi_start_is_rejected_off_windows():
    if sys.platform == "win32":
        pytest.skip("WASAPI is available on this host")
    capturer = WasapiCapturer()
    with pytest.raises(AudioUnsupportedError, match="Windows"):
        capturer.start(lambda _chunk: None)


def test_speaker_label_is_only_me_or_them():
    AudioChunk("Me", b"", 16000)
    AudioChunk("Them", b"", 16000, silent=True)
    with pytest.raises(ValueError):
        AudioChunk("Bob", b"", 16000)


def _i16(*values: int) -> bytes:
    return np.array(values, dtype="<i2").tobytes()


def _i32(*values: int) -> bytes:
    return np.array(values, dtype="<i4").tobytes()


def test_int16_and_int32_are_scaled_without_gain_or_clipping():
    half = pcm_to_float32_mono(_i16(16384, -16384))
    assert half.dtype == np.float32
    assert half[0] == np.float32(0.5)
    assert half[1] == np.float32(-0.5)
    full = pcm_to_float32_mono(_i16(32767, -32768))
    assert full[0] == np.float32(32767 / 32768)
    assert full[0] < 1
    assert float(full[1]) == -1.0
    wide = pcm_to_float32_mono(_i32(2**30, -(2**31)), sample_width=4)
    assert wide[0] == np.float32(0.5)
    assert float(wide[1]) == -1.0
    # A leftover byte is ignored rather than shifting the next sample.
    trimmed = pcm_to_float32_mono(_i16(16384) + b"\xff")
    assert len(trimmed) == 1
    assert trimmed[0] == np.float32(0.5)


def test_downmix_averages_in_float_and_does_not_double_or_clip():
    # Identical channels stay at the channel level. Summing without a divide
    # would clip this pair up to full scale.
    stereo = pcm_to_float32_mono(_i16(20000, 20000, 16384, -16384), channels=2)
    assert stereo[0] == np.float32(20000 / 32768)
    assert stereo[0] < 0.7
    assert stereo[1] == np.float32(0.0)
    three = pcm_to_float32_mono(_i16(300, 600, 900), channels=3)
    assert three[0] == np.float32(600 / 32768)
    cancel = pcm_to_float32_mono(_i32(2**30, -(2**30)), channels=2, sample_width=4)
    assert cancel[0] == np.float32(0.0)


def test_16k_mono_does_not_call_the_resampler(monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("resampler should not run")

    monkeypatch.setattr(audio_mod, "_resample_soxr", boom)
    monkeypatch.setattr(audio_mod, "_resample_scipy", boom)
    out = to_float32_mono_16k(_i16(16384, -16384), 16000)
    assert np.allclose(out, [0.5, -0.5])


def test_resample_48k_to_16k_uses_soxr_and_keeps_level(monkeypatch):
    called = {}
    real = audio_mod._resample_soxr

    def wrap(samples, src, dst):
        called["yes"] = (src, dst)
        return real(samples, src, dst)

    monkeypatch.setattr(audio_mod, "_resample_soxr", wrap)
    rate = 48000
    count = rate // 2
    step = np.arange(count, dtype=np.float64) / rate
    floats = 0.5 * np.sin(2 * np.pi * 220 * step)
    pcm = np.clip(np.round(floats * 32768.0), -32768, 32767).astype("<i2").tobytes()
    out = to_float32_mono_16k(pcm, rate)
    assert called["yes"] == (48000, 16000)
    assert out.dtype == np.float32
    assert abs(len(out) - 8000) < 30
    peak = float(np.max(np.abs(out)))
    assert peak <= 1.0
    assert 0.35 < peak < 0.7


def test_scipy_resample_poly_is_the_fallback(monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("soxr missing")

    monkeypatch.setattr(audio_mod, "_resample_soxr", boom)
    rate = 48000
    count = rate // 5
    step = np.arange(count, dtype=np.float64) / rate
    floats = 0.4 * np.sin(2 * np.pi * 200 * step)
    pcm = np.clip(np.round(floats * 32768.0), -32768, 32767).astype("<i2").tobytes()
    out = to_float32_mono_16k(pcm, rate)
    assert out.dtype == np.float32
    assert abs(len(out) - 3200) < 20
    assert float(np.max(np.abs(out))) <= 1.0


def test_streaming_resampler_downmixes_loopback_stereo():
    rate = 48000
    count = rate
    step = np.arange(count, dtype=np.float64) / rate
    mono = 0.5 * np.sin(2 * np.pi * 180 * step)
    ints = np.clip(np.round(mono * 32768.0), -32768, 32767).astype("<i2")
    stereo = np.repeat(ints.reshape(-1, 1), 2, axis=1)
    opposite = np.stack([ints, np.negative(ints)], axis=1)
    stream = PcmStream()
    cancel = PcmStream()
    parts = []
    zeros = []
    step_bytes = int(rate * 0.1) * 2 * 2
    raw = np.ascontiguousarray(stereo).tobytes()
    neg = np.ascontiguousarray(opposite).tobytes()
    for offset in range(0, len(raw), step_bytes):
        parts.append(stream.convert(raw[offset : offset + step_bytes], rate, channels=2))
        zeros.append(cancel.convert(neg[offset : offset + step_bytes], rate, channels=2))
    audio = np.concatenate(parts)
    cancelled = np.concatenate(zeros)
    assert abs(len(audio) - 16000) < 400
    peak = float(np.max(np.abs(audio)))
    assert peak <= 1.0
    assert peak > 0.35
    assert float(np.max(np.abs(cancelled))) < 1e-4


def test_scipy_streaming_fallback(monkeypatch):
    import soxr

    def boom(*_args, **_kwargs):
        raise RuntimeError("no soxr stream")

    monkeypatch.setattr(soxr, "ResampleStream", boom)
    audio = resample_mono(np.full(4800, 0.25, dtype=np.float32), 48000, 16000)
    assert audio.dtype == np.float32
    assert abs(len(audio) - 1600) < 20
    assert float(np.max(np.abs(audio))) <= 1.0
