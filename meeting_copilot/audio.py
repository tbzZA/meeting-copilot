"""WASAPI loopback (Them) and microphone (Me) as two streams.

Loopback devices are opened as capture inputs. That is the WASAPI loopback
contract used by pyaudiowpatch: the render endpoint is mirrored into a
capture stream, so meeting audio is not mixed into the microphone buffer.

Frames leave the device at its native rate and channel count. Conversion to
16 kHz mono float32 happens once, with soxr (SciPy if soxr cannot load),
before voice activity detection. This module is imported on Linux for those
helpers and for a clear error when capture is started off Windows. It does
not import pyaudiowpatch until `WasapiCapturer.start` runs on Windows.
"""

from __future__ import annotations

import array
import math
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


class AudioUnsupportedError(RuntimeError):
    """Capture cannot start on this machine. The sidecar can still serve the UI."""


@dataclass(frozen=True)
class AudioChunk:
    speaker: str
    pcm: bytes
    sample_rate: int
    silent: bool = False
    channels: int = 1
    sample_width: int = 2

    def __post_init__(self) -> None:
        if self.speaker not in ("Me", "Them"):
            raise ValueError(f"speaker must be Me or Them, not {self.speaker!r}")


OnChunk = Callable[[AudioChunk], None]


class WasapiCapturer:
    """Two capture threads. `Them` is default-output loopback. `Me` is the mic."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        frame_ms: int | None = None,
        chunk_ms: int | None = None,
        silence_rms: float = 250.0,
        loopback_device: str = "",
        mic_device: str = "",
    ) -> None:
        self.sample_rate = sample_rate
        if frame_ms is None:
            frame_ms = 100 if chunk_ms is None else chunk_ms
        self.frame_ms = int(frame_ms)
        # Older callers and configs say chunk_ms. It is the capture frame, not
        # the utterance length — segmentation decides that.
        self.chunk_ms = self.frame_ms
        self.silence_rms = silence_rms
        self.loopback_device = loopback_device
        self.mic_device = mic_device
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._pa = None
        self._lock = threading.Lock()

    @classmethod
    def from_config(cls, config: object) -> WasapiCapturer:
        frame = getattr(config, "frame_ms", None) or getattr(config, "chunk_ms", 100)
        return cls(
            sample_rate=int(getattr(config, "sample_rate")),
            frame_ms=int(frame),
            silence_rms=float(getattr(config, "silence_rms")),
            loopback_device=str(getattr(config, "loopback_device") or ""),
            mic_device=str(getattr(config, "mic_device") or ""),
        )

    def start(self, on_chunk: OnChunk) -> None:
        if sys.platform != "win32":
            raise AudioUnsupportedError(
                "WASAPI loopback capture requires Windows. "
                "The panel stays up; audio is not captured on this machine."
            )
        try:
            import pyaudiowpatch as pyaudio
        except ImportError as exc:
            raise AudioUnsupportedError(
                "pyaudiowpatch is required on Windows. "
                "Install it with: pip install pyaudiowpatch"
            ) from exc

        with self._lock:
            if self._threads:
                return
            self._stop.clear()
            audio = pyaudio.PyAudio()
            self._pa = audio
            try:
                loopback, mic = _select_devices(
                    audio,
                    pyaudio,
                    loopback_query=self.loopback_device,
                    mic_query=self.mic_device,
                )
            except Exception:
                audio.terminate()
                self._pa = None
                raise

            self._threads = [
                threading.Thread(
                    target=self._reader,
                    name="copilot-them",
                    args=(audio, pyaudio, loopback, "Them", on_chunk),
                    daemon=True,
                ),
                threading.Thread(
                    target=self._reader,
                    name="copilot-me",
                    args=(audio, pyaudio, mic, "Me", on_chunk),
                    daemon=True,
                ),
            ]
            for thread in self._threads:
                thread.start()

    def stop(self) -> None:
        self._stop.set()
        threads = list(self._threads)
        for thread in threads:
            thread.join(timeout=2.0)
        with self._lock:
            self._threads = []
            if self._pa is not None:
                try:
                    self._pa.terminate()
                except Exception:
                    pass
                self._pa = None

    def _reader(self, audio, pyaudio, device: dict, speaker: str, on_chunk: OnChunk) -> None:
        channels = int(device.get("maxInputChannels") or 1)
        if channels < 1:
            channels = 1
        rate = int(device.get("defaultSampleRate") or 48000)
        stream = audio.open(
            format=pyaudio.paInt16,
            channels=channels,
            rate=rate,
            input=True,
            input_device_index=int(device["index"]),
            frames_per_buffer=1024,
        )
        # Native frames, including silence. The segmenter measures the pause.
        width = 2
        frame_samples = max(1, int(rate * self.frame_ms / 1000))
        frame_bytes = frame_samples * channels * width
        pending = bytearray()
        try:
            while not self._stop.is_set():
                try:
                    data = stream.read(1024, exception_on_overflow=False)
                except Exception:
                    break
                pending.extend(data)
                while len(pending) >= frame_bytes:
                    piece = bytes(pending[:frame_bytes])
                    del pending[:frame_bytes]
                    on_chunk(
                        AudioChunk(
                            speaker,
                            piece,
                            rate,
                            silent=False,
                            channels=channels,
                            sample_width=width,
                        )
                    )
        finally:
            align = channels * width
            if len(pending) >= align:
                usable = len(pending) - (len(pending) % align)
                try:
                    on_chunk(
                        AudioChunk(
                            speaker,
                            bytes(pending[:usable]),
                            rate,
                            silent=False,
                            channels=channels,
                            sample_width=width,
                        )
                    )
                except Exception:
                    pass
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                pass


def _select_devices(audio, pyaudio, *, loopback_query: str, mic_query: str) -> tuple[dict, dict]:
    try:
        wasapi = audio.get_host_api_info_by_type(pyaudio.paWASAPI)
    except OSError as exc:
        raise AudioUnsupportedError("WASAPI is not available on this host.") from exc

    loopbacks = list(audio.get_loopback_device_info_generator())
    if not loopbacks:
        raise AudioUnsupportedError("No WASAPI loopback device was found.")

    default_out = audio.get_device_info_by_index(wasapi["defaultOutputDevice"])
    loopback = _match_loopback(loopbacks, default_out, loopback_query)
    if loopback is None:
        raise AudioUnsupportedError(
            "No WASAPI loopback device matched "
            f"{loopback_query or default_out.get('name', 'the default output')!r}."
        )

    if mic_query:
        mic = _match_input(audio, mic_query)
        if mic is None:
            raise AudioUnsupportedError(f"No microphone matched {mic_query!r}.")
    else:
        mic = audio.get_device_info_by_index(wasapi["defaultInputDevice"])
    if int(mic.get("maxInputChannels") or 0) < 1:
        raise AudioUnsupportedError("The selected microphone has no input channels.")
    return loopback, mic


def _match_loopback(loopbacks: list[dict], default_out: dict, query: str) -> dict | None:
    if query:
        needle = query.lower()
        for device in loopbacks:
            if needle in str(device.get("name", "")).lower():
                return device
        return None
    if default_out.get("isLoopbackDevice"):
        return default_out
    speaker_name = str(default_out.get("name", ""))
    for device in loopbacks:
        if speaker_name and speaker_name in str(device.get("name", "")):
            return device
    return loopbacks[0]


def _match_input(audio, query: str) -> dict | None:
    needle = query.lower()
    count = int(audio.get_device_count())
    for index in range(count):
        device = audio.get_device_info_by_index(index)
        if int(device.get("maxInputChannels") or 0) < 1:
            continue
        if device.get("isLoopbackDevice"):
            continue
        if needle in str(device.get("name", "")).lower():
            return device
    return None


def pcm16_samples(pcm: bytes) -> array.array:
    """Little-endian int16 PCM as a native array."""
    even = len(pcm) - (len(pcm) % 2)
    samples = array.array("h")
    if even:
        samples.frombytes(pcm[:even])
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def samples_to_pcm16(samples: array.array) -> bytes:
    out = array.array("h", samples)
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def pcm16_to_float_list(pcm: bytes) -> list[float]:
    samples = pcm16_samples(pcm)
    return [sample / 32768.0 for sample in samples]


def rms_int16(pcm: bytes) -> float:
    samples = pcm16_samples(pcm)
    if not samples:
        return 0.0
    total = 0.0
    for sample in samples:
        total += float(sample) * float(sample)
    return math.sqrt(total / len(samples))


def downmix_int16(pcm: bytes, channels: int) -> bytes:
    if channels <= 1:
        return pcm[: len(pcm) - (len(pcm) % 2)]
    samples = pcm16_samples(pcm)
    usable = len(samples) - (len(samples) % channels)
    mono = array.array("h")
    for index in range(0, usable, channels):
        acc = 0
        for channel in range(channels):
            acc += int(samples[index + channel])
        mixed = int(acc / channels)
        if mixed > 32767:
            mixed = 32767
        elif mixed < -32768:
            mixed = -32768
        mono.append(mixed)
    return samples_to_pcm16(mono)


def resample_linear_int16(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError("sample rates must be positive")
    if src_rate == dst_rate or not pcm:
        return pcm[: len(pcm) - (len(pcm) % 2)]
    samples = pcm16_samples(pcm)
    if len(samples) < 2:
        return samples_to_pcm16(samples)
    out_len = max(1, int(round(len(samples) * dst_rate / src_rate)))
    out = array.array("h")
    span = len(samples) - 1
    for index in range(out_len):
        if out_len == 1:
            position = 0.0
        else:
            position = index * span / (out_len - 1)
        left = int(position)
        frac = position - left
        right = left + 1 if left + 1 < len(samples) else left
        value = int(round(samples[left] + (samples[right] - samples[left]) * frac))
        if value > 32767:
            value = 32767
        elif value < -32768:
            value = -32768
        out.append(value)
    return samples_to_pcm16(out)


_PCM_SCALE = {2: np.float32(32768.0), 4: np.float32(2147483648.0)}
_PCM_DTYPE = {2: "<i2", 4: "<i4"}


def pcm_to_float32_mono(pcm: bytes, *, channels: int = 1, sample_width: int = 2) -> np.ndarray:
    """Interleaved little-endian PCM to mono float32 in [-1, 1].

    int16 is divided by 32768 and int32 by 2**31. Channels are averaged in
    float so a loud stereo pair is not clipped and is not doubled.
    """
    if channels < 1:
        raise ValueError("channels must be positive")
    if sample_width not in _PCM_SCALE:
        raise ValueError("sample_width must be 2 (int16) or 4 (int32)")
    if not pcm:
        return np.zeros(0, dtype=np.float32)
    frame = sample_width * channels
    usable = len(pcm) - (len(pcm) % frame)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    raw = np.frombuffer(pcm[:usable], dtype=_PCM_DTYPE[sample_width])
    samples = raw.astype(np.float32) / _PCM_SCALE[sample_width]
    if channels == 1:
        return np.ascontiguousarray(samples, dtype=np.float32)
    mixed = samples.reshape(-1, channels).mean(axis=1, dtype=np.float32)
    return np.ascontiguousarray(mixed, dtype=np.float32)


def _clip_unit(samples: np.ndarray) -> np.ndarray:
    """Drop only filter overshoot outside [-1, 1]. In-range samples stay put."""
    np.clip(samples, -1.0, 1.0, out=samples)
    return samples


def _resample_soxr(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    import soxr

    out = soxr.resample(
        np.ascontiguousarray(samples, dtype=np.float32),
        float(src_rate),
        float(dst_rate),
        quality="HQ",
    )
    return np.asarray(out, dtype=np.float32).reshape(-1)


def _resample_scipy(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    from scipy.signal import resample_poly

    divisor = math.gcd(int(src_rate), int(dst_rate))
    out = resample_poly(
        np.ascontiguousarray(samples, dtype=np.float32),
        int(dst_rate) // divisor,
        int(src_rate) // divisor,
    )
    return np.asarray(out, dtype=np.float32).reshape(-1)


def resample_mono(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """16-bit-scale float audio to `dst_rate`. soxr, then scipy.signal.resample_poly."""
    audio = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
    if audio.size == 0 or int(src_rate) == int(dst_rate):
        return audio
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError("sample rates must be positive")
    try:
        return _clip_unit(_resample_soxr(audio, int(src_rate), int(dst_rate)))
    except Exception:
        return _clip_unit(_resample_scipy(audio, int(src_rate), int(dst_rate)))


def to_float32_mono_16k(
    pcm: bytes,
    sample_rate: int,
    *,
    channels: int = 1,
    sample_width: int = 2,
) -> np.ndarray:
    """One-shot conversion Whisper can consume. No extra gain."""
    if sample_rate <= 0:
        raise ValueError("sample rates must be positive")
    mono = pcm_to_float32_mono(pcm, channels=channels, sample_width=sample_width)
    if int(sample_rate) == 16000:
        return mono
    return resample_mono(mono, int(sample_rate), 16000)


def float32_to_pcm16(samples: np.ndarray) -> bytes:
    scaled = np.round(np.clip(samples, -1.0, 1.0) * 32768.0)
    ints = np.clip(scaled, -32768, 32767).astype("<i2")
    return ints.tobytes()


class StreamingResampler:
    """soxr.ResampleStream so chunk edges are not refiltered from scratch."""

    def __init__(self, src_rate: int, dst_rate: int = 16000) -> None:
        if src_rate <= 0 or dst_rate <= 0:
            raise ValueError("sample rates must be positive")
        self.src_rate = int(src_rate)
        self.dst_rate = int(dst_rate)
        self._stream = None
        self._soxr_failed = self.src_rate == self.dst_rate
        if not self._soxr_failed:
            self._open()

    def _open(self) -> None:
        try:
            import soxr

            self._stream = soxr.ResampleStream(
                self.src_rate,
                self.dst_rate,
                1,
                dtype="float32",
                quality="HQ",
            )
        except Exception:
            self._soxr_failed = True
            self._stream = None

    def process(self, samples: np.ndarray) -> np.ndarray:
        audio = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
        if audio.size == 0 or self.src_rate == self.dst_rate:
            return audio
        if self._stream is not None:
            try:
                out = self._stream.resample_chunk(audio)
                return _clip_unit(np.asarray(out, dtype=np.float32).reshape(-1))
            except Exception:
                self._soxr_failed = True
                self._stream = None
        return _clip_unit(_resample_scipy(audio, self.src_rate, self.dst_rate))


class PcmStream:
    """Per-speaker converter. Resampler state is not shared across Me and Them."""

    def __init__(self) -> None:
        self._rate = 0
        self._channels = 0
        self._width = 0
        self._resampler: StreamingResampler | None = None

    def reset(self) -> None:
        self._rate = 0
        self._channels = 0
        self._width = 0
        self._resampler = None

    def convert(
        self,
        pcm: bytes,
        sample_rate: int,
        channels: int = 1,
        sample_width: int = 2,
    ) -> np.ndarray:
        if (
            sample_rate != self._rate
            or channels != self._channels
            or sample_width != self._width
        ):
            self._rate = int(sample_rate)
            self._channels = int(channels)
            self._width = int(sample_width)
            self._resampler = (
                None
                if self._rate == 16000
                else StreamingResampler(self._rate, 16000)
            )
        mono = pcm_to_float32_mono(pcm, channels=self._channels, sample_width=self._width)
        if self._resampler is None:
            return mono
        return self._resampler.process(mono)
