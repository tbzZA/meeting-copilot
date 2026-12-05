"""Per-stream voice activity and utterance segmentation.

Silero (the ONNX model shipped with faster-whisper) is preferred. webrtcvad
is the next choice, then an energy detector. Me and Them each keep their own
detector state. Audio is already 16 kHz mono float32.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger("meeting_copilot.segment")

SAMPLE_RATE = 16000
_ENERGY_FLOOR = 250.0 / 32768.0


@dataclass(frozen=True)
class SegmentPiece:
    """`start` opens the grey partial. `utterance` is ready to transcribe."""

    kind: str
    audio: np.ndarray | None = None


def _energy_is_speech(frame: np.ndarray, threshold: float) -> bool:
    if frame.size == 0:
        return False
    rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
    return rms >= threshold


def _float_to_pcm16(frame: np.ndarray) -> bytes:
    scaled = np.round(np.clip(frame, -1.0, 1.0) * 32768.0)
    ints = np.clip(scaled, -32768, 32767).astype("<i2")
    return ints.tobytes()


class EnergyDetector:
    """RMS gate. `threshold` is on the float32 [-1, 1] scale."""

    name = "energy"

    def __init__(self, threshold: float = _ENERGY_FLOOR, frame_samples: int = 480) -> None:
        if frame_samples < 1:
            raise ValueError("frame_samples must be positive")
        self.threshold = float(threshold)
        self.frame_samples = int(frame_samples)

    def reset(self) -> None:
        return None

    def is_speech(self, frame: np.ndarray) -> bool:
        return _energy_is_speech(frame, self.threshold)


class WebRtcDetector:
    """webrtcvad at 30 ms / 16 kHz. Imported only when this backend is built."""

    name = "webrtc"
    frame_samples = 480

    def __init__(self) -> None:
        import webrtcvad

        self._vad = webrtcvad.Vad(2)

    def reset(self) -> None:
        return None

    def is_speech(self, frame: np.ndarray) -> bool:
        if frame.size != self.frame_samples:
            raise ValueError("webrtcvad frames must be 30 ms at 16 kHz")
        return bool(self._vad.is_speech(_float_to_pcm16(frame), SAMPLE_RATE))


def _load_silero():
    from faster_whisper.vad import get_vad_model

    return get_vad_model()


class SileroDetector:
    """Streaming Silero probabilities from faster-whisper's ONNX session.

    State (h, c, and the 64-sample context) is per stream. A single shared
    session is safe because the pipeline transcribes one stream at a time.
    """

    name = "silero"
    frame_samples = 512

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = float(threshold)
        self.neg_threshold = max(self.threshold - 0.15, 0.01)
        self._model = _load_silero()
        self.reset()
        # Fail at construction if this build's session cannot score a frame,
        # so the factory can pick another backend before the meeting starts.
        self.is_speech(np.zeros(self.frame_samples, dtype=np.float32))
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)
        self._speaking = False

    def is_speech(self, frame: np.ndarray) -> bool:
        prob = self._probability(frame)
        cutoff = self.neg_threshold if self._speaking else self.threshold
        self._speaking = prob >= cutoff
        return self._speaking

    def _probability(self, frame: np.ndarray) -> float:
        window = np.asarray(frame, dtype=np.float32).reshape(-1)
        if window.size != self.frame_samples:
            raise ValueError("Silero frames must be 512 samples at 16 kHz")
        features = np.concatenate([self._context, window.reshape(1, -1)], axis=1)
        out, nxt_h, nxt_c = self._model.session.run(
            None,
            {
                "input": np.ascontiguousarray(features, dtype=np.float32),
                "h": self._h,
                "c": self._c,
            },
        )
        self._h = np.array(nxt_h, dtype=np.float32, copy=True)
        self._c = np.array(nxt_c, dtype=np.float32, copy=True)
        self._context = window[-64:].reshape(1, -1).astype(np.float32, copy=True)
        return float(np.asarray(out).reshape(-1)[0])


class DetectorFactory:
    """Build a fresh detector per speaker. The backend is chosen once."""

    def __init__(self, backend: str = "auto", energy_threshold: float = _ENERGY_FLOOR) -> None:
        self.backend = (backend or "auto").strip().lower()
        self.energy_threshold = float(energy_threshold)
        self._kind: str | None = None
        if self.backend not in {"auto", "silero", "webrtc", "energy"}:
            raise ValueError(
                f"VAD backend must be auto, silero, webrtc, or energy, not {backend!r}"
            )

    def __call__(self):
        kind = self._kind or self._resolve()
        if kind == "silero":
            return SileroDetector()
        if kind == "webrtc":
            return WebRtcDetector()
        return EnergyDetector(self.energy_threshold)

    def _resolve(self) -> str:
        if self.backend == "energy":
            self._kind = "energy"
            return self._kind
        if self.backend in {"silero", "auto"}:
            try:
                SileroDetector()
            except Exception as exc:
                logger.warning("Silero VAD unavailable (%s).", exc)
                if self.backend == "silero":
                    logger.warning("Falling back to energy VAD.")
                    self._kind = "energy"
                    return self._kind
            else:
                logger.info("Voice activity detection: silero")
                self._kind = "silero"
                return self._kind
        if self.backend in {"webrtc", "auto"}:
            try:
                WebRtcDetector()
            except Exception as exc:
                logger.warning("webrtcvad unavailable (%s).", exc)
            else:
                logger.info("Voice activity detection: webrtcvad")
                self._kind = "webrtc"
                return self._kind
        if self.backend == "auto":
            logger.warning("Using energy VAD (Silero and webrtcvad are unavailable).")
        self._kind = "energy"
        return self._kind


def _tail(samples: np.ndarray, max_n: int) -> np.ndarray:
    if samples.size <= max_n:
        return samples
    return np.ascontiguousarray(samples[-max_n:])


class UtteranceSegmenter:
    """Accumulate speech until `silence_ms` of quiet, or `max_utterance_s`.

    A pause shorter than the silence window stays inside the same utterance,
    so a sentence is not transcribed one word at a time. `start` is emitted
    once the speech is long enough to show the grey partial.
    """

    def __init__(
        self,
        detector,
        *,
        silence_ms: int = 700,
        max_utterance_s: float = 12.0,
        min_speech_ms: int = 200,
        sample_rate: int = SAMPLE_RATE,
        preroll_ms: int = 240,
        tail_ms: int = 120,
    ) -> None:
        self.detector = detector
        self.sample_rate = int(sample_rate)
        self._silence_need = int(self.sample_rate * int(silence_ms) / 1000)
        self._max_samples = max(1, int(self.sample_rate * float(max_utterance_s)))
        self._min_samples = int(self.sample_rate * int(min_speech_ms) / 1000)
        self._preroll_max = int(self.sample_rate * int(preroll_ms) / 1000)
        self._tail_keep = int(self.sample_rate * int(tail_ms) / 1000)
        self.reset()

    def reset(self) -> None:
        self._hold = np.zeros(0, dtype=np.float32)
        self._preroll = np.zeros(0, dtype=np.float32)
        self._utter: list[np.ndarray] = []
        self._utter_n = 0
        self._speech_n = 0
        self._silence_n = 0
        self._active = False
        self._announced = False
        self._continue = False
        reset = getattr(self.detector, "reset", None)
        if reset is not None:
            reset()

    def feed(self, audio: np.ndarray) -> list[SegmentPiece]:
        incoming = np.array(audio, dtype=np.float32, copy=True).reshape(-1)
        if incoming.size == 0:
            return []
        self._hold = incoming if self._hold.size == 0 else np.concatenate([self._hold, incoming])
        frame_n = int(self.detector.frame_samples)
        events: list[SegmentPiece] = []
        while self._hold.size >= frame_n:
            frame = self._hold[:frame_n].copy()
            self._hold = self._hold[frame_n:]
            events.extend(self._on_frame(frame, bool(self.detector.is_speech(frame))))
        return events

    def flush(self) -> np.ndarray | None:
        """Return buffered speech when the session ends, else None."""
        if self._active and self._hold.size:
            self._utter.append(self._hold.copy())
            self._utter_n += int(self._hold.size)
        self._hold = np.zeros(0, dtype=np.float32)
        if not self._active or self._speech_n < self._min_samples:
            self._clear_utterance()
            return None
        audio = self._assemble(trim=True)
        self._clear_utterance()
        if audio.size == 0:
            return None
        return audio

    def _on_frame(self, frame: np.ndarray, speech: bool) -> list[SegmentPiece]:
        if speech:
            return self._on_speech(frame)
        return self._on_silence(frame)

    def _on_speech(self, frame: np.ndarray) -> list[SegmentPiece]:
        events: list[SegmentPiece] = []
        if not self._active:
            preroll = self._preroll
            self._preroll = np.zeros(0, dtype=np.float32)
            self._utter = [np.array(preroll, dtype=np.float32, copy=True)] if preroll.size else []
            self._utter_n = int(preroll.size)
            self._speech_n = 0
            self._silence_n = 0
            self._active = True
            self._announced = False
        self._utter.append(frame)
        self._utter_n += int(frame.size)
        self._speech_n += int(frame.size)
        self._silence_n = 0
        if not self._announced and (self._continue or self._speech_n >= self._min_samples):
            self._announced = True
            self._continue = False
            events.append(SegmentPiece("start"))
        if self._utter_n >= self._max_samples:
            audio = self._assemble(trim=False)
            self._clear_utterance()
            self._continue = True
            events.append(SegmentPiece("utterance", audio))
        return events

    def _on_silence(self, frame: np.ndarray) -> list[SegmentPiece]:
        if not self._active:
            combined = frame if self._preroll.size == 0 else np.concatenate([self._preroll, frame])
            self._preroll = _tail(combined, self._preroll_max)
            self._continue = False
            return []
        self._utter.append(frame)
        self._utter_n += int(frame.size)
        self._silence_n += int(frame.size)
        if self._silence_n < self._silence_need and self._utter_n < self._max_samples:
            return []
        return self._close()

    def _close(self) -> list[SegmentPiece]:
        announced = self._announced
        enough = self._speech_n >= self._min_samples
        audio = self._assemble(trim=True) if enough else None
        self._clear_utterance()
        if enough and audio is not None and audio.size:
            return [SegmentPiece("utterance", audio)]
        if announced:
            return [SegmentPiece("cancel")]
        return []

    def _assemble(self, *, trim: bool) -> np.ndarray:
        if not self._utter:
            return np.zeros(0, dtype=np.float32)
        audio = self._utter[0] if len(self._utter) == 1 else np.concatenate(self._utter)
        if trim and self._silence_n > self._tail_keep:
            extra = self._silence_n - self._tail_keep
            if 0 < extra < audio.size:
                audio = audio[:-extra]
        return np.ascontiguousarray(audio, dtype=np.float32)

    def _clear_utterance(self) -> None:
        self._utter = []
        self._utter_n = 0
        self._speech_n = 0
        self._silence_n = 0
        self._active = False
        self._announced = False
        self._continue = False
