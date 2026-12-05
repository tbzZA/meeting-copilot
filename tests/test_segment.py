"""Utterance segmentation and VAD backend order. Silero is mocked."""

import sys

import numpy as np

from meeting_copilot.segment import (
    DetectorFactory,
    EnergyDetector,
    SileroDetector,
    UtteranceSegmenter,
    WebRtcDetector,
)


def _tone(seconds: float, amp: float = 0.2, rate: int = 16000) -> np.ndarray:
    count = int(round(seconds * rate))
    step = np.arange(count, dtype=np.float64) / rate
    return (amp * np.sin(2 * np.pi * 220 * step)).astype(np.float32)


def _silence(seconds: float, rate: int = 16000) -> np.ndarray:
    return np.zeros(int(round(seconds * rate)), dtype=np.float32)


def _segmenter(**kwargs) -> UtteranceSegmenter:
    detector = EnergyDetector(threshold=0.02, frame_samples=480)
    return UtteranceSegmenter(detector, **kwargs)


def _kinds(segmenter: UtteranceSegmenter, audio: np.ndarray) -> list[str]:
    return [piece.kind for piece in segmenter.feed(audio)]


def test_short_pause_stays_inside_one_utterance():
    segmenter = _segmenter(silence_ms=700, max_utterance_s=12)
    audio = np.concatenate([_tone(0.45), _silence(0.2), _tone(0.45), _silence(0.8)])
    pieces = segmenter.feed(audio)
    utterances = [piece for piece in pieces if piece.kind == "utterance"]
    assert [piece.kind for piece in pieces] == ["start", "utterance"]
    assert len(utterances) == 1
    duration = len(utterances[0].audio) / 16000
    # Both halves plus the short gap, without the long trailing silence.
    assert 0.9 < duration < 1.5


def test_silence_past_the_window_splits_and_a_blip_does_not():
    segmenter = _segmenter(silence_ms=600)
    first = np.concatenate([_tone(0.4), _silence(0.65)])
    second = np.concatenate([_tone(0.4), _silence(0.8)])
    pieces = segmenter.feed(first) + segmenter.feed(second)
    assert [piece.kind for piece in pieces] == ["start", "utterance", "start", "utterance"]
    blip = _segmenter(silence_ms=700)
    assert _kinds(blip, np.concatenate([_tone(0.1), _silence(0.8)])) == []


def test_gap_under_the_configured_window_does_not_split():
    segmenter = _segmenter(silence_ms=600)
    audio = np.concatenate([_tone(0.35), _silence(0.5), _tone(0.35), _silence(0.8)])
    pieces = segmenter.feed(audio)
    assert [piece.kind for piece in pieces] == ["start", "utterance"]


def test_max_duration_cuts_a_long_turn_into_whole_chunks():
    segmenter = _segmenter(silence_ms=800, max_utterance_s=0.5)
    pieces = segmenter.feed(np.concatenate([_tone(1.3), _silence(0.9)]))
    utterances = [piece.audio for piece in pieces if piece.kind == "utterance"]
    assert len(utterances) >= 2
    for audio in utterances:
        assert len(audio) / 16000 >= 0.15
    assert all(len(audio) / 16000 <= 0.7 for audio in utterances)


def test_energy_threshold_is_on_the_float_scale():
    detector = EnergyDetector(threshold=0.05, frame_samples=160)
    assert detector.is_speech(np.full(160, 0.2, dtype=np.float32))
    assert not detector.is_speech(np.zeros(160, dtype=np.float32))


def test_auto_prefers_silero_then_webrtc_then_energy(monkeypatch):
    built = {}

    class FakeSilero:
        def __init__(self) -> None:
            built["silero"] = True

        name = "silero"

    monkeypatch.setattr("meeting_copilot.segment.SileroDetector", FakeSilero)
    factory = DetectorFactory("auto", energy_threshold=0.01)
    detector = factory()
    assert isinstance(detector, FakeSilero)
    assert built["silero"] is True

    def broken_silero():
        raise RuntimeError("no onnx")

    monkeypatch.setattr("meeting_copilot.segment.SileroDetector", broken_silero)

    class FakeVad:
        def __init__(self, mode: int) -> None:
            self.mode = mode

        def is_speech(self, pcm: bytes, rate: int) -> bool:
            return max(pcm) > 0

    class FakeWebRtc:
        @staticmethod
        def Vad(mode: int) -> FakeVad:
            return FakeVad(mode)

    monkeypatch.setitem(sys.modules, "webrtcvad", FakeWebRtc)
    webrtc_factory = DetectorFactory("auto", energy_threshold=0.01)
    assert isinstance(webrtc_factory(), WebRtcDetector)

    monkeypatch.setattr("meeting_copilot.segment.WebRtcDetector", broken_silero)
    energy_factory = DetectorFactory("auto", energy_threshold=0.01)
    energy = energy_factory()
    assert isinstance(energy, EnergyDetector)


def test_silero_detector_uses_the_faster_whisper_session(monkeypatch):
    class Session:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, _names, feeds):
            self.calls += 1
            # The session input is 64 samples of context plus the 512-sample frame.
            window = np.asarray(feeds["input"]).reshape(-1)[-512:]
            energy = float(np.max(np.abs(window)))
            prob = np.array([0.9 if energy > 0.05 else 0.01], dtype=np.float32)
            return prob, feeds["h"], feeds["c"]

    session = Session()

    class Model:
        def __init__(self) -> None:
            self.session = session

    monkeypatch.setattr("meeting_copilot.segment._load_silero", lambda: Model())
    detector = SileroDetector()
    loud = np.full(512, 0.2, dtype=np.float32)
    quiet = np.zeros(512, dtype=np.float32)
    assert detector.is_speech(loud) is True
    assert detector.is_speech(quiet) is False
    assert session.calls >= 3
