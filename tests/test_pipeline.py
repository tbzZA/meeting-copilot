"""Pipeline with Whisper and xAI replaced by fakes. No network, no audio device."""

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from meeting_copilot.audio import AudioChunk
from meeting_copilot.llm import MissingApiKeyError
from meeting_copilot.pipeline import Pipeline, TranscriptStore
from meeting_copilot.retrieval import LocalRetriever
from meeting_copilot.server import AudioBridge, EventBus
from meeting_copilot.stt import FasterWhisperTranscriber, select_whisper_runtime
from meeting_copilot.trigger import TriggerDetector


class Segment:
    def __init__(self, text: str) -> None:
        self.text = text


class FakeWhisper:
    def __init__(self) -> None:
        self.audio = None
        self.kwargs = None

    def transcribe(self, audio, **kwargs):
        self.audio = audio
        self.kwargs = kwargs
        return [Segment(" Can we ship the pilot?"), Segment("  ")], None


class FakeLLM:
    def __init__(self, tokens=None) -> None:
        self.tokens = list(tokens or ["Yes. ", "Confirm the date."])
        self.calls = []

    def stream_suggestion(self, messages):
        self.calls.append(messages)
        yield from self.tokens


class BoomTranscriber:
    def transcribe_pcm(self, pcm, sample_rate):
        raise AssertionError("transcriber should not have been called")


def make_pipeline(tmp_path: Path | None = None, **kwargs) -> tuple[Pipeline, FakeLLM]:
    llm = kwargs.pop("llm", None) or FakeLLM()
    store = kwargs.pop("store", None)
    if store is None:
        store = TranscriptStore(False, tmp_path)
    pipeline = Pipeline(
        model="grok-4.20-non-reasoning",
        transcriber=kwargs.pop("transcriber", BoomTranscriber()),
        llm=llm,
        retriever=kwargs.pop("retriever", None),
        triggers=kwargs.pop("triggers", TriggerDetector(debounce_s=8, min_gap_s=2)),
        store=store,
        wall_clock=lambda: 1_700_000_000.0,
        vad_backend=kwargs.pop("vad_backend", "energy"),
        **kwargs,
    )
    return pipeline, llm


def _tone(seconds: float, rate: int = 16000, amp: float = 0.2, channels: int = 1) -> bytes:
    count = int(round(seconds * rate))
    step = np.arange(count, dtype=np.float64) / rate
    mono = amp * np.sin(2 * np.pi * 220 * step)
    ints = np.clip(np.round(mono * 32768.0), -32768, 32767).astype("<i2")
    if channels == 1:
        return ints.tobytes()
    stacked = np.repeat(ints.reshape(-1, 1), channels, axis=1)
    return np.ascontiguousarray(stacked).tobytes()


def _silence(seconds: float, rate: int = 16000, channels: int = 1, sample_width: int = 2) -> bytes:
    return b"\x00" * int(round(seconds * rate)) * channels * sample_width


def _feed_emit(pipeline, pcm, tokens, speaker="Them", now=0, rate=16000, channels=1):
    events = []
    step = max(2, int(rate * 0.1) * channels * 2)

    def emit(event):
        if event.type == "suggestion_token":
            tokens.append(event)

    for offset in range(0, len(pcm), step):
        events.extend(
            pipeline.handle_audio(
                speaker,
                pcm[offset : offset + step],
                rate,
                channels=channels,
                now=now,
                emit=emit,
            )
        )
    return events


def _feed(pipeline: Pipeline, pcm: bytes, speaker: str = "Them", now: float = 0, rate: int = 16000, channels: int = 1) -> list:
    events = []
    step = int(rate * 0.1) * channels * 2
    if step < 2:
        step = 2
    for offset in range(0, len(pcm), step):
        events.extend(
            pipeline.handle_audio(
                speaker,
                pcm[offset : offset + step],
                rate,
                channels=channels,
                now=now,
            )
        )
    return events


def test_whisper_runtime_uses_cuda_model_only_when_present():
    cuda = select_whisper_runtime("small", "base", probe=lambda: True)
    assert (cuda.model_size, cuda.device, cuda.compute_type) == ("small", "cuda", "float16")
    cpu = select_whisper_runtime("small", "base", probe=lambda: False)
    assert (cpu.model_size, cpu.device, cpu.compute_type) == ("base", "cpu", "int8")


def test_transcriber_joins_segments_on_a_whole_utterance():
    model = FakeWhisper()
    stt = FasterWhisperTranscriber(
        "small.en",
        "cpu",
        "int8",
        "en",
        model_factory=lambda: model,
    )
    text = stt.transcribe_pcm(b"\x00\x00" * 320, 16000, initial_prompt="NIST, LLM")
    assert text == "Can we ship the pilot?"
    assert isinstance(model.audio, np.ndarray)
    assert model.audio.dtype == np.float32
    assert model.kwargs["beam_size"] == 5
    assert model.kwargs["condition_on_previous_text"] is True
    assert model.kwargs["vad_filter"] is True
    assert model.kwargs["language"] == "en"
    assert model.kwargs["initial_prompt"] == "NIST, LLM"
    assert model.kwargs["temperature"] == (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def test_audio_path_streams_a_suggestion_from_mocked_whisper_and_xai():
    model = FakeWhisper()
    stt = FasterWhisperTranscriber(
        "small.en", "cpu", "int8", "en", model_factory=lambda: model
    )
    pipeline, llm = make_pipeline(transcriber=stt, vocabulary=("NIST", "LLM"))
    pipeline.start_session()
    tokens = []
    events = _feed_emit(
        pipeline,
        _tone(0.4) + _silence(0.8),
        tokens,
    )
    assert any(
        event.type == "transcript" and event.data["text"] == "Can we ship the pilot?" and not event.data["partial"]
        for event in events
    )
    assert [event.data["token"] for event in events if event.type == "suggestion_token"] == [
        "Yes. ",
        "Confirm the date.",
    ]
    assert tokens[0].data["token"] == "Yes. "
    done = next(event for event in events if event.type == "suggestion_done")
    assert done.data["answer"] == ""
    assert done.data["points"] == ["Yes.", "Confirm the date."]
    assert done.data["suggestion"] == "- Yes.\n- Confirm the date."
    assert llm.calls
    blob = str(llm.calls[0])
    assert "Them: Can we ship the pilot?" in blob
    assert "xai-" not in blob
    assert pipeline.model == "grok-4.20-non-reasoning"
    assert model.kwargs["beam_size"] == 5
    assert model.kwargs["condition_on_previous_text"] is True
    assert "NIST" in model.kwargs["initial_prompt"]
    assert "LLM" in model.kwargs["initial_prompt"]
    assert model.audio.dtype == np.float32
    assert len(model.audio) > 4000


def test_statement_does_not_call_the_llm():
    pipeline, llm = make_pipeline()
    pipeline.start_session()
    events = pipeline.handle_text("Me", "Thanks everyone, glad you could join.", now=0)
    assert events[0].data["partial"] is False
    assert llm.calls == []
    assert pipeline.questions == []


def test_session_does_not_capture_before_start_or_after_end():
    pipeline, llm = make_pipeline()
    assert pipeline.handle_text("Them", "Can we ship the pilot?", now=0) == []
    pipeline.start_session()
    pipeline.handle_text("Them", "Can we ship the pilot?", now=0)
    assert llm.calls
    pipeline.end_session()
    assert pipeline.handle_text("Them", "What is the new date?", now=30) == []


def test_restart_clears_the_previous_session():
    pipeline, _llm = make_pipeline()
    pipeline.start_session()
    pipeline.handle_text("Me", "Thanks everyone, glad you could join.", now=0)
    assert pipeline.transcript
    pipeline.end_session()
    pipeline.start_session()
    assert pipeline.transcript == []
    assert pipeline.questions == []


def test_pause_keeps_transcript_and_skips_suggestions():
    pipeline, llm = make_pipeline()
    pipeline.start_session()
    pipeline.set_paused(True)
    events = pipeline.handle_text("Them", "Can we ship the pilot?", now=0)
    assert events[0].type == "transcript"
    assert llm.calls == []
    assert pipeline.snapshot()["paused"] is True


def test_mute_drops_the_mic_and_keeps_meeting_audio():
    calls = []

    class Spy:
        def transcribe_audio(self, audio, initial_prompt=None):
            calls.append(audio)
            return "Can we ship the pilot?"

    pipeline, llm = make_pipeline(transcriber=Spy())
    pipeline.start_session()
    pipeline.set_muted(True)
    assert _feed(pipeline, _tone(0.4) + _silence(0.8), speaker="Me", now=0) == []
    assert calls == []
    events = _feed(pipeline, _tone(0.4) + _silence(0.8), speaker="Them", now=0)
    assert calls
    assert any(event.type == "suggestion_start" for event in events)
    assert llm.calls


def test_clear_empties_the_board_and_keeps_listening():
    class Spy:
        def __init__(self) -> None:
            self.calls = 0
            self.text = "Thanks everyone for coming along today."

        def transcribe_audio(self, audio, initial_prompt=None):
            self.calls += 1
            return self.text

    spy = Spy()
    pipeline, llm = make_pipeline(transcriber=spy)
    pipeline.start_session()
    pipeline.set_questions_from("both")
    pipeline.handle_text("Them", "What is the budget for this quarter?", now=0)
    assert len(llm.calls) == 1
    _feed(pipeline, _tone(0.4) + _silence(0.8), now=3)
    assert spy.calls == 1
    segmenter = pipeline._segmenters["Them"]
    event = pipeline.clear()
    assert event.type == "cleared"
    assert pipeline.transcript == []
    assert pipeline.questions == []
    assert pipeline.session_active is True
    assert pipeline.questions_from == "both"
    assert pipeline._segmenters["Them"] is segmenter
    # Cooldown is not wiped with the board. The same question does not re-fire.
    pipeline.handle_text("Them", "What is the budget for this quarter?", now=4)
    assert len(llm.calls) == 1
    events = pipeline.handle_text("Them", "Can we move the pilot to next Friday?", now=30)
    start = next(item for item in events if item.type == "suggestion_start")
    assert start.data["speaker"] == "Them"
    assert len(llm.calls) == 2
    spy.text = "What date should we lock for the pilot?"
    again = _feed(pipeline, _tone(0.4) + _silence(0.8), now=40)
    assert spy.calls == 2
    assert any(item.type == "suggestion_start" for item in again)
    assert len(llm.calls) == 3


def test_near_duplicate_question_does_not_spam():
    pipeline, llm = make_pipeline()
    pipeline.start_session()
    pipeline.handle_text("Them", "Can we ship the pilot?", now=0)
    pipeline.handle_text("Them", "Can we ship the pilot to 40 customers?", now=1)
    assert len(llm.calls) == 1
    assert len(pipeline.questions) == 1


def test_partial_waits_for_silence_and_triggers_only_the_final(tmp_path: Path):
    store = TranscriptStore(True, tmp_path)
    calls = []

    class Spy:
        def transcribe_audio(self, audio, initial_prompt=None):
            calls.append(len(audio))
            return "Can we ship the pilot?"

    class Counting(TriggerDetector):
        def __init__(self) -> None:
            super().__init__(debounce_s=8, min_gap_s=2)
            self.evaluations = 0

        def evaluate(self, text, now=None, speaker="Them"):
            self.evaluations += 1
            return super().evaluate(text, now=now, speaker=speaker)

    triggers = Counting()
    pipeline, llm = make_pipeline(store=store, transcriber=Spy(), triggers=triggers)
    pipeline.start_session()
    partials = _feed(pipeline, _tone(0.4), now=0)
    assert partials
    assert partials[0].data["partial"] is True
    assert partials[0].data["text"] == "…"
    assert llm.calls == []
    assert triggers.evaluations == 0
    assert calls == []
    assert list(tmp_path.glob("*.jsonl")) == []
    final = _feed(pipeline, _silence(0.8), now=1)
    finished = [event for event in final if event.type == "transcript" and not event.data["partial"]]
    assert finished
    assert finished[-1].data["partial"] is False
    assert finished[-1].data["text"] == "Can we ship the pilot?"
    assert finished[-1].data["id"] == partials[0].data["id"]
    assert triggers.evaluations == 1
    assert llm.calls
    written = list(tmp_path.glob("*.jsonl"))
    assert len(written) == 1
    text = written[0].read_text(encoding="utf-8")
    assert "Can we ship the pilot" in text
    assert "…" not in text
    assert "pcm" not in text


def test_transcripts_are_not_written_unless_saving_is_on(tmp_path: Path):
    store = TranscriptStore(False, tmp_path)
    pipeline, _llm = make_pipeline(store=store)
    pipeline.start_session()
    pipeline.handle_text("Me", "Thanks everyone, glad you could join.", now=0)
    assert list(tmp_path.iterdir()) == []


def test_retrieval_cites_the_file_name_not_the_directory(tmp_path: Path):
    docs = tmp_path / "notes"
    docs.mkdir()
    (docs / "rollout-plan.md").write_text(
        "The pilot is limited to 40 customers. The exit check is 12 November.\n\n"
        "Phased rollout is approved. A big-bang launch is out of scope.\n",
        encoding="utf-8",
    )
    (docs / "kitchen.md").write_text(
        "Office snacks are restocked on Fridays. The coffee vendor is local.\n",
        encoding="utf-8",
    )
    retriever = LocalRetriever(docs, enabled=True, top_k=3)
    llm = FakeLLM(
        tokens=[
            "ANSWER: Yes, we can ship the pilot to 40 customers if legal signs this week.\n",
            "POINTS:\n- The pilot is limited to 40 customers (rollout-plan.md).\n",
            "SOURCES: rollout-plan.md, not-a-real-file.md\n",
        ]
    )
    pipeline, llm = make_pipeline(retriever=retriever, llm=llm)
    pipeline.start_session()
    events = pipeline.handle_text(
        "Them",
        "Can we ship the pilot to 40 customers by November 12?",
        now=0,
    )
    done = next(event for event in events if event.type == "suggestion_done")
    assert done.data["sources"] == [{"doc": "rollout-plan.md"}]
    assert pipeline.questions[0]["sources"] == [{"doc": "rollout-plan.md"}]
    assert "not-a-real-file.md" not in str(done.data["sources"])
    assert "rollout-plan.md" not in done.data["answer"]
    assert "rollout-plan.md" not in " ".join(done.data["points"])
    assert "Source:" not in done.data["suggestion"]
    user = llm.calls[0][1]["content"]
    assert "[rollout-plan.md]" in user
    assert "The pilot is limited to 40 customers" in user
    assert "kitchen.md" not in user
    assert str(docs) not in user
    assert "xai-" not in user


def test_disabled_retrieval_does_not_cite(tmp_path: Path):
    docs = tmp_path / "notes"
    docs.mkdir()
    (docs / "rollout-plan.md").write_text("Pilot of 40 customers.\n", encoding="utf-8")
    pipeline, _llm = make_pipeline(retriever=LocalRetriever(docs, enabled=False))
    pipeline.start_session()
    events = pipeline.handle_text("Them", "Can we ship the pilot to 40 customers?", now=0)
    done = next(event for event in events if event.type == "suggestion_done")
    assert done.data["sources"] == []


def test_missing_api_key_keeps_the_question_and_hides_the_key():
    class NoKey:
        def stream_suggestion(self, messages):
            raise MissingApiKeyError("Set the XAI_API_KEY environment variable.")
            yield  # pragma: no cover

    pipeline, _llm = make_pipeline(llm=NoKey())
    pipeline.start_session()
    events = pipeline.handle_text("Them", "What is the budget for this quarter?", now=0)
    assert any(event.type == "suggestion_start" for event in events)
    error = next(event for event in events if event.type == "error")
    assert "XAI_API_KEY" in error.data["message"]
    assert "bearer" not in error.data["message"].lower()
    assert pipeline.questions
    assert pipeline.questions[0]["done"] is False


def test_llm_failure_does_not_raise():
    class Boom:
        def stream_suggestion(self, messages):
            raise RuntimeError("xai-SECRETVALUE should not surface")
            yield  # pragma: no cover

    pipeline, _llm = make_pipeline(llm=Boom())
    pipeline.start_session()
    events = pipeline.handle_text("Them", "What is the budget for this quarter?", now=0)
    error = next(event for event in events if event.type == "error")
    assert "SECRETVALUE" not in error.data["message"]
    assert "Audio stayed on this machine" in error.data["message"]


def test_bad_speaker_is_rejected():
    pipeline, _llm = make_pipeline()
    pipeline.start_session()
    with pytest.raises(ValueError):
        pipeline.handle_text("Bob", "Can we ship the pilot?", now=0)


def test_a_decision_statement_does_not_open_a_card_or_call_the_model():
    pipeline, llm = make_pipeline()
    pipeline.start_session()
    events = pipeline.handle_text(
        "Them", "Then the decision is phased rollout, not a big bang.", now=0
    )
    assert pipeline.questions == []
    assert llm.calls == []
    assert not any(event.type in {"insight", "suggestion_start", "suggestion_done"} for event in events)
    assert any(event.type == "transcript" for event in events)


def test_short_gaps_do_not_emit_single_word_lines():
    """Speech with pauses under the silence window is one utterance, not one word per blip."""

    class LengthAware:
        def __init__(self) -> None:
            self.calls = []

        def transcribe_audio(self, audio, initial_prompt=None):
            self.calls.append(len(audio))
            if len(audio) < 8000:
                return "Can"
            return "Can we ship the pilot?"

    spy = LengthAware()
    pipeline, llm = make_pipeline(transcriber=spy)
    pipeline.start_session()
    pcm = _tone(0.45) + _silence(0.2) + _tone(0.45) + _silence(0.8)
    events = _feed(pipeline, pcm, now=0)
    finals = [
        event.data["text"]
        for event in events
        if event.type == "transcript" and not event.data.get("partial") and not event.data.get("drop")
    ]
    assert finals == ["Can we ship the pilot?"]
    assert len(spy.calls) == 1
    assert all(len(text.split()) > 1 for text in finals)
    assert len(llm.calls) == 1


def test_silence_longer_than_the_window_is_two_utterances():
    seen = []

    class Spy:
        def transcribe_audio(self, audio, initial_prompt=None):
            seen.append(len(audio))
            return "Thanks everyone for coming along."

    pipeline, _llm = make_pipeline(transcriber=Spy())
    pipeline.start_session()
    events = _feed(pipeline, _tone(0.4) + _silence(0.8), now=0)
    events.extend(_feed(pipeline, _tone(0.4) + _silence(0.8), now=5))
    finals = [
        event
        for event in events
        if event.type == "transcript" and not event.data.get("partial") and not event.data.get("drop")
    ]
    assert len(finals) == 2
    assert len(seen) == 2


def test_one_word_fragment_folds_into_the_previous_line_and_does_not_trigger(tmp_path: Path):
    store = TranscriptStore(True, tmp_path)
    pipeline, llm = make_pipeline(store=store, merge_gap_s=3)
    pipeline.start_session()
    pipeline.handle_text("Them", "Can we ship the pilot?", now=0)
    assert len(llm.calls) == 1
    pipeline.handle_text("Them", "today", now=2)
    assert len(pipeline.transcript) == 1
    assert pipeline.transcript[0].text == "Can we ship the pilot? today"
    assert len(llm.calls) == 1
    saved = list(tmp_path.glob("*.jsonl"))
    assert len(saved) == 1
    rows = [line for line in saved[0].read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    assert "today" in rows[0]
    assert rows[0].count("Can we ship") == 1


def test_standalone_short_question_stays_a_transcript_line_but_does_not_open_a_card():
    """A one-word question is still its own line. It is too short to brief."""
    pipeline, llm = make_pipeline(merge_gap_s=3)
    pipeline.start_session()
    events = pipeline.handle_text("Them", "Why?", now=0)
    assert len(pipeline.transcript) == 1
    assert pipeline.transcript[0].text == "Why?"
    assert events[0].data["partial"] is False
    assert llm.calls == []
    assert pipeline.questions == []


def test_blip_shorter_than_min_speech_is_not_a_line():
    calls = []

    class Spy:
        def transcribe_audio(self, audio, initial_prompt=None):
            calls.append(audio)
            return "Can"

    pipeline, _llm = make_pipeline(transcriber=Spy())
    pipeline.start_session()
    events = _feed(pipeline, _tone(0.1) + _silence(0.8), now=0)
    assert calls == []
    assert pipeline.transcript == []
    assert not any(event.type == "transcript" and not event.data.get("drop") for event in events)


def test_cuda_fallback_updates_the_status_event():
    class Flip:
        def __init__(self) -> None:
            self.active_model = "small.en"
            self.active_device = "cuda"

        def transcribe_audio(self, audio, initial_prompt=None):
            self.active_device = "cpu"
            self.active_model = "small.en"
            return "Can we ship the pilot?"

    flip = Flip()
    pipeline, _llm = make_pipeline(transcriber=flip)
    pipeline.start_session()
    events = _feed(pipeline, _tone(0.4) + _silence(0.8), now=0)
    state = next(event for event in events if event.type == "state")
    assert state.data["stt_device"] == "cpu"
    assert state.data["stt_model"] == "small.en"
    assert pipeline.snapshot()["stt_device"] == "cpu"


def test_loopback_stereo_is_downmixed_before_whisper():
    seen = []

    class Spy:
        def transcribe_audio(self, audio, initial_prompt=None):
            seen.append(np.array(audio, copy=True))
            return "Thanks everyone for coming along."

    pipeline, _llm = make_pipeline(transcriber=Spy())
    pipeline.start_session()
    pcm = _tone(0.4, rate=48000, amp=0.5, channels=2) + _silence(0.8, rate=48000, channels=2)
    _feed(pipeline, pcm, rate=48000, channels=2, now=0)
    assert seen
    audio = seen[0]
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    # 0.4 s of speech plus a short tail, at 16 kHz. Not 48 kHz and not stereo.
    assert 5000 < len(audio) < 12000
    peak = float(np.max(np.abs(audio)))
    assert peak <= 1.0
    assert 0.25 < peak < 0.85


def test_me_questions_do_not_call_the_model_by_default():
    pipeline, llm = make_pipeline()
    pipeline.start_session()
    events = pipeline.handle_text(
        "Me", "Can we ship the pilot to 40 customers?", now=0
    )
    assert llm.calls == []
    assert pipeline.questions == []
    assert not any(event.type == "suggestion_start" for event in events)


def test_fragments_do_not_call_the_model():
    pipeline, llm = make_pipeline()
    pipeline.start_session()
    pipeline.handle_text("Them", "Is...", now=0)
    pipeline.handle_text("Them", "Passion, on the other hand, is...", now=3)
    assert llm.calls == []
    assert pipeline.questions == []


def test_help_with_my_questions_reframes_the_prompt():
    pipeline, llm = make_pipeline(
        triggers=TriggerDetector(help_with_my_questions=True, debounce_s=8, min_gap_s=2)
    )
    pipeline.start_session()
    pipeline.handle_text("Me", "Can we ship the pilot to 40 customers?", now=0)
    assert llm.calls
    assert pipeline.questions[0]["speaker"] == "Me"
    assert "Mode: help_own" in llm.calls[0][1]["content"]


def test_prompt_includes_previous_utterances_as_context():
    pipeline, llm = make_pipeline()
    pipeline.start_session()
    pipeline.handle_text("Them", "We already walked the home network design.", now=0)
    pipeline.handle_text("Me", "Legal still has the data processing agreement.", now=3)
    pipeline.handle_text("Them", "Can we ship the pilot to 40 customers?", now=10)
    assert len(llm.calls) == 1
    user = llm.calls[0][1]["content"]
    assert "Immediate context" in user
    assert "home network design" in user
    assert "data processing agreement" in user


def test_question_back_is_replaced_with_a_statement():
    class AskBack:
        def stream_suggestion(self, messages):
            yield (
                "ANSWER: Is there anything specific about your home network?\n"
                "POINTS:\n"
                "- Hashing is the control the security playbook recommends.\n"
                "SOURCES:\n"
            )

    pipeline, _llm = make_pipeline(llm=AskBack())
    pipeline.start_session()
    pipeline.handle_text("Them", "Can we ship the pilot to 40 customers?", now=0)
    card = pipeline.questions[0]
    assert card["answer"] == ""
    assert "?" not in card["suggestion"]
    assert "?" not in " ".join(card["points"])
    assert "Hashing is the control" in " ".join(card["points"])
    assert "Is there anything specific" not in card["suggestion"]
    assert "Is there anything specific" not in " ".join(card["points"])


def test_top_k_chunks_are_named_in_the_prompt(tmp_path: Path):
    docs = tmp_path / "notes"
    docs.mkdir()
    for name in ("alpha.md", "beta.md", "gamma.md"):
        (docs / name).write_text(
            "The pilot ships to 40 customers in November. "
            f"Unique marker {name} belongs in the retrieved chunk.\n",
            encoding="utf-8",
        )
    pipeline, llm = make_pipeline(retriever=LocalRetriever(docs, enabled=True, top_k=2))
    pipeline.start_session()
    pipeline.handle_text(
        "Them",
        "Can we ship the pilot to 40 customers in November?",
        now=0,
    )
    user = llm.calls[0][1]["content"]
    present = [name for name in ("alpha.md", "beta.md", "gamma.md") if f"[{name}]" in user]
    assert len(present) == 2
    assert "Retrieved files:" in user
    assert "Unique marker" in user


def _drain_bridge(bridge, timeout: float = 2.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if bridge._chunks.empty():
            time.sleep(0.15)
            return
        time.sleep(0.01)
    raise AssertionError("audio bridge did not drain")


def test_pause_drops_audio_before_stt_and_cancels_the_stream():
    calls = []

    class Spy:
        def transcribe_audio(self, audio, initial_prompt=None):
            calls.append(1)
            return "Thanks everyone for coming along today."

    class Blocking:
        def __init__(self) -> None:
            self.calls = 0
            self.started = threading.Event()
            self.release = threading.Event()
            self.closed = threading.Event()
            self.waiting = False

        def stream_suggestion(self, messages):
            self.calls += 1
            if self.calls == 1:
                self.waiting = True
                self.started.set()
                self.release.wait(timeout=3)
                self.waiting = False
                if self.closed.is_set():
                    return
                yield "ANSWER: Yes we can ship it this week."
                return
            yield "ANSWER: The budget stays where we left it."

        def close_stream(self) -> None:
            # The pause that drops audio runs before any stream exists.
            if not self.waiting:
                return
            self.closed.set()
            self.release.set()

    llm = Blocking()
    pipeline, _llm = make_pipeline(transcriber=Spy(), llm=llm)
    pipeline.start_session()
    pipeline.set_paused(True)
    assert _feed(pipeline, _tone(0.4) + _silence(0.8), now=0) == []
    assert calls == []
    pipeline.set_paused(False)
    box: dict = {}

    def run() -> None:
        box["events"] = pipeline.handle_text(
            "Them", "Can we ship the pilot to those customers?", now=1
        )

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert llm.started.wait(2)
    paused = pipeline.set_paused(True)
    thread.join(3)
    assert not thread.is_alive()
    assert llm.closed.is_set()
    assert paused.data["paused"] is True
    events = box["events"]
    assert any(item.type == "transcript" for item in events)
    assert not any(item.type == "suggestion_token" for item in events)
    done = [item for item in events if item.type == "suggestion_done"]
    assert done and done[-1].data.get("cancelled") is True
    assert pipeline.questions[0]["answer"] == ""
    assert _feed(pipeline, _tone(0.4) + _silence(0.8), now=2) == []
    assert calls == []
    pipeline.set_paused(False)
    _feed(pipeline, _tone(0.4) + _silence(0.8), now=3)
    assert calls
    assert pipeline.snapshot()["paused"] is False


def test_mute_bridge_drops_mic_frames_and_keeps_them():
    class Spy:
        def __init__(self) -> None:
            self.calls = []

        def transcribe_audio(self, audio, initial_prompt=None):
            self.calls.append(1)
            return "Thanks everyone for coming along today."

    spy = Spy()
    pipeline, _llm = make_pipeline(transcriber=spy)
    pipeline.start_session()
    pipeline.set_muted(True)
    bridge = AudioBridge(pipeline, EventBus(), object())
    pcm = _tone(0.4) + _silence(0.8)
    try:
        bridge._enqueue(AudioChunk("Me", pcm, 16000))
        _drain_bridge(bridge)
        assert spy.calls == []
        bridge._enqueue(AudioChunk("Them", pcm, 16000))
        _drain_bridge(bridge)
        assert spy.calls
        pipeline.set_paused(True)
        before = len(spy.calls)
        bridge._enqueue(AudioChunk("Them", pcm, 16000))
        _drain_bridge(bridge)
        assert len(spy.calls) == before
    finally:
        bridge.close()


def test_questions_from_switches_without_a_restart():
    pipeline, llm = make_pipeline()
    pipeline.start_session()
    assert pipeline.questions_from == "them"
    pipeline.handle_text("Me", "Can we ship the pilot to those customers?", now=0)
    assert llm.calls == []
    event = pipeline.set_questions_from("me")
    assert event.type == "state"
    assert event.data["questions_from"] == "me"
    pipeline.handle_text("Them", "Can we ship the pilot to those customers?", now=1)
    assert llm.calls == []
    pipeline.handle_text("Me", "Can we ship the pilot to those customers?", now=2)
    assert llm.calls
    pipeline.clear()
    assert pipeline.questions_from == "me"
    with pytest.raises(ValueError):
        pipeline.set_questions_from("all")


def test_recent_transcript_is_in_the_next_prompt():
    prompts = []

    class Spy:
        def transcribe_audio(self, audio, initial_prompt=None):
            prompts.append(initial_prompt or "")
            return "Thanks everyone for coming along today."

    pipeline, _llm = make_pipeline(transcriber=Spy(), vocabulary=("NIST", "LLM"))
    pipeline.start_session()
    pipeline.handle_text("Me", "We should mention NIST later.", now=0)
    _feed(pipeline, _tone(0.4) + _silence(0.8), speaker="Them", now=4)
    assert prompts
    assert "NIST" in prompts[-1]
    assert "LLM" in prompts[-1]
    assert "mention NIST" in prompts[-1]
