"""Orchestrate transcript, trigger, retrieval, and streaming suggestions.

Audio never lands on disk. Transcript lines are written only when
`save_transcripts` is on. The LLM sees text, not PCM.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from meeting_copilot.audio import PcmStream
from meeting_copilot.config import DEFAULT_VOCABULARY
from meeting_copilot.llm import MissingApiKeyError, build_messages, parse_briefing
from meeting_copilot.retrieval import LocalRetriever
from meeting_copilot.segment import SAMPLE_RATE, DetectorFactory, UtteranceSegmenter
from meeting_copilot.stt import build_initial_prompt
from meeting_copilot.trigger import TriggerDetector

_WORD = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")

SPEAKERS = ("Me", "Them")
Emit = Callable[["Event"], None]


@dataclass(frozen=True)
class Event:
    type: str
    data: dict


@dataclass
class Utterance:
    id: str
    speaker: str
    text: str
    t: float
    partial: bool = False

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "speaker": self.speaker,
            "text": self.text,
            "t": round(self.t, 3),
            "partial": self.partial,
        }


@dataclass
class TranscriptStore:
    """Append-only JSONL of final transcript lines. Off unless enabled."""

    enabled: bool
    directory: Path | None
    _path: Path | None = field(default=None, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def append(self, utterance: Utterance) -> None:
        if not self.enabled or utterance.partial:
            return
        if self.directory is None:
            return
        with self._lock:
            if self._path is None:
                self.directory.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d-%H%M%S")
                self._path = self.directory / f"session-{stamp}.jsonl"
            row = {
                "speaker": utterance.speaker,
                "text": utterance.text,
                "t": utterance.t,
            }
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def replace_last(self, utterance: Utterance) -> None:
        """Rewrite the last saved row after a one-word fragment is folded in."""
        if not self.enabled or utterance.partial:
            return
        with self._lock:
            if self._path is None or not self._path.is_file():
                return
            text = self._path.read_text(encoding="utf-8")
            lines = [line for line in text.splitlines() if line.strip()]
            row = {
                "speaker": utterance.speaker,
                "text": utterance.text,
                "t": utterance.t,
            }
            encoded = json.dumps(row, ensure_ascii=False)
            if not lines:
                lines = [encoded]
            else:
                lines[-1] = encoded
            self._path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    @property
    def path(self) -> Path | None:
        return self._path


class Pipeline:
    def __init__(
        self,
        *,
        model: str,
        transcriber,
        llm,
        retriever: LocalRetriever | None = None,
        triggers: TriggerDetector | None = None,
        store: TranscriptStore | None = None,
        clock: Callable[[], float] | None = None,
        wall_clock: Callable[[], float] | None = None,
        max_utterance_words: int = 80,
        silence_ms: int = 700,
        max_utterance_s: float = 12.0,
        merge_gap_s: float = 3.0,
        vocabulary: tuple[str, ...] | None = None,
        vad_backend: str = "auto",
        silence_rms: float = 250.0,
    ) -> None:
        self.model = model
        self.transcriber = transcriber
        self.llm = llm
        self.retriever = retriever
        self.triggers = triggers or TriggerDetector()
        self.store = store or TranscriptStore(False, None)
        self.clock = clock or time.monotonic
        self.wall_clock = wall_clock or time.time
        self.max_utterance_words = max_utterance_words
        self.silence_ms = int(silence_ms)
        self.max_utterance_s = float(max_utterance_s)
        self.merge_gap_s = float(merge_gap_s)
        self.vocabulary = tuple(DEFAULT_VOCABULARY if vocabulary is None else vocabulary)
        self.session_active = False
        self.paused = False
        self.muted = False
        self.transcript: list[Utterance] = []
        self.questions: list[dict] = []
        self._buf: dict[str, str] = {}
        self._open_id: dict[str, str] = {}
        self._last_final_mono: dict[str, float] = {}
        self._segmenters: dict[str, UtteranceSegmenter] = {}
        self._streams: dict[str, PcmStream] = {}
        self._vad_factory = DetectorFactory(vad_backend, silence_rms / 32768.0)
        self._stt_dirty = False
        self._seq = 0
        # Monotonic event revision. Clear does not rewind it. The panel
        # ignores a snapshot older than an event it has already applied.
        self._rev = 0
        self._suggest_gen = 0
        self._session_wall0 = 0.0
        # Re-entrant: audio handling transcribes then commits text.
        # One model, so Me and Them run one at a time. The lock is released
        # while a suggestion streams so pause and clear can run.
        self._lock = threading.RLock()

    def start_session(self) -> Event:
        with self._lock:
            if self.session_active:
                return self.state_event()
            self._reset_memory()
            self.session_active = True
            self.paused = False
            self.muted = False
            self._session_wall0 = self.wall_clock()
            return self.state_event()

    def end_session(self) -> Event:
        with self._lock:
            if self.session_active:
                moment = self.clock()
                for speaker in SPEAKERS:
                    self._flush_open(speaker, moment, emit=None)
            self.session_active = False
            self.paused = False
            self.muted = False
            self._buf.clear()
            self._open_id.clear()
            self._segmenters.clear()
            self._streams.clear()
            return self.state_event()

    def set_paused(self, paused: bool) -> Event:
        with self._lock:
            paused = bool(paused)
            if paused and not self.paused:
                # Drop the utterance that was open and abort Grok. Resume
                # starts a fresh segment instead of transcribing the tail.
                self._cancel_suggestions()
                for segmenter in self._segmenters.values():
                    segmenter.reset()
                self._buf.clear()
                self._open_id.clear()
            self.paused = paused
            return self.state_event()

    def set_muted(self, muted: bool) -> Event:
        with self._lock:
            self.muted = bool(muted)
            return self.state_event()

    def set_questions_from(self, value: str) -> Event:
        """Switch whose questions open a card. No process restart."""
        cleaned = str(value or "").strip().lower()
        if cleaned not in {"them", "me", "both"}:
            raise ValueError("questions_from must be them, me, or both")
        with self._lock:
            self.triggers.questions_from = cleaned
            return self.state_event()

    @property
    def questions_from(self) -> str:
        return self.triggers.questions_from

    def clear(self) -> Event:
        """Empty the visible board. Keep listening, triggers, and the id counter."""
        with self._lock:
            self._cancel_suggestions()
            self.transcript.clear()
            self.questions.clear()
            self._buf.clear()
            self._open_id.clear()
            self._last_final_mono.clear()
            # Drop the open utterance, but keep the segmenters. Destroying
            # them is what made the next sentence look like capture had died.
            for segmenter in self._segmenters.values():
                segmenter.reset()
            return self._event("cleared", self._status())

    def _reset_memory(self) -> None:
        self.transcript.clear()
        self.questions.clear()
        self._buf.clear()
        self._open_id.clear()
        self._last_final_mono.clear()
        self._segmenters.clear()
        self._streams.clear()
        self._stt_dirty = False
        self.triggers.reset()

    def _stt_model(self) -> str:
        transcriber = self.transcriber
        if transcriber is None:
            return ""
        return str(getattr(transcriber, "active_model", "") or getattr(transcriber, "model_size", "") or "")

    def _stt_device(self) -> str:
        transcriber = self.transcriber
        if transcriber is None:
            return ""
        return str(getattr(transcriber, "active_device", "") or getattr(transcriber, "device", "") or "")

    def _status(self) -> dict:
        return {
            "session_active": self.session_active,
            "paused": self.paused,
            "muted": self.muted,
            "questions_from": self.questions_from,
            "model": self.model,
            "stt_model": self._stt_model(),
            "stt_device": self._stt_device(),
            "merge_gap_s": self.merge_gap_s,
        }

    def state_event(self) -> Event:
        return self._event("state", self._status())

    def _event(self, kind: str, data: dict) -> Event:
        """Stamp a monotonic revision. Caller holds ``self._lock``."""
        self._rev += 1
        payload = dict(data)
        payload["rev"] = self._rev
        return Event(kind, payload)

    def _cancel_suggestions(self) -> None:
        """Stop token loops and unblock a socket read. Caller holds the lock."""
        self._suggest_gen += 1
        closer = getattr(self.llm, "close_stream", None)
        if callable(closer):
            try:
                closer()
            except Exception:
                return

    def snapshot(self) -> dict:
        with self._lock:
            return self._snapshot_unlocked()

    def _snapshot_unlocked(self) -> dict:
        partials = []
        for speaker, text in self._buf.items():
            if not text:
                continue
            partials.append(
                {
                    "id": self._open_id.get(speaker, ""),
                    "speaker": speaker,
                    "text": text,
                    "partial": True,
                    "t": self._elapsed(),
                }
            )
        snap = self._status()
        snap["rev"] = self._rev
        snap["transcript"] = [item.as_dict() for item in self.transcript]
        snap["partials"] = partials
        snap["questions"] = [dict(item) for item in self.questions]
        return snap

    def handle_audio(
        self,
        speaker: str,
        pcm: bytes,
        sample_rate: int,
        *,
        silent: bool = False,
        channels: int = 1,
        sample_width: int = 2,
        now: float | None = None,
        emit: Emit | None = None,
    ) -> list[Event]:
        with self._lock:
            self._check_speaker(speaker)
            if not self.session_active:
                return []
            # Paused drops every frame before VAD and Whisper. Muted drops
            # only the microphone; meeting audio still transcribes.
            if self.paused:
                return []
            if self.muted and speaker == "Me":
                return []
            moment = self.clock() if now is None else now
            if not pcm and not silent:
                return []
            if not pcm and silent:
                audio = np.zeros(int(SAMPLE_RATE * self.silence_ms / 1000), dtype=np.float32)
            else:
                audio = self._pcm_stream(speaker).convert(
                    pcm, sample_rate, channels, sample_width
                )
            events: list[Event] = []
            for piece in self._segmenter_for(speaker).feed(audio):
                events.extend(self._apply_piece(speaker, piece, moment, emit))
            return events

    def handle_text(
        self,
        speaker: str,
        text: str,
        *,
        now: float | None = None,
        emit: Emit | None = None,
    ) -> list[Event]:
        """Commit one finished utterance. Partials are not accepted on this path."""
        with self._lock:
            self._check_speaker(speaker)
            if not self.session_active:
                return []
            moment = self.clock() if now is None else now
            return self._commit_final(speaker, text, moment, emit)

    def _segmenter_for(self, speaker: str) -> UtteranceSegmenter:
        segmenter = self._segmenters.get(speaker)
        if segmenter is None:
            segmenter = UtteranceSegmenter(
                self._vad_factory(),
                silence_ms=self.silence_ms,
                max_utterance_s=self.max_utterance_s,
            )
            self._segmenters[speaker] = segmenter
        return segmenter

    def _pcm_stream(self, speaker: str) -> PcmStream:
        stream = self._streams.get(speaker)
        if stream is None:
            stream = PcmStream()
            self._streams[speaker] = stream
        return stream

    def _apply_piece(self, speaker: str, piece, moment: float, emit: Emit | None) -> list[Event]:
        if piece.kind == "start":
            return self._open_partial(speaker, emit)
        if piece.kind == "cancel":
            return self._drop_partial(speaker, emit)
        if piece.kind == "utterance" and piece.audio is not None and piece.audio.size:
            text = self._transcribe(piece.audio)
            return self._commit_final(speaker, text, moment, emit)
        return []

    def _flush_open(self, speaker: str, moment: float, emit: Emit | None) -> list[Event]:
        segmenter = self._segmenters.get(speaker)
        audio = segmenter.flush() if segmenter is not None else None
        if audio is None or getattr(audio, "size", 0) == 0:
            return self._drop_partial(speaker, emit)
        return self._commit_final(speaker, self._transcribe(audio), moment, emit)

    def _open_partial(self, speaker: str, emit: Emit | None) -> list[Event]:
        if self._buf.get(speaker):
            return []
        utterance = Utterance(
            id=self._open_id.setdefault(speaker, self._next_id()),
            speaker=speaker,
            text="…",
            t=self._elapsed(),
            partial=True,
        )
        self._buf[speaker] = utterance.text
        return _push([self._event("transcript", utterance.as_dict())], emit)

    def _drop_partial(self, speaker: str, emit: Emit | None) -> list[Event]:
        self._buf.pop(speaker, None)
        open_id = self._open_id.pop(speaker, None)
        if not open_id:
            return []
        return _push([self._dropped(open_id, speaker)], emit)

    def _transcribe(self, audio: np.ndarray) -> str:
        transcriber = self.transcriber
        if transcriber is None or audio.size == 0:
            return ""
        before = (self._stt_model(), self._stt_device())
        recent = [item.text for item in self.transcript[-3:]]
        prompt = build_initial_prompt(recent, self.vocabulary) or None
        if hasattr(transcriber, "transcribe_audio"):
            text = transcriber.transcribe_audio(audio, initial_prompt=prompt) or ""
        else:
            from meeting_copilot.audio import float32_to_pcm16

            text = transcriber.transcribe_pcm(float32_to_pcm16(audio), SAMPLE_RATE) or ""
        after = (self._stt_model(), self._stt_device())
        if after != before and any(after):
            self._stt_dirty = True
        return " ".join(str(text).split())

    def _commit_final(
        self,
        speaker: str,
        text: str,
        moment: float,
        emit: Emit | None,
    ) -> list[Event]:
        cleaned = " ".join((text or "").split())
        open_id = self._open_id.pop(speaker, None)
        self._buf.pop(speaker, None)
        if not cleaned:
            if open_id:
                return _push([self._dropped(open_id, speaker)], emit)
            return []
        if _one_word_fragment(cleaned):
            prev = self._recent_same_speaker(speaker, moment)
            if prev is not None:
                prev.text = f"{prev.text} {cleaned}".strip()
                self.store.replace_last(prev)
                events = []
                if open_id and open_id != prev.id:
                    events.append(self._dropped(open_id, speaker))
                events.append(self._event("transcript", prev.as_dict()))
                if self._stt_dirty:
                    self._stt_dirty = False
                    events.append(self.state_event())
                # A fragment is not a new utterance, so it does not trigger.
                return _push(events, emit)
        utterance = Utterance(
            id=open_id or self._next_id(),
            speaker=speaker,
            text=cleaned,
            t=self._elapsed(),
            partial=False,
        )
        self.transcript.append(utterance)
        self._last_final_mono[speaker] = moment
        self.store.append(utterance)
        events = [self._event("transcript", utterance.as_dict())]
        if self._stt_dirty:
            self._stt_dirty = False
            events.append(self.state_event())
        _push(events, emit)
        if self.paused:
            return events
        hit = self.triggers.evaluate(cleaned, now=moment, speaker=speaker)
        if not hit.fired:
            return events
        events.extend(self._suggest(utterance, hit, emit))
        return events

    def _recent_same_speaker(self, speaker: str, moment: float) -> Utterance | None:
        if not self.transcript:
            return None
        prev = self.transcript[-1]
        if prev.speaker != speaker or prev.partial:
            return None
        last = self._last_final_mono.get(speaker)
        if last is None or moment - last > self.merge_gap_s:
            return None
        return prev

    def _dropped(self, open_id: str, speaker: str) -> Event:
        return self._event(
            "transcript",
            {
                "id": open_id,
                "speaker": speaker,
                "text": "",
                "t": round(self._elapsed(), 3),
                "partial": False,
                "drop": True,
            },
        )

    def _card_live(self, card_id: str) -> bool:
        return any(item.get("id") == card_id for item in self.questions)

    def _suggest(self, utterance: Utterance, hit, emit: Emit | None) -> list[Event]:
        categories = hit.categories
        # Statements (decision, number, commitment) used to open an insight
        # card. The panel no longer has that section, so only a question
        # calls the model. Answer generation itself is unchanged.
        if "question" not in categories:
            return []

        card_id = self._next_id()
        events: list[Event] = []
        question = {
            "id": card_id,
            "speaker": utterance.speaker,
            "text": utterance.text,
            "categories": list(categories),
            "suggestion": "",
            "answer": "",
            "points": [],
            "sources": [],
            "done": False,
        }
        self.questions.append(question)
        events.append(
            self._event(
                "suggestion_start",
                {
                    "id": card_id,
                    "speaker": utterance.speaker,
                    "text": utterance.text,
                    "categories": list(categories),
                },
            )
        )
        _push(events, emit)

        excerpts = []
        if self.retriever is not None:
            excerpts = self.retriever.search(utterance.text)
        # File names stay in the prompt so the notes can ground the bullets.
        # The model is told not to mention them, and the parser strips any that leak.
        retrieved = [{"doc": item.source, "snippet": item.snippet} for item in excerpts]
        allowed_docs = [item["doc"] for item in retrieved]
        history = [{"speaker": item.speaker, "text": item.text} for item in self.transcript]
        context = [{"speaker": speaker, "text": text} for speaker, text in hit.context]
        mode = hit.prompt_mode or "reply"
        messages = build_messages(
            history,
            speaker=utterance.speaker,
            text=utterance.text,
            categories=categories,
            excerpts=retrieved,
            context=context,
            mode=mode,
        )
        target = "question"
        tokens: list[str] = []
        gen = self._suggest_gen
        cancelled = False
        failed: Event | None = None
        # Let pause, mute, and clear take the lock while tokens arrive.
        self._lock.release()
        try:
            try:
                for token in self.llm.stream_suggestion(messages):
                    token_event = None
                    with self._lock:
                        if gen != self._suggest_gen or self.paused or not self._card_live(card_id):
                            cancelled = True
                            break
                        token_event = self._event(
                            "suggestion_token",
                            {"id": card_id, "token": token, "target": target},
                        )
                        events.append(token_event)
                    tokens.append(token)
                    if emit and token_event is not None:
                        emit(token_event)
            except MissingApiKeyError:
                with self._lock:
                    if gen != self._suggest_gen or not self._card_live(card_id):
                        cancelled = True
                    else:
                        failed = self._event(
                            "error",
                            {
                                "id": card_id,
                                "message": (
                                    "Set the XAI_API_KEY environment variable to draft suggestions. "
                                    "The key is never read from the config file."
                                ),
                            },
                        )
                        events.append(failed)
            except Exception:
                with self._lock:
                    if gen != self._suggest_gen or self.paused or not self._card_live(card_id):
                        cancelled = True
                    else:
                        failed = self._event(
                            "error",
                            {
                                "id": card_id,
                                "message": (
                                    "Suggestion failed. Check the network and XAI_API_KEY. "
                                    "Audio stayed on this machine."
                                ),
                            },
                        )
                        events.append(failed)
        finally:
            self._lock.acquire()

        if failed is not None:
            if emit:
                emit(failed)
            return events
        if not self._card_live(card_id):
            return events
        if (cancelled or gen != self._suggest_gen or self.paused) and not tokens:
            # The stream was cancelled before any text arrived. Mark the card
            # finished so the panel does not sit on "Drafting…" forever.
            for item in self.questions:
                if item.get("id") == card_id:
                    item["done"] = True
                    item["cancelled"] = True
                    break
            done = self._event(
                "suggestion_done",
                {
                    "id": card_id,
                    "suggestion": "",
                    "answer": "",
                    "points": [],
                    "sources": [],
                    "target": target,
                    "cancelled": True,
                },
            )
            events.append(done)
            if emit:
                emit(done)
            return events

        raw = "".join(tokens).strip()
        parsed = parse_briefing(raw, allowed_docs, mode=mode)
        cited = [{"doc": name} for name in parsed.sources]
        question = next(item for item in self.questions if item.get("id") == card_id)
        # Bullets are the whole card. `answer` stays empty so nothing
        # renders a second paragraph beside the list.
        bullets = list(parsed.points)
        question["answer"] = ""
        question["points"] = bullets
        question["suggestion"] = "\n".join(f"- {point}" for point in bullets)
        question["sources"] = cited
        question["done"] = True
        done = self._event(
            "suggestion_done",
            {
                "id": card_id,
                "suggestion": question["suggestion"],
                "answer": "",
                "points": list(parsed.points),
                "sources": cited,
                "target": target,
            },
        )
        events.append(done)
        if emit:
            emit(done)
        return events

    def _elapsed(self) -> float:
        if not self._session_wall0:
            return 0.0
        return max(0.0, self.wall_clock() - self._session_wall0)

    def _next_id(self) -> str:
        self._seq += 1
        return str(self._seq)

    @staticmethod
    def _check_speaker(speaker: str) -> None:
        if speaker not in SPEAKERS:
            raise ValueError(f"speaker must be Me or Them, not {speaker!r}")


def _one_word_fragment(text: str) -> bool:
    """True for a bare token. "Why?" and "Yes." are whole utterances."""
    words = _WORD.findall(text)
    if len(words) != 1:
        return False
    return text[-1] not in ".?!"


def _drop_event(open_id: str, speaker: str, elapsed: float) -> Event:
    return Event(
        "transcript",
        {
            "id": open_id,
            "speaker": speaker,
            "text": "",
            "t": round(elapsed, 3),
            "partial": False,
            "drop": True,
        },
    )


def _push(events: list[Event], emit: Emit | None) -> list[Event]:
    if emit:
        for event in events:
            emit(event)
    return events
