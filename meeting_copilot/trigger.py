"""Cheap local trigger. No model call, no network.

Fires when an utterance is a real question, a decision, a number, or a
commitment. Questions default to Them only. Fragments (too short, an
ellipsis, or a trailing conjunction, preposition, or "is") do not fire.
A short hard gap plus a longer near-duplicate debounce keep repeats down.
The previous utterance or two is attached so the prompt sees a whole question.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

# Order is stable so tests and the UI don't flicker between runs.
CATEGORY_ORDER = ("question", "decision", "number", "commitment")

# A real question: a wh-word at the start, auxiliary inversion at the start
# ("Can we", "Is there"), or a question mark. A comma plus "is" is not enough.
# That is what turned "Passion, on the other hand, is..." into a card.
_WH_START = re.compile(
    r"^(?:what|why|how|when|who|where|which|whose|whom)\b",
    re.IGNORECASE,
)
_AUX_INVERSION = re.compile(
    r"^(?:is|are|was|were|do|does|did|can|could|should|would|will|shall|"
    r"have|has|had|may|might|must|am)\s+"
    r"(?:there|it|this|that|he|she|they|we|you|i|not|"
    r"the|a|an|your|our|their|his|her|its|any|anyone|anything)\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"[A-Za-z0-9']+")
# Unfinished speech. Whisper often leaves the copula or a function word hanging,
# or trails off into "...".
_DANGLING = frozenset(
    """
    and or but so because if though although while
    to of for on in at with from by about into over after before as than
    a an the
    is are was were be am been being
    """.split()
)

_DECISION = re.compile(
    r"\b("
    r"let'?s\s+(?:go with|decide|lock|choose|proceed)|"
    r"we(?:'ll|\s+will)?\s+(?:go with|decide|choose|lock)|"
    r"(?:the\s+)?decision\s+is|"
    r"we\s+decided|decided\s+to|"
    r"sign(?:ed)?\s+off|"
    r"approved|approval|"
    r"going\s+with|go\s+with|"
    r"option\s+[a-d]\b|"
    r"locked\s+in|final\s+call|(?:the\s+)?call\s+is|"
    r"not\s+the\s+big\s+bang|phased\s+rollout"
    r")\b",
    re.IGNORECASE,
)

# Significant figures only. A lone "2" in "2 thoughts" is not a trigger.
_NUMBER = re.compile(
    r"(?:"
    r"[$€£]\s?\d[\d,]*(?:\.\d+)?"
    r"|\b\d[\d,]*(?:\.\d+)?\s?%"
    r"|\b\d+(?:\.\d+)?\s?(?:k|m|bn|x|times|days?|weeks?|months?|hours?|"
    r"minutes?|customers?|users?|seats?|people|percent|usd|eur|gbp|dollars?|euros?)\b"
    r"|\b\d{1,2}:\d{2}\b"
    r"|\b\d{1,2}\s?(?:am|pm)\b"
    r"|\b(?:19|20)\d{2}\b"
    r"|\b\d{2,}(?:\.\d+)?\b"
    r"|\b\d+\.\d+\b"
    r"|\bQ[1-4]\b"
    r")",
    re.IGNORECASE,
)

# Action commitments, not "we'll see" / "i will be".
_COMMITMENT = re.compile(
    r"\b("
    r"i\s*'\s*ll\s+(?!see\b|be\b)[a-z]+|"
    r"i\s+will\s+(?!see\b|be\b)[a-z]+|"
    r"we\s*'\s*ll\s+(?!see\b|be\b)[a-z]+|"
    r"we\s+will\s+(?!see\b|be\b)[a-z]+|"
    r"(?:i|we)\s+commit(?:\s+to)?|"
    r"commit\s+to|"
    r"action\s+items?|"
    r"let\s+me\s+(?:send|share|take|own|draft|email|update|follow)|"
    r"follow[\s-]?up|"
    r"by\s+(?:eod|eow|cob|close\s+of\s+business|tomorrow|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|next\s+week)|"
    r"promise|"
    r"on\s+me|"
    r"i(?:'ll|\s+will)\s+own|"
    r"deliver\s+by"
    r")\b",
    re.IGNORECASE,
)

_STOP = frozenset(
    "a an the to of and or for on in at is are was were be it we you they i".split()
)


@dataclass(frozen=True)
class TriggerHit:
    fired: bool
    categories: tuple[str, ...]
    text: str
    suppressed: bool = False
    reason: str = ""
    # Previous utterances as (speaker, text), oldest first. Not the current line.
    context: tuple[tuple[str, str], ...] = ()
    speaker: str = ""
    # reply: answer Them. help_own: the user asked it. insight: one line on a statement.
    prompt_mode: str = ""


def word_count(text: str) -> int:
    return len(_WORD.findall(text or ""))


def is_incomplete(text: str) -> bool:
    """Ellipsis, or a last word that cannot finish a sentence."""
    stripped = " ".join((text or "").split())
    if not stripped:
        return True
    if stripped.endswith("...") or stripped.endswith("…") or stripped.endswith(".."):
        return True
    words = _WORD.findall(stripped)
    if not words:
        return True
    return words[-1].lower() in _DANGLING


def detect_categories(text: str) -> tuple[str, ...]:
    """Return matching categories in stable order, or an empty tuple."""
    raw = " ".join((text or "").split())
    if not raw or not re.search(r"\w", raw):
        return ()
    found: list[str] = []
    # An unfinished line is not a question, even if it starts with "Is" or "Why".
    if is_question(raw):
        found.append("question")
    if _DECISION.search(raw):
        found.append("decision")
    if _NUMBER.search(raw):
        found.append("number")
    if _COMMITMENT.search(raw):
        found.append("commitment")
    return tuple(cat for cat in CATEGORY_ORDER if cat in found)


def is_question(raw: str) -> bool:
    """Wh-word at the start, auxiliary inversion at the start, or a '?'."""
    if is_incomplete(raw):
        return False
    if "?" in raw and re.search(r"\w", raw):
        return True
    head = raw.lstrip("\"'“”")
    if _WH_START.match(head):
        return True
    return bool(_AUX_INVERSION.match(head))


def normalize(text: str) -> str:
    lowered = text.lower()
    cleaned = re.sub(r"[^a-z0-9%$. ]+", " ", lowered)
    return " ".join(cleaned.split())


def near_duplicate(left: str, right: str) -> bool:
    """True when two utterances are the same thought, including a longer partial."""
    if not left or not right:
        return False
    if left == right:
        return True
    shorter, longer = (left, right) if len(left) <= len(right) else (right, left)
    if len(shorter) >= 12 and shorter in longer:
        return True
    tokens_l = {word for word in left.split() if word not in _STOP}
    tokens_r = {word for word in right.split() if word not in _STOP}
    if not tokens_l or not tokens_r:
        return False
    overlap = len(tokens_l & tokens_r) / len(tokens_l | tokens_r)
    return overlap >= 0.55


@dataclass
class TriggerDetector:
    """Stateful gate in front of the LLM."""

    debounce_s: float = 8.0
    min_gap_s: float = 2.0
    # them: only the other party opens a question card. both: Me can too.
    questions_from: str = "them"
    min_words: int = 5
    context_utterances: int = 2
    # Me questions become "help me answer what I just asked" instead of being ignored.
    help_with_my_questions: bool = False
    _last_fire_at: float | None = field(default=None, init=False)
    _last_norm: str = field(default="", init=False)
    _history: list[tuple[str, str]] = field(default_factory=list, init=False)

    def reset(self) -> None:
        self._last_fire_at = None
        self._last_norm = ""
        self._history.clear()

    def evaluate(
        self,
        text: str,
        now: float | None = None,
        speaker: str = "Them",
    ) -> TriggerHit:
        raw = " ".join((text or "").split())
        if now is None:
            now = time.monotonic()
        who = speaker if speaker in {"Me", "Them"} else "Them"
        if not raw:
            return TriggerHit(False, (), "", reason="empty", speaker=who)
        context = self._context()
        self._remember(who, raw)
        if is_incomplete(raw):
            return TriggerHit(
                False, (), raw, reason="incomplete", context=context, speaker=who
            )
        categories = detect_categories(raw)
        if "question" in categories and word_count(raw) < self.min_words:
            categories = tuple(cat for cat in categories if cat != "question")
            if not categories:
                return TriggerHit(
                    False, (), raw, reason="too_short", context=context, speaker=who
                )
        if not categories:
            return TriggerHit(
                False, (), raw, reason="no_match", context=context, speaker=who
            )
        prompt_mode = "insight"
        if "question" in categories:
            allowed, prompt_mode = self._question_mode(who)
            if not allowed:
                return TriggerHit(
                    False, (), raw, reason="speaker", context=context, speaker=who
                )
        elif who == "Me":
            # The user's own decisions and commitments are not cards.
            return TriggerHit(
                False, (), raw, reason="speaker", context=context, speaker=who
            )
        norm = normalize(raw)
        if self._last_fire_at is not None:
            elapsed = now - self._last_fire_at
            if elapsed < self.min_gap_s:
                return TriggerHit(
                    False,
                    categories,
                    raw,
                    suppressed=True,
                    reason="min_gap",
                    context=context,
                    speaker=who,
                    prompt_mode=prompt_mode,
                )
            if elapsed < self.debounce_s and near_duplicate(norm, self._last_norm):
                return TriggerHit(
                    False,
                    categories,
                    raw,
                    suppressed=True,
                    reason="debounced",
                    context=context,
                    speaker=who,
                    prompt_mode=prompt_mode,
                )
        self._last_fire_at = now
        self._last_norm = norm
        return TriggerHit(
            True,
            categories,
            raw,
            reason="match",
            context=context,
            speaker=who,
            prompt_mode=prompt_mode,
        )

    def _context(self) -> tuple[tuple[str, str], ...]:
        count = self.context_utterances
        if count <= 0 or not self._history:
            return ()
        return tuple(self._history[-count:])

    def _remember(self, speaker: str, text: str) -> None:
        self._history.append((speaker, text))
        if len(self._history) > 12:
            self._history = self._history[-12:]

    def _question_mode(self, speaker: str) -> tuple[bool, str]:
        """Whose questions open a card. Insights are not decided here."""
        source = self.questions_from if self.questions_from in {"them", "me", "both"} else "them"
        if speaker == "Me":
            if source == "them" and not self.help_with_my_questions:
                return False, ""
            if self.help_with_my_questions:
                return True, "help_own"
            return True, "reply"
        if source == "me":
            return False, ""
        return True, "reply"
