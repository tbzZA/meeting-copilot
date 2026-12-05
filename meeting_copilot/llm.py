"""Streaming chat completions against the xAI OpenAI-compatible API.

The API key is taken from the environment (or passed in by a test double).
It is never written to logs, exceptions, or the suggestion text.

Suggestions are a briefing for the user, not a second conversation. A question
comes back as 3 to 5 short bullets (an old ANSWER / POINTS block, a SOURCES
block, or JSON is still accepted and reduced to those bullets). File names
stay in the prompt for grounding and are stripped before the panel shows
the text. The panel does not draw citation chips.
"""

from __future__ import annotations

import json
import os
import re
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "https://api.x.ai/v1"

# The user's briefing. Short on purpose: the completion itself has to fit in max_tokens.
SYSTEM_PROMPT = """You are the user's live briefing aide on a Microsoft Teams call. The user is the speaker labelled "Me". Everyone else is "Them". You cannot speak or post into the meeting. You only brief the user so they can answer.

Mode reply: Them asked the user a question. Give them 3 to 5 short bullets they can think about while they talk.
Mode help_own: The user asked this themselves. Same bullets, so they can answer their own question.
Mode insight: Them stated a decision, a number, or a commitment. One line of context or a suggested angle.

Rules:
- For reply and help_own, the whole reply is 3 to 5 bullets. Each bullet is under 15 words.
- Bullets are cues they can glance at while they speak. Not a script, not a spoken paragraph, and not a heading.
- Never respond with a question. Never ask the user for clarification. Never role-play as Them. If the question is unclear, give the best-guess bullets anyway.
- Do not invent numbers, dates, owners, prices, or commitments. Those have to be in the notes or the transcript. If they are not, say you would not commit a figure.
- Ground the bullets in the retrieved notes when they are relevant. Do not mention sources, file names, or document titles. Never write a parenthetical citation or a "Source:" line.
- Fit inside the token limit. No title, no preamble, no quotes around the reply.

For reply and help_own, output exactly this shape and nothing else:

- <cue under 15 words>
- <cue under 15 words>
- <cue under 15 words>

For insight, output exactly this shape:

INSIGHT: <one line, not a question>

Example (reply). Retrieved note: Pilot cap is 40 customers. Exit check is 12 November.
Them: Can we ship the pilot to 40 customers by November 12?
- Yes if legal signs this week
- Keep the pilot capped at 40 customers
- Hold the 12 November exit check
- Do not promise a big-bang date

Example (insight). Them: Then the decision is phased rollout, not a big bang.
INSIGHT: That matches a phased launch. Restate it so the room agrees before you move on."""

_HEADER = re.compile(r"^(ANSWER|POINTS|SOURCES|INSIGHT)\s*:\s*(.*)$", re.IGNORECASE)
_BULLET_LINE = re.compile(r"^(?:[-*•]|\d+[.)])\s+(\S.*?)\s*$")
_MAX_BULLETS = 5
_MAX_BULLET_WORDS = 15
_FALLBACK_BULLET = "I would not commit a figure that is not in the notes."
# "What is…" is a question. "When legal signs, I will…" is a statement.
_WH_LINE = re.compile(
    r"^(?:what|why|how|when|who|where|which|whose|whom)\s+"
    r"(?:is|are|was|were|do|does|did|can|could|should|would|will|shall|"
    r"have|has|had|am|isn't|aren't|don't|doesn't|won't|can't|about)\b",
    re.IGNORECASE,
)
_AUX_LINE = re.compile(
    r"^(?:is|are|was|were|do|does|did|can|could|should|would|will|shall|"
    r"have|has|had|may|might|must|am)\s+"
    r"(?:there|it|this|that|he|she|they|we|you|i|not|n't|"
    r"the|a|an|your|our|their|his|her|its|any|anyone|anything)\b",
    re.IGNORECASE,
)
_FILE_EXT = r"(?:md|markdown|txt|rst)"
_FILE_TOKEN = rf"(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9][A-Za-z0-9._-]*\.{_FILE_EXT}"
_CITE_PAREN = re.compile(rf"\s*\([^)]*\.{_FILE_EXT}\)", re.IGNORECASE)
_SOURCE_CLAUSE = re.compile(
    rf"\b(?:sources?|filenames?|files?|documents?)\s*:\s*(?:{_FILE_TOKEN})(?:\s*[,;]\s*(?:{_FILE_TOKEN}))*",
    re.IGNORECASE,
)
_BARE_FILE = re.compile(rf"\b{_FILE_TOKEN}\b", re.IGNORECASE)


@dataclass(frozen=True)
class Briefing:
    """Parsed model output.

    For a question, `points` are the only lines to show and `answer` stays
    empty. `sources` are retrieved file names the model used; the panel does
    not draw them.
    """

    answer: str
    points: tuple[str, ...]
    sources: tuple[str, ...]
    insight: str
    raw: str


class LlmError(RuntimeError):
    """The suggestion call failed. The message is safe to show in the panel."""


class MissingApiKeyError(LlmError):
    """XAI_API_KEY is unset. Suggestions stay off; transcription can continue."""


Opener = Callable[..., Any]


class GrokClient:
    """Small streaming client. `opener` replaces `urllib.request.urlopen` in tests."""

    def __init__(
        self,
        model: str,
        api_key: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        temperature: float = 0.2,
        max_tokens: int = 350,
        timeout: float = 30.0,
        opener: Opener | None = None,
    ) -> None:
        key = (api_key or "").strip()
        if not key:
            raise MissingApiKeyError(
                "Set the XAI_API_KEY environment variable to draft suggestions. "
                "The key is never read from the config file."
            )
        if not model or not str(model).strip():
            raise LlmError("No LLM model is configured.")
        self.model = str(model).strip()
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._api_key = key
        self._opener = opener or urllib.request.urlopen
        self._stream_response: Any = None
        self._stream_lock = threading.Lock()

    def close_stream(self) -> None:
        """Unblock an in-flight read so pause can cancel the suggestion."""
        with self._stream_lock:
            response = self._stream_response
        close = getattr(response, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                return

    def stream_chat(self, messages: list[dict[str, str]]) -> Iterator[str]:
        url = f"{self.base_url}/chat/completions"
        body = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
            method="POST",
        )
        try:
            response = self._opener(request, timeout=self.timeout)
        except TypeError:
            response = self._opener(request)
        except urllib.error.HTTPError as exc:
            detail = _safe_body(exc)
            raise LlmError(f"xAI request failed ({exc.code}). {detail}") from None
        except urllib.error.URLError:
            raise LlmError(
                "Could not reach the xAI API. Transcripts are still local."
            ) from None

        with self._stream_lock:
            self._stream_response = response
        try:
            status = getattr(response, "status", None) or getattr(response, "code", 200)
            if int(status) >= 400:
                detail = _safe_body(response)
                raise LlmError(f"xAI request failed ({status}). {detail}")
            yield from iter_sse_content(response)
        finally:
            with self._stream_lock:
                if self._stream_response is response:
                    self._stream_response = None
            close = getattr(response, "close", None)
            if callable(close):
                close()

    def stream_suggestion(self, messages: list[dict[str, str]]) -> Iterator[str]:
        """Pipeline entry point. Same stream as `stream_chat`."""
        yield from self.stream_chat(messages)


def client_from_env(model: str, **kwargs: Any) -> GrokClient:
    """Build a client from XAI_API_KEY. Never reads the key from disk."""
    return GrokClient(model, os.environ.get("XAI_API_KEY", ""), **kwargs)


def build_messages(
    transcript: list[dict[str, str]],
    *,
    speaker: str,
    text: str,
    categories: tuple[str, ...] | list[str],
    excerpts: list[dict[str, str]] | None = None,
    context: list[dict[str, str]] | None = None,
    mode: str = "reply",
) -> list[dict[str, str]]:
    """Prompt for one briefing.

    `excerpts` are the retriever's top chunks. Each one carries the file name
    (never an absolute path) so the model can ground the bullets. The prompt
    tells it not to mention that name, and the parser strips any that leak.
    `context` is the previous one or two utterances, so a follow-up question
    is not answered blind.
    """
    briefing_mode = mode if mode in {"reply", "help_own", "insight"} else "reply"
    recent = transcript[-12:]
    lines = [f"{row['speaker']}: {row['text']}" for row in recent]
    parts = [f"Mode: {briefing_mode}", _mode_line(briefing_mode)]
    if categories:
        parts.append("Trigger: " + ", ".join(categories))
    parts.append(f"Utterance ({speaker}): {text}")
    if context:
        ctx_lines = [
            f"{row['speaker']}: {row['text']}"
            for row in context
            if row.get("text")
        ]
        if ctx_lines:
            parts.append("Immediate context (previous turns):\n" + "\n".join(ctx_lines))
    parts.append("Recent transcript:\n" + ("\n".join(lines) if lines else "(empty)"))
    notes = [item for item in (excerpts or []) if item.get("doc") and item.get("snippet")]
    if notes:
        names = [item["doc"] for item in notes]
        blocks = [f"[{item['doc']}]\n{item['snippet']}" for item in notes]
        parts.append(
            "Retrieved notes (ground the bullets in these; do not mention file names, "
            "document titles, or sources).\n"
            "Retrieved files: " + ", ".join(names) + "\n\n" + "\n\n".join(blocks)
        )
    else:
        parts.append("Retrieved notes: (none). Use the transcript and general expertise. Cite nothing.")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def _mode_line(mode: str) -> str:
    if mode == "help_own":
        return (
            "The user asked this themselves. Help them answer their own question with "
            "only 3 to 5 short bullets, each under 15 words, to think about while they talk. "
            "Not a question back to them. No spoken answer paragraph. No heading."
        )
    if mode == "insight":
        return (
            "Them stated a decision, number, or commitment. "
            "Reply with a single INSIGHT line: context or a suggested angle. "
            "Not a question. Do not write bullets."
        )
    return (
        "Them asked the user a question. Reply with only 3 to 5 short bullets, "
        "each under 15 words, that they can think about while they talk. "
        "No spoken answer paragraph. No heading."
    )


def parse_briefing(
    text: str,
    allowed_docs: list[str] | tuple[str, ...] | None = None,
    *,
    mode: str = "reply",
) -> Briefing:
    """Turn model text into bullets the user can scan while they talk.

    Reply and help_own return up to five short bullets and no spoken
    paragraph. A question is dropped. Citations are the overlap of names
    the model used and names that were retrieved. The panel does not show them.
    """
    raw = (text or "").strip()
    allowed = [str(name) for name in (allowed_docs or []) if str(name).strip()]
    answer, points, claimed, insight = _extract(raw)
    if mode == "insight":
        line = insight or answer or _first_sentence(raw)
        line = _one_line(_without_questions(line))
        if not line:
            line = _one_line(_without_questions(" ".join(points)))
        if not line:
            line = "Take that as stated."
        used = _used_docs(line, (), claimed, allowed)
        line = strip_source_mentions(line) or "Take that as stated."
        return Briefing("", (), tuple(used), line, raw)

    candidates = _reply_bullets(raw, answer, points)
    clean: list[str] = []
    for point in candidates:
        kept = _without_questions(point)
        kept = strip_source_mentions(kept).replace("?", "")
        kept = " ".join(kept.split()).strip(" \t-•*;,")
        kept = _clip_words(kept, _MAX_BULLET_WORDS)
        if not kept or _looks_like_question(kept):
            continue
        clean.append(kept)
    clean = _dedupe(clean)[:_MAX_BULLETS]
    if not clean:
        clean = [_FALLBACK_BULLET]
    # Scan the original text so a file name in a dropped line still counts.
    used = _used_docs(raw, candidates, claimed, allowed)
    return Briefing("", tuple(clean), tuple(used), "", raw)


def _reply_bullets(raw: str, answer: str, points: list[str]) -> list[str]:
    """Bullets only. A legacy ANSWER paragraph is split when no list was given."""
    if points:
        return [point.strip() for point in points if point and point.strip()]
    bullets = _bullet_lines(raw)
    if bullets:
        return bullets
    prose = answer if answer and answer != raw else raw
    return _sentences(_drop_header_lines(prose))


def _bullet_lines(text: str) -> list[str]:
    found: list[str] = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped or _HEADER.match(stripped):
            continue
        match = _BULLET_LINE.match(stripped)
        if match:
            body = match.group(1).strip()
            if body:
                found.append(body)
            continue
        # A wrapped cue stays on the previous bullet. A preamble does not.
        if found:
            found[-1] = f"{found[-1]} {stripped}".strip()
    return found


def _drop_header_lines(text: str) -> str:
    kept: list[str] = []
    for line in (text or "").splitlines() or [""]:
        stripped = line.strip()
        if not stripped:
            continue
        match = _HEADER.match(stripped)
        if match:
            rest = match.group(2).strip()
            if rest:
                kept.append(rest)
            continue
        kept.append(stripped)
    return " ".join(kept).strip()


def _clip_words(text: str, limit: int) -> str:
    words = (text or "").split()
    if len(words) <= limit:
        return (text or "").strip()
    return " ".join(words[:limit]).rstrip(".,;:").strip()


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _extract(raw: str) -> tuple[str, list[str], list[str], str]:
    if not raw:
        return "", [], [], ""
    data = _json_object(raw)
    if data is not None:
        answer = str(data.get("answer") or "").strip()
        points_raw = data.get("points") or []
        if isinstance(points_raw, str):
            points = [points_raw.strip()] if points_raw.strip() else []
        else:
            points = [str(item).strip() for item in points_raw if str(item).strip()]
        sources_raw = data.get("sources") or []
        if isinstance(sources_raw, str):
            claimed = _split_source_blob(sources_raw)
        else:
            claimed = [str(item).strip() for item in sources_raw if str(item).strip()]
        insight = str(data.get("insight") or "").strip()
        return answer, points, claimed, insight
    sections = _extract_sections(raw)
    if sections is not None:
        return sections
    return raw, [], [], ""


def _json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        candidate = fence.group(1)
    elif text.startswith("{"):
        candidate = text
    else:
        return None
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    lowered = {str(key).lower(): value for key, value in data.items()}
    if not set(lowered) & {"answer", "points", "sources", "insight"}:
        return None
    return lowered


def _extract_sections(raw: str) -> tuple[str, list[str], list[str], str] | None:
    sections: dict[str, list[str]] = {}
    current: str | None = None
    saw = False
    for line in raw.splitlines():
        match = _HEADER.match(line.strip())
        if match:
            saw = True
            current = match.group(1).lower()
            sections.setdefault(current, [])
            rest = match.group(2).strip()
            if rest:
                sections[current].append(rest)
            continue
        if current is not None and line.strip():
            sections[current].append(line.strip())
    if not saw:
        return None
    answer = " ".join(sections.get("answer", [])).strip()
    points = []
    for line in sections.get("points", []):
        cleaned = re.sub(r"^[-*•]\s*", "", line).strip()
        if cleaned and cleaned.lower() not in {"sources", "source"}:
            points.append(cleaned)
    claimed = _split_source_blob(" ".join(sections.get("sources", [])))
    # Insight mode is one line. Extra paragraphs after the first are dropped.
    insight_lines = sections.get("insight", [])
    insight = insight_lines[0].strip() if insight_lines else ""
    return answer, points, claimed, insight


def _split_source_blob(blob: str) -> list[str]:
    out = []
    for part in re.split(r"[,;\n]+", blob or ""):
        cleaned = part.strip().strip("-*• ")
        if cleaned:
            out.append(cleaned)
    return out


def _without_questions(text: str) -> str:
    """Drop question sentences. A briefing that asks the user something is useless."""
    raw = " ".join((text or "").split())
    if not raw:
        return ""
    kept: list[str] = []
    for sentence in _sentences(raw):
        if "?" in sentence:
            continue
        if _looks_like_question(sentence):
            continue
        kept.append(sentence.strip())
    return " ".join(kept).strip()


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def _looks_like_question(text: str) -> bool:
    head = text.strip().lstrip("\"'“”")
    if "?" in head:
        return True
    return bool(_WH_LINE.match(head) or _AUX_LINE.match(head))


def strip_source_mentions(text: str) -> str:
    """Drop file names the model was told not to say.

    Parenthetical citations, ``Source: notes.md``, and a bare ``file.txt``
    in the middle or at the end of a line are removed. The words around
    them stay.
    """
    cleaned = _CITE_PAREN.sub("", text or "")
    cleaned = _SOURCE_CLAUSE.sub("", cleaned)
    cleaned = _BARE_FILE.sub("", cleaned)
    cleaned = cleaned.replace("()", "")
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[(]\s*[)]", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+\.", ".", cleaned)
    return cleaned.strip(" \t-;,")


def _one_line(text: str) -> str:
    """One screen line: no line breaks, questions removed, still a full remark."""
    line = _without_questions(" ".join((text or "").split()))
    if len(line) > 220:
        line = line[:217].rstrip() + "…"
    return line


def _first_sentence(text: str) -> str:
    sentences = _sentences(text)
    return sentences[0] if sentences else ""


def _used_docs(
    answer: str,
    points: tuple[str, ...] | list[str],
    claimed: list[str],
    allowed: list[str],
) -> list[str]:
    """File names the model cited that were actually retrieved, original spelling."""
    if not allowed:
        return []
    hay = "\n".join([answer, *list(points), *claimed]).lower()
    used: list[str] = []
    # Longer names first so "plan.md" does not win inside "rollout-plan.md".
    ranked = sorted(allowed, key=lambda name: len(Path(name).name), reverse=True)
    for name in ranked:
        base = Path(name).name
        if not base or base in used:
            continue
        if _mentions(hay, base.lower()):
            used.append(base)
    # Restore retrieval order for the chips.
    order = {Path(name).name: index for index, name in enumerate(allowed)}
    used.sort(key=lambda name: order.get(name, 0))
    return used


def _mentions(hay: str, needle: str) -> bool:
    start = 0
    while True:
        index = hay.find(needle, start)
        if index < 0:
            return False
        before = hay[index - 1] if index else ""
        after_at = index + len(needle)
        after = hay[after_at] if after_at < len(hay) else ""
        # A letter or "-" means this is the tail of a longer file name.
        if before.isalnum() or before in "-_./\\":
            start = index + 1
            continue
        if after.isalnum():
            start = index + 1
            continue
        return True


def iter_sse_content(response: Iterable[bytes]) -> Iterator[str]:
    """Yield text deltas from an OpenAI-style server-sent event stream."""
    for raw in response:
        if not raw:
            continue
        line = raw.decode("utf-8", errors="replace").strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            continue
        data = line[len("data:") :].strip()
        if data == "[DONE]":
            break
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            continue
        choices = payload.get("choices") or []
        if not choices:
            continue
        choice = choices[0] or {}
        delta = choice.get("delta") or {}
        content = delta.get("content")
        if content:
            yield content
            continue
        message = choice.get("message") or {}
        if message.get("content"):
            yield message["content"]


def _safe_body(source: Any) -> str:
    """Short status text that cannot include the request's Authorization header."""
    try:
        raw = source.read()
    except Exception:
        return "No response body."
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="replace")
    else:
        text = str(raw)
    text = " ".join(text.split())
    if len(text) > 180:
        text = text[:180] + "…"
    # Belt and braces: never echo a bearer token if a proxy reflected it.
    lowered = text.lower()
    if "bearer " in lowered or "xai-" in lowered:
        return "The API rejected the request."
    return text or "No response body."
