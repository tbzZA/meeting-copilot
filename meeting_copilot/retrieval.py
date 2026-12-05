"""Optional local retrieval over a folder of notes.

Scoring is a stopword-filtered term overlap. No embeddings, no network.
Citations use the file name only so an absolute path (and the user name in
it) is not sent to the LLM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|\$?\d+(?:\.\d+)?%?", re.IGNORECASE)
_STOP = frozenset(
    """
    a an the to of and or for on in at is are was were be been being it this that
    we you they i me my our your their with from by as if but not no so do does
    did can could should would will just about into over after before than then
    there here what when who how which
    """.split()
)
_SUFFIXES = {".txt", ".md", ".markdown", ".rst"}
_MAX_FILE_BYTES = 1_500_000
_SNIPPET_CHARS = 480


@dataclass(frozen=True)
class Excerpt:
    source: str
    snippet: str
    score: float


class LocalRetriever:
    def __init__(self, docs_dir: str | Path | None, enabled: bool = True, top_k: int = 3):
        self.enabled = bool(enabled) and bool(docs_dir)
        self.top_k = max(1, top_k)
        self._chunks: list[tuple[str, str, frozenset[str]]] = []
        self.warning = ""
        if not self.enabled:
            return
        root = Path(docs_dir) if docs_dir else None
        if root is None or not root.is_dir():
            self.enabled = False
            self.warning = "retrieval docs_dir is missing; suggestions will not cite notes"
            return
        self._chunks = _load(root)

    def search(self, query: str) -> list[Excerpt]:
        if not self.enabled or not self._chunks:
            return []
        q_tokens = _tokens(query)
        if not q_tokens:
            return []
        ranked: list[Excerpt] = []
        for source, snippet, doc_tokens in self._chunks:
            score = _score(q_tokens, doc_tokens)
            if score <= 0:
                continue
            ranked.append(Excerpt(source=source, snippet=snippet, score=score))
        ranked.sort(key=lambda item: item.score, reverse=True)
        # One hit per file, best chunk wins.
        seen: set[str] = set()
        unique: list[Excerpt] = []
        for item in ranked:
            if item.source in seen:
                continue
            seen.add(item.source)
            unique.append(item)
            if len(unique) >= self.top_k:
                break
        return unique


def _load(root: Path) -> list[tuple[str, str, frozenset[str]]]:
    chunks: list[tuple[str, str, frozenset[str]]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.name.startswith("."):
            continue
        if path.suffix.lower() not in _SUFFIXES:
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > _MAX_FILE_BYTES or size == 0:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        name = path.name
        for paragraph in _paragraphs(text):
            tokens = _tokens(paragraph)
            if len(tokens) < 3:
                continue
            chunks.append((name, paragraph[:_SNIPPET_CHARS], tokens))
    return chunks


def _paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text)
    out: list[str] = []
    for part in parts:
        cleaned = " ".join(part.split())
        if cleaned:
            out.append(cleaned)
    return out or [" ".join(text.split())]


def _tokens(text: str) -> frozenset[str]:
    found = []
    for match in _TOKEN.findall(text.lower()):
        if match in _STOP or len(match) < 2:
            continue
        found.append(match)
    return frozenset(found)


def _score(query: frozenset[str], doc: frozenset[str]) -> float:
    if not query or not doc:
        return 0.0
    overlap = query & doc
    if not overlap:
        return 0.0
    return len(overlap) / (len(query) ** 0.5)
