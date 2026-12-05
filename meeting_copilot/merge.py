"""Join consecutive same-speaker finals for display.

The pipeline keeps one row per finished utterance so triggers see each
utterance. The panel folds rows that belong to the same turn.
"""

from __future__ import annotations


def merge_transcript_lines(lines: list[dict], gap_s: float) -> list[dict]:
    """Merge consecutive same-speaker finals whose timestamps are within `gap_s`.

    Partials stay on their own row so the grey in-progress line is not glued
    into the paragraph it will replace. Input rows are not mutated.
    """
    try:
        gap = float(gap_s)
    except (TypeError, ValueError):
        gap = 3.0
    if gap < 0:
        gap = 0.0
    merged: list[dict] = []
    for line in lines:
        if not line or line.get("drop"):
            continue
        if line.get("partial"):
            merged.append(dict(line))
            continue
        prev = merged[-1] if merged else None
        if prev is not None and not prev.get("partial") and prev.get("speaker") == line.get("speaker"):
            try:
                dt = float(line.get("t") or 0) - float(prev.get("t") or 0)
            except (TypeError, ValueError):
                dt = gap + 1
            if 0 <= dt <= gap:
                prev["text"] = " ".join(f"{prev.get('text', '')} {line.get('text', '')}".split())
                continue
        merged.append(dict(line))
    return merged
