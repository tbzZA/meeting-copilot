"""Same-speaker paragraph merge, in Python and in the panel script."""

import shutil
import subprocess
from pathlib import Path

import pytest

from meeting_copilot.merge import merge_transcript_lines

ROOT = Path(__file__).resolve().parents[1]


def _line(speaker, text, t, partial=False, line_id="1"):
    return {"id": line_id, "speaker": speaker, "text": text, "t": t, "partial": partial}


def test_consecutive_same_speaker_finals_become_one_paragraph():
    lines = [
        _line("Them", "Can we ship the pilot?", 10.0, line_id="1"),
        _line("Them", "To forty customers by Friday?", 12.5, line_id="2"),
        _line("Me", "Yes if legal signs.", 13.0, line_id="3"),
    ]
    merged = merge_transcript_lines(lines, 3)
    assert len(merged) == 2
    assert merged[0]["text"] == "Can we ship the pilot? To forty customers by Friday?"
    assert merged[0]["t"] == 10.0
    assert merged[1]["speaker"] == "Me"
    assert lines[0]["text"] == "Can we ship the pilot?"


def test_a_single_word_inside_the_window_is_not_its_own_line():
    lines = [
        _line("Them", "Can we ship the pilot?", 1.0, line_id="1"),
        _line("Them", "today", 2.0, line_id="2"),
    ]
    merged = merge_transcript_lines(lines, 3)
    assert len(merged) == 1
    assert merged[0]["text"] == "Can we ship the pilot? today"


def test_merge_respects_the_gap_partials_and_speaker_changes():
    lines = [
        _line("Them", "Hello there friends.", 0.0, line_id="1"),
        _line("Them", "A later thought entirely.", 3.01, line_id="2"),
        _line("Me", "I agree with that.", 3.2, line_id="3"),
        _line("Them", "…", 4.0, partial=True, line_id="4"),
    ]
    merged = merge_transcript_lines(lines, 3)
    assert [line["id"] for line in merged] == ["1", "2", "3", "4"]
    assert merged[-1]["partial"] is True
    # The boundary itself still joins.
    touching = [
        _line("Me", "First sentence here.", 0.0, line_id="a"),
        _line("Me", "Second sentence here.", 3.0, line_id="b"),
    ]
    assert len(merge_transcript_lines(touching, 3)) == 1


def test_panel_script_uses_the_same_merge():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = r"""
const fs = require("fs");
globalThis.window = globalThis;
globalThis.document = { addEventListener() {}, getElementById() { return null; } };
eval(fs.readFileSync(process.argv[1], "utf8"));
const merged = window.MeetingCopilot.mergeLines([
  {id:"1", speaker:"Them", text:"Can we ship the pilot?", t:1, partial:false},
  {id:"2", speaker:"Them", text:"today", t:2, partial:false},
  {id:"3", speaker:"Me", text:"Yes.", t:2.2, partial:false},
  {id:"4", speaker:"Them", text:"…", t:3, partial:true},
], 3);
if (merged.length !== 3) process.exit(1);
if (merged[0].text !== "Can we ship the pilot? today") process.exit(2);
if (merged[1].speaker !== "Me") process.exit(3);
if (!merged[2].partial) process.exit(4);
if (merged[2].text !== "…") process.exit(5);
"""
    completed = subprocess.run(
        [node, "-e", script, str(ROOT / "ui" / "app.js")],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
