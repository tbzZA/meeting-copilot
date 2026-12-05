"""Panel script: questions-from, clear, pause, mute, and no citation chips."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from meeting_copilot.pipeline import Pipeline, TranscriptStore
from meeting_copilot.trigger import TriggerDetector

ROOT = Path(__file__).resolve().parents[1]


class _LLM:
    def stream_suggestion(self, messages):
        yield "- Yes, we can move the pilot.\n- Friday is the working date.\n"


class _Silent:
    def transcribe_pcm(self, pcm, sample_rate):
        raise AssertionError("transcriber should not have been called")


def _pipeline() -> Pipeline:
    return Pipeline(
        model="grok-4.20-non-reasoning",
        transcriber=_Silent(),
        llm=_LLM(),
        triggers=TriggerDetector(debounce_s=8, min_gap_s=2),
        store=TranscriptStore(False, None),
        wall_clock=lambda: 1_700_000_000.0,
        vad_backend="energy",
    )


def test_clear_then_a_new_them_question_is_accepted_by_the_panel():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    pipeline = _pipeline()
    pipeline.start_session()
    pipeline.handle_text("Them", "What is the budget for this quarter?", now=0)
    pipeline.clear()
    events = pipeline.handle_text("Them", "Can we move the pilot to next Friday?", now=30)
    start = next(event for event in events if event.type == "suggestion_start")
    assert start.data["speaker"] == "Them"
    assert start.data["text"].startswith("Can we move")
    script = r"""
const fs = require("fs");
const card = JSON.parse(process.argv[2]);
globalThis.window = globalThis;
globalThis.setInterval = () => 0;
globalThis.document = {
  addEventListener() {},
  getElementById() { return null; },
  querySelector() { return null; },
  querySelectorAll() { return []; },
};
eval(fs.readFileSync(process.argv[1], "utf8"));
const api = window.MeetingCopilot;
function fail(msg) { console.error(msg); process.exit(1); }
api.applyEvent("suggestion_start", {
  id: "9", rev: 1, speaker: "Them", text: "Earlier question from them?", categories: ["question"],
});
if (api.board().cardFloor !== 9) fail("floor " + api.board().cardFloor);
const cleared = api.applyEvent("cleared", {
  rev: 2, session_active: true, paused: false, muted: false, questions_from: "them",
});
if (!cleared) fail("cleared ignored");
if (api.board().questions.length !== 0) fail("board not empty after clear");
if (api.board().cardFloor !== 0) fail("floor not reset");
if (!api.cardEventAccepted(api.board().cardFloor, card)) fail("card rejected by floor");
const accepted = api.applyEvent("suggestion_start", card);
if (!accepted) fail("suggestion_start rejected");
const board = api.board();
if (board.questions.length !== 1) fail("expected one card, got " + board.questions.length);
if (String(board.questions[0].id) !== String(card.id)) fail("wrong card id");
api.applyEvent("snapshot", {
  rev: 2, session_active: true, paused: false, muted: false, questions_from: "them",
  transcript: [], partials: [], questions: [],
});
if (api.board().questions.length !== 1) fail("stale clear snapshot wiped the new card");
const html = api.html();
if (html.indexOf(card.text) === -1) fail("card text not rendered");
if (html.indexOf('class="source"') !== -1) fail("citation chip rendered");
"""
    # Give the rendered card a revision above the synthetic clear.
    payload = dict(start.data)
    payload["rev"] = 3
    if "id" not in payload:
        payload["id"] = "1"
    completed = subprocess.run(
        [node, "-e", script, str(ROOT / "ui" / "app.js"), json.dumps(payload)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_panel_posts_pause_resume_mute_and_questions_from():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = r"""
const fs = require("fs");
globalThis.window = globalThis;
globalThis.setInterval = () => 0;
globalThis.location = { protocol: "http:", hostname: "127.0.0.1", port: "8765" };
const posts = [];
const listeners = [];
globalThis.fetch = (url, opts) => {
  if (!opts) {
    return Promise.resolve({
      ok: true,
      json: async () => ({
        ok: true,
        model: "grok-4.20-non-reasoning",
        hotkey: "Ctrl+Shift+Space",
        llm_configured: true,
        questions_from: "both",
        stt_model: "small.en",
        stt_device: "cpu",
        merge_gap_s: 3,
      }),
    });
  }
  const body = JSON.parse(opts.body);
  posts.push(body);
  const snap = {
    rev: 50 + posts.length,
    session_active: true,
    paused: body.action === "pause",
    muted: body.action === "mute",
    questions_from: body.value || "both",
    transcript: [],
    partials: [],
    questions: [],
  };
  return Promise.resolve({ ok: true, json: async () => snap });
};
globalThis.document = {
  addEventListener(type, fn) { listeners.push({ type, fn }); },
  getElementById() { return null; },
  querySelector() { return null; },
  querySelectorAll() { return []; },
};
eval(fs.readFileSync(process.argv[1], "utf8"));
const api = window.MeetingCopilot;
function fail(msg) { console.error(msg); process.exit(1); }

(async () => {
  api.bootLive();
  await new Promise((resolve) => setTimeout(resolve, 30));
  if (api.board().questionsFrom !== "both") fail("health questions_from not applied: " + api.board().questionsFrom);
  api._state.showConsent = false;
  api._state.sessionActive = true;
  api._state.paused = false;
  api._state.muted = false;
  await api.togglePause();
  if (posts[0].action !== "pause") fail("pause payload " + JSON.stringify(posts[0]));
  if (Object.keys(posts[0]).length !== 1) fail("pause sent extra fields " + JSON.stringify(posts[0]));
  if (!api.board().paused) fail("pause snapshot ignored");
  let html = api.html();
  if (html.indexOf(">Resume<") === -1) fail("button did not flip to Resume");
  if (html.indexOf(">Paused<") === -1) fail("Paused label missing");
  if (html.indexOf("Transcription and suggestions are stopped") === -1) fail("pause banner missing");
  const keydown = listeners.filter((row) => row.type === "keydown");
  if (!keydown.length) fail("hotkey was not bound");
  keydown.forEach((row) => row.fn({
    repeat: false,
    target: { tagName: "DIV" },
    ctrlKey: true,
    shiftKey: true,
    altKey: false,
    metaKey: false,
    code: "Space",
    key: " ",
    preventDefault() {},
  }));
  await new Promise((resolve) => setTimeout(resolve, 30));
  if (!posts.some((body) => body.action === "resume")) fail("hotkey did not post resume " + JSON.stringify(posts));
  await api.toggleMute();
  if (!posts.some((body) => body.action === "mute")) fail("mute payload missing " + JSON.stringify(posts));
  html = api.html();
  if (html.indexOf(">Unmute<") === -1) fail("button did not flip to Unmute");
  if (html.indexOf(">Muted<") !== -1) fail("button still says Muted");
  await api.setQuestionsFrom("me");
  const ask = posts.find((body) => body.action === "questions_from");
  if (!ask || ask.value !== "me") fail("questions_from payload " + JSON.stringify(posts));
  if (api.board().questionsFrom !== "me") fail("questions_from not applied");
  api.bootPreview({
    sessionActive: true,
    paused: false,
    muted: false,
    questionsFrom: "them",
    showConsent: false,
    elapsed: 12,
    sttModel: "small.en",
    sttDevice: "cpu",
    transcript: [],
    questions: [{
      id: "q1",
      speaker: "Them",
      text: "Can we ship the pilot?",
      answer: "This paragraph must not render.",
      points: ["Yes, if legal signs (rollout-plan.md). Source: notes.md", "The cap is 40 (file.txt)."],
      sources: [{ doc: "rollout-plan.md" }],
      done: true,
    }],
  });
  html = api.html();
  if (html.indexOf("Answer questions from:") === -1) fail("toggle label missing");
  if (html.indexOf('data-questions-from="them"') === -1) fail("Them missing");
  if (html.indexOf('data-questions-from="me"') === -1) fail("Me missing");
  if (html.indexOf('data-questions-from="both"') === -1) fail("Both missing");
  if (html.indexOf("rollout-plan") !== -1) fail("filename still in a bullet");
  if (html.indexOf("file.txt") !== -1) fail("file.txt still in a bullet");
  if (html.indexOf("notes.md") !== -1) fail("Source filename still visible");
  if (html.indexOf('class="source"') !== -1) fail("citation chip rendered");
  if (html.indexOf("Key insights") !== -1) fail("insights section still rendered");
  if (html.indexOf('class="insight"') !== -1) fail("insight row still rendered");
  if (html.indexOf("Yes, if legal signs") === -1) fail("bullet text dropped");
  if (html.indexOf("The cap is 40") === -1) fail("second bullet dropped");
  if (html.indexOf("This paragraph must not render") !== -1) fail("answer paragraph rendered");
  if (html.indexOf("Talking points") !== -1) fail("talking points label rendered");
  if (html.indexOf(">Answer<") !== -1) fail("answer label rendered");
  if (html.indexOf('class="points"') === -1) fail("bullet list missing");
})().catch((err) => { console.error(err); process.exit(1); });
"""
    completed = subprocess.run(
        [node, "-e", script, str(ROOT / "ui" / "app.js")],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_question_card_streams_bullets_without_an_answer_paragraph():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = r"""
const fs = require("fs");
globalThis.window = globalThis;
globalThis.setInterval = () => 0;
globalThis.document = {
  addEventListener() {},
  getElementById() { return null; },
  querySelector() { return null; },
  querySelectorAll() { return []; },
};
eval(fs.readFileSync(process.argv[1], "utf8"));
const api = window.MeetingCopilot;
function fail(msg) { console.error(msg); process.exit(1); }
api._state.showConsent = false;
api._state.mode = "preview";
api.applyEvent("suggestion_start", {
  id: "s1", rev: 1, speaker: "Them", text: "Can we ship the pilot?", categories: ["question"],
});
let html = api.html();
if (html.indexOf("Drafting") === -1) fail("pending bullet missing");
if (html.indexOf("Talking points") !== -1) fail("talking points label");
if (html.indexOf(">Answer<") !== -1) fail("answer label");
if (html.indexOf('class="suggestion"') !== -1) fail("answer paragraph");
api.applyEvent("suggestion_token", { id: "s1", token: "- Yes if ", target: "question" });
html = api.html();
if (html.indexOf("Yes if") === -1) fail("partial bullet not streaming: " + html);
if ((html.split("<li>").length - 1) < 1) fail("partial bullet is not a list item");
api.applyEvent("suggestion_token", {
  id: "s1",
  token: "legal signs\n- Keep the cap at 40\n",
  target: "question",
});
html = api.html();
if (html.indexOf("Yes if legal signs") === -1) fail("first bullet missing");
if (html.indexOf("Keep the cap at 40") === -1) fail("second bullet missing");
if ((html.split("<li>").length - 1) < 2) fail("expected two bullets");
api.applyEvent("suggestion_start", {
  id: "s2", rev: 2, speaker: "Them", text: "What about the network?", categories: ["question"],
});
api.applyEvent("suggestion_token", {
  id: "s2",
  token: "- Is there anything else?\n- Hold the November check\n",
  target: "question",
});
html = api.html();
if (html.indexOf("Is there anything else") !== -1) fail("question bullet shown");
if (html.indexOf("Hold the November check") === -1) fail("statement bullet missing");
api.applyEvent("suggestion_done", {
  id: "s2",
  rev: 3,
  suggestion: "- Hold the November check",
  answer: "This paragraph must not render.",
  points: ["Hold the November check"],
  target: "question",
});
html = api.html();
if (html.indexOf("This paragraph must not render") !== -1) fail("answer paragraph rendered");
if (html.indexOf("Talking points") !== -1) fail("label after done");
if (html.indexOf(">Answer<") !== -1) fail("answer label after done");
if (html.indexOf("Hold the November check") === -1) fail("done bullet missing");
if (html.indexOf('class="points"') === -1) fail("bullet list missing");
"""
    completed = subprocess.run(
        [node, "-e", script, str(ROOT / "ui" / "app.js")],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_transcript_download_is_one_line_per_utterance_and_history_stays_visible():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = r"""
const fs = require("fs");
globalThis.window = globalThis;
globalThis.setInterval = () => 0;
globalThis.document = {
  addEventListener() {},
  getElementById() { return null; },
  querySelector() { return null; },
  querySelectorAll() { return []; },
};
eval(fs.readFileSync(process.argv[1], "utf8"));
const api = window.MeetingCopilot;
function fail(msg) { console.error(msg); process.exit(1); }
api.bootPreview({
  sessionActive: true,
  showConsent: false,
  questionsFrom: "both",
  mergeGapS: 3,
  transcript: [
    { id: "t1", speaker: "Them", t: 3661, text: "Can we ship the pilot?" },
    { id: "t2", speaker: "Them", t: 3662, text: "To forty customers." },
    { id: "t3", speaker: "Me", t: 3725, text: "Legal still has the DPA." },
    { id: "t4", speaker: "Them", t: 3800, text: "…", partial: true },
  ],
  questions: [
    { id: "q1", speaker: "Them", text: "Earlier question?", points: ["Keep the cap."], done: true },
    { id: "q2", speaker: "Me", text: "Middle question?", points: ["Wait for legal."], done: true },
    { id: "q3", speaker: "Them", text: "Latest question?", points: ["Ship on Friday."], done: true },
  ],
});
const html = api.html();
if (html.indexOf('class="columns"') === -1) fail("two-column layout missing");
if (html.indexOf('class="transcript"') === -1) fail("transcript column missing");
if (html.indexOf("questions-scroll") === -1) fail("questions column missing");
if (html.indexOf("Key insights") !== -1) fail("insights heading still present");
if (html.indexOf("Earlier question?") === -1) fail("older card dropped");
if (html.indexOf("Latest question?") === -1) fail("newest card missing");
if (html.indexOf("Download transcript") === -1) fail("download button missing");
if (html.indexOf('data-questions-from="both"') === -1) fail("both toggle missing");
const text = api.transcriptPlainText(api.board().transcript);
const lines = text.split("\n").filter(Boolean);
if (lines.length !== 2) fail("expected two finished lines, got " + JSON.stringify(lines));
if (lines[0] !== "[01:01:01] Them: Can we ship the pilot? To forty customers.") fail("them line " + lines[0]);
if (lines[1] !== "[01:02:05] Me: Legal still has the DPA.") fail("me line " + lines[1]);
if (text.indexOf("…") !== -1) fail("partial leaked into the download");
const name = api.transcriptDownloadName(new Date(2026, 9, 30, 14, 5, 9));
if (name !== "meeting-transcript-20261030-1405.txt") fail("filename " + name);
"""
    completed = subprocess.run(
        [node, "-e", script, str(ROOT / "ui" / "app.js")],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
