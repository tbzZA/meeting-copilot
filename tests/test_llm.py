"""xAI client against a fake HTTP stream. No socket is opened."""

import json

import pytest

from meeting_copilot.llm import (
    GrokClient,
    LlmError,
    MissingApiKeyError,
    build_messages,
    iter_sse_content,
    parse_briefing,
    strip_source_mentions,
)


class FakeResponse:
    def __init__(self, lines: list[str], status: int = 200, body: bytes = b"") -> None:
        self._lines = [line.encode("utf-8") for line in lines]
        self.status = status
        self.code = status
        self._body = body
        self.closed = False

    def __iter__(self):
        return iter(self._lines)

    def read(self) -> bytes:
        return self._body

    def close(self) -> None:
        self.closed = True


def test_stream_parses_deltas_and_sends_the_configured_model():
    seen = {}

    def opener(request, timeout=None):
        seen["url"] = request.full_url
        seen["auth"] = request.get_header("Authorization")
        seen["body"] = json.loads(request.data.decode("utf-8"))
        seen["timeout"] = timeout
        return FakeResponse(
            [
                'data: {"choices":[{"delta":{"content":"Hello"}}]}',
                "",
                'data: {"choices":[{"delta":{"content":" there"}}]}',
                "data: [DONE]",
                'data: {"choices":[{"delta":{"content":"ignored"}}]}',
            ]
        )

    client = GrokClient(
        "grok-4.20-non-reasoning",
        "xai-placeholdersecret",
        opener=opener,
        temperature=0.2,
        max_tokens=220,
    )
    assert list(client.stream_chat([{"role": "user", "content": "Hi"}])) == ["Hello", " there"]
    assert seen["url"] == "https://api.x.ai/v1/chat/completions"
    assert seen["auth"] == "Bearer xai-placeholdersecret"
    assert seen["body"]["model"] == "grok-4.20-non-reasoning"
    assert seen["body"]["stream"] is True
    assert seen["body"]["temperature"] == 0.2
    assert seen["timeout"] == 30.0


def test_missing_key_raises_before_any_request():
    def opener(request, timeout=None):
        raise AssertionError("should not call the network")

    with pytest.raises(MissingApiKeyError):
        GrokClient("grok-4.20-non-reasoning", "  ", opener=opener)


def test_error_body_cannot_carry_a_reflected_token():
    def opener(request, timeout=None):
        return FakeResponse(
            [],
            status=401,
            body=b'{"error":"bad bearer xai-placeholdersecret"}',
        )

    client = GrokClient("grok-4.20-non-reasoning", "xai-placeholdersecret", opener=opener)
    with pytest.raises(LlmError) as caught:
        list(client.stream_chat([{"role": "user", "content": "Hi"}]))
    assert "placeholdersecret" not in str(caught.value)
    assert "401" in str(caught.value)


def test_default_max_tokens_fits_short_bullets():
    seen = {}

    def opener(request, timeout=None):
        seen["body"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse(
            [
                'data: {"choices":[{"delta":{"content":"Hi"}}]}',
                "data: [DONE]",
            ]
        )

    client = GrokClient("grok-4.20-non-reasoning", "xai-placeholdersecret", opener=opener)
    assert list(client.stream_chat([{"role": "user", "content": "Hi"}])) == ["Hi"]
    assert seen["body"]["max_tokens"] == 350


def test_prompt_is_a_briefing_for_the_user_and_includes_retrieved_chunks():
    messages = build_messages(
        [{"speaker": "Them", "text": "Earlier we set the pilot size."}],
        speaker="Them",
        text="Can we ship the pilot to 40 customers by November 12?",
        categories=("question",),
        excerpts=[
            {
                "doc": "rollout-plan.md",
                "snippet": "The pilot is limited to 40 customers. Exit check 12 November.",
            },
            {
                "doc": "job-description.md",
                "snippet": "Own the quarterly security plan and the customer pilot.",
            },
        ],
        context=[{"speaker": "Me", "text": "Legal still has the DPA."}],
        mode="reply",
    )
    system = messages[0]["content"]
    user = messages[1]["content"]
    assert "the user" in system
    assert "3 to 5" in system
    assert "15 words" in system
    assert "ANSWER:" not in system
    assert "POINTS:" not in system
    assert "Talking points" not in system
    assert "SOURCES:" not in system
    assert "do not mention sources" in system.lower()
    assert "file names" in system.lower()
    assert "INSIGHT:" in system
    assert "never respond with a question" in system.lower()
    assert "Example (reply)" in system
    assert "Example (insight)" in system
    assert "Mode: reply" in user
    assert "3 to 5" in user
    assert "15 words" in user
    assert "bullet" in user.lower()
    assert "answer to say" not in user.lower()
    assert "talking points" not in user.lower()
    assert "spoken answer paragraph" in user.lower()
    assert "Immediate context" in user
    assert "Legal still has the DPA." in user
    assert "[rollout-plan.md]" in user
    assert "[job-description.md]" in user
    assert "The pilot is limited to 40 customers" in user
    assert "Retrieved files: rollout-plan.md, job-description.md" in user
    assert "ground the bullets" in user.lower()


def test_help_own_and_insight_modes_are_labelled():
    help_own = build_messages(
        [],
        speaker="Me",
        text="Can we ship the pilot to 40 customers?",
        categories=("question",),
        mode="help_own",
    )
    assert "Mode: help_own" in help_own[1]["content"]
    assert "their own question" in help_own[1]["content"]
    assert "bullet" in help_own[1]["content"].lower()
    assert "not a question" in help_own[1]["content"].lower()
    insight = build_messages(
        [],
        speaker="Them",
        text="Then the decision is phased rollout, not a big bang.",
        categories=("decision",),
        mode="insight",
    )
    assert "Mode: insight" in insight[1]["content"]
    assert "INSIGHT" in insight[1]["content"]


def test_parse_drops_a_question_back_and_filters_citations():
    raw = """- Is there anything specific about your home network?
- Hashing is the control the security playbook recommends (AI-Security.md).
- The pilot stays at 40 customers (rollout-plan.md).
SOURCES: rollout-plan.md, not-a-real.md, AI-Security.md
"""
    parsed = parse_briefing(
        raw,
        ["rollout-plan.md", "AI-Security.md", "resume.md"],
    )
    assert parsed.answer == ""
    assert parsed.insight == ""
    blob = " ".join(parsed.points)
    assert "?" not in blob
    assert "Is there anything specific" not in blob
    assert "Hashing is the control" in blob
    assert "The pilot stays at 40 customers" in blob
    assert "not-a-real.md" not in parsed.sources
    assert "resume.md" not in parsed.sources
    assert parsed.sources == ("rollout-plan.md", "AI-Security.md")
    assert all(".md" not in point and "?" not in point for point in parsed.points)
    legacy = parse_briefing(
        "ANSWER: Is there anything specific about your home network?\n"
        "POINTS:\n"
        "- Hashing is the control the security playbook recommends.\n",
        [],
    )
    assert legacy.answer == ""
    assert legacy.points == ("Hashing is the control the security playbook recommends.",)
    assert "?" not in " ".join(legacy.points)


def test_parse_json_briefing_and_ignores_uncited_retrieval():
    raw = json.dumps(
        {
            "answer": "I would keep hashing in the second week of the plan.",
            "points": ["The plan schedules hashing before the pilot review (security-notes.md)."],
            "sources": ["security-notes.md", "invented.md"],
        }
    )
    parsed = parse_briefing(raw, ["Security-Notes.md", "resume.md"])
    assert parsed.answer == ""
    assert parsed.points == ("The plan schedules hashing before the pilot review.",)
    assert "?" not in " ".join(parsed.points)
    assert "security-notes" not in " ".join(parsed.points).lower()
    assert parsed.sources == ("Security-Notes.md",)
    assert "invented.md" not in parsed.sources
    assert "resume.md" not in parsed.sources


def test_a_filename_in_the_answer_counts_even_without_a_sources_line():
    raw = (
        "ANSWER: I will keep the pilot at 40 customers (rollout-plan.md).\n"
        "POINTS:\n"
        "- A phased launch is the safer default.\n"
        "SOURCES:\n"
    )
    parsed = parse_briefing(raw, ["rollout-plan.md", "resume.md"])
    assert parsed.answer == ""
    assert parsed.points == ("A phased launch is the safer default.",)
    assert "rollout-plan.md" not in " ".join(parsed.points)
    assert parsed.sources == ("rollout-plan.md",)
    assert "resume.md" not in parsed.sources


def test_a_statement_that_starts_with_when_is_kept():
    parsed = parse_briefing(
        "- When legal signs, I will keep the pilot at 40 customers.\n",
        [],
    )
    assert parsed.answer == ""
    assert parsed.points == ("When legal signs, I will keep the pilot at 40 customers.",)
    assert "?" not in parsed.points[0]
    legacy = parse_briefing(
        "ANSWER: When legal signs, I will keep the pilot at 40 customers.\n",
        [],
    )
    assert legacy.answer == ""
    assert legacy.points == ("When legal signs, I will keep the pilot at 40 customers.",)


def test_insight_mode_is_one_line_and_not_a_question():
    raw = (
        "INSIGHT: Phased rollout matches the plan. Ask if they mean week six?\n"
        "And then another paragraph they should not see."
    )
    parsed = parse_briefing(raw, ["rollout-plan.md"], mode="insight")
    assert parsed.insight
    assert "?" not in parsed.insight
    assert "\n" not in parsed.insight
    assert "Phased rollout matches the plan." in parsed.insight
    assert "another paragraph" not in parsed.insight
    assert parsed.answer == ""
    assert parsed.sources == ()


def test_strip_inline_and_trailing_filename_mentions():
    assert strip_source_mentions(
        "I will keep the pilot at 40 customers (rollout-plan.md)."
    ) == "I will keep the pilot at 40 customers."
    assert strip_source_mentions(
        "The cap is 40 (file.txt) this quarter."
    ) == "The cap is 40 this quarter."
    assert strip_source_mentions(
        "I would not add a date. Source: notes.md"
    ) == "I would not add a date."
    assert strip_source_mentions(
        "See rollout-plan.md before you answer."
    ) == "See before you answer."
    spoken = parse_briefing(
        "ANSWER: Yes (file.txt).\nPOINTS:\n- Hold the date. Source: rollout-plan.md\n",
        ["rollout-plan.md", "file.txt"],
    )
    assert spoken.answer == ""
    assert spoken.points == ("Hold the date.",)
    assert "file.txt" not in spoken.answer
    assert "rollout-plan.md" not in " ".join(spoken.points)
    assert "Source:" not in spoken.answer
    assert "Source:" not in " ".join(spoken.points)
    assert spoken.sources == ("rollout-plan.md", "file.txt")


def test_parse_keeps_at_most_five_bullets_under_fifteen_words():
    lines = [f"- Cue {i} " + " ".join(["word"] * 20) for i in range(8)]
    parsed = parse_briefing("\n".join(lines), [])
    assert parsed.answer == ""
    assert len(parsed.points) == 5
    assert [point.split()[1] for point in parsed.points] == ["0", "1", "2", "3", "4"]
    assert all(len(point.split()) <= 15 for point in parsed.points)
    assert all("?" not in point for point in parsed.points)


def test_a_question_with_no_cue_becomes_one_bullet():
    parsed = parse_briefing("Is there anything specific about your home network?", [])
    assert parsed.answer == ""
    assert parsed.points == ("I would not commit a figure that is not in the notes.",)
    assert "?" not in parsed.points[0]


def test_iter_sse_ignores_keepalives():
    class Lines:
        def __iter__(self):
            yield b": keepalive\n"
            yield b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n'
            yield b'data: {"choices":[{"message":{"content":"fallback"}}]}\n'

    assert list(iter_sse_content(Lines())) == ["fallback"]
