"""Local trigger: questions, decisions, numbers, commitments, and debounce."""

from meeting_copilot.trigger import TriggerDetector, detect_categories


def test_question_mark_and_phrase():
    cats = detect_categories("Can we ship the pilot to 40 customers by November 12?")
    assert "question" in cats
    assert "number" in cats


def test_question_word_at_start():
    assert detect_categories("What is the budget?") == ("question",)
    assert detect_categories("How should we price the renewal?") == ("question",)
    assert detect_categories("Why?") == ("question",)


def test_how_mid_sentence_is_not_a_question():
    assert detect_categories("I know how the system works.") == ()


def test_decision():
    text = "Then the decision is phased rollout, not a big bang."
    assert detect_categories(text) == ("decision",)
    assert "decision" in detect_categories("Let's lock option B.")


def test_number_with_unit_or_money():
    assert detect_categories("We need about 40 seats.") == ("number",)
    cats = detect_categories("We decided to approve the $250k spend.")
    assert cats == ("decision", "number")


def test_bare_single_digit_is_not_a_number_trigger():
    assert detect_categories("See you at 3.") == ()
    assert detect_categories("I have 2 thoughts.") == ()


def test_commitment():
    assert detect_categories("I'll send the revised SOW by Thursday.") == ("commitment",)
    assert detect_categories("We'll see how it goes.") == ()


def test_small_talk_does_not_fire():
    hit = TriggerDetector().evaluate("Just kicking off, thanks everyone for joining.", now=0)
    assert hit.fired is False
    assert hit.reason == "no_match"
    assert hit.categories == ()


def test_empty():
    hit = TriggerDetector().evaluate("   ", now=0)
    assert hit.fired is False
    assert hit.reason == "empty"


def test_debounce_drops_partials_but_allows_a_new_thought():
    det = TriggerDetector(debounce_s=10, min_gap_s=2)

    first = det.evaluate("Can we ship the pilot?", now=0)
    assert first.fired is True
    assert first.categories == ("question",)

    # Still inside the hard gap, even though the utterance grew.
    grown = det.evaluate("Can we ship the pilot to 40 customers?", now=1)
    assert grown.fired is False
    assert grown.suppressed is True
    assert grown.reason == "min_gap"

    # Past the gap, but the same question with more words. Debounce holds.
    longer = det.evaluate(
        "Can we ship the pilot to 40 customers by November 12?", now=3
    )
    assert longer.fired is False
    assert longer.reason == "debounced"

    # A different commitment is not the same thought.
    commitment = det.evaluate("I'll send the revised SOW by Thursday.", now=3.5)
    assert commitment.fired is True
    assert commitment.categories == ("commitment",)

    # Anything inside the hard gap after that fire is held.
    too_soon = det.evaluate("What is the budget for this?", now=4)
    assert too_soon.fired is False
    assert too_soon.reason == "min_gap"

    # A non-trigger does not move the debounce clock.
    filler = det.evaluate("Sounds good to me.", now=12)
    assert filler.fired is False
    assert filler.reason == "no_match"

    again = det.evaluate("Can we ship the pilot?", now=20)
    assert again.fired is True


def test_reset_forgets_the_last_fire():
    det = TriggerDetector(debounce_s=10, min_gap_s=2)
    assert det.evaluate("What is the budget for this?", now=0).fired is True
    assert det.evaluate("What is the budget for this?", now=3).reason == "debounced"
    det.reset()
    assert det.evaluate("What is the budget for this?", now=3.1).fired is True


def test_real_interrogatives_and_not_a_mid_sentence_how():
    assert "question" in detect_categories("Where does the rollout plan put hashing?")
    assert "question" in detect_categories(
        "Is there anything specific about the home network design?"
    )
    assert "question" in detect_categories(
        "Is there anything specific about the home network design"
    )
    assert "question" in detect_categories("Can we ship the pilot to those customers")
    assert detect_categories("I know how the system works.") == ()
    assert "question" not in detect_categories(
        "Hashing, on the other hand, is the control we recommend."
    )


def test_fragments_ellipsis_and_short_lines_do_not_fire():
    det = TriggerDetector()
    is_fragment = det.evaluate("Is...", now=0)
    assert is_fragment.fired is False
    assert is_fragment.reason == "incomplete"
    assert detect_categories("Is...") == ()

    passion = det.evaluate("Passion, on the other hand, is...", now=1)
    assert passion.fired is False
    assert passion.reason == "incomplete"
    assert detect_categories("Passion, on the other hand, is...") == ()
    assert detect_categories("Passion, on the other hand, is") == ()

    dangling = det.evaluate("Can we ship the pilot and", now=2)
    assert dangling.fired is False
    assert dangling.reason == "incomplete"

    short = det.evaluate("Why?", now=3)
    assert short.fired is False
    assert short.reason == "too_short"
    # Still a question linguistically. The length gate is what drops the card.
    assert detect_categories("Why?") == ("question",)


def test_questions_come_from_them_by_default():
    det = TriggerDetector()
    mine = det.evaluate("Can we ship the pilot to those customers?", now=0, speaker="Me")
    assert mine.fired is False
    assert mine.reason == "speaker"
    theirs = det.evaluate(
        "Can we ship the pilot to those customers?", now=1, speaker="Them"
    )
    assert theirs.fired is True
    assert theirs.prompt_mode == "reply"
    assert theirs.categories == ("question",)


def test_me_statements_do_not_open_insight_cards():
    det = TriggerDetector()
    hit = det.evaluate(
        "Then the decision is phased rollout, not a big bang.",
        now=0,
        speaker="Me",
    )
    assert hit.fired is False
    assert hit.reason == "speaker"


def test_questions_from_me_ignores_them():
    det = TriggerDetector(questions_from="me")
    them = det.evaluate(
        "Can we ship the pilot to those customers?", now=0, speaker="Them"
    )
    assert them.fired is False
    assert them.reason == "speaker"
    mine = det.evaluate(
        "Can we ship the pilot to those customers?", now=1, speaker="Me"
    )
    assert mine.fired is True
    assert mine.prompt_mode == "reply"


def test_questions_from_both_and_help_with_my_own_question():
    both = TriggerDetector(questions_from="both")
    hit = both.evaluate("Can we ship the pilot to those customers?", now=0, speaker="Me")
    assert hit.fired is True
    assert hit.prompt_mode == "reply"

    help_me = TriggerDetector(help_with_my_questions=True)
    own = help_me.evaluate(
        "Can we ship the pilot to those customers?", now=0, speaker="Me"
    )
    assert own.fired is True
    assert own.prompt_mode == "help_own"


def test_min_words_is_configurable():
    det = TriggerDetector(min_words=1)
    assert det.evaluate("Why?", now=0).fired is True


def test_previous_utterances_are_passed_as_context():
    det = TriggerDetector(context_utterances=2, min_gap_s=0, debounce_s=0)
    det.evaluate("We covered the home network already today.", now=0, speaker="Them")
    det.evaluate("The pilot stays at forty customers.", now=1, speaker="Me")
    hit = det.evaluate(
        "Can we ship the pilot to those customers?", now=2, speaker="Them"
    )
    assert hit.fired is True
    assert hit.context == (
        ("Them", "We covered the home network already today."),
        ("Me", "The pilot stays at forty customers."),
    )
    only_one = TriggerDetector(context_utterances=1, min_gap_s=0, debounce_s=0)
    only_one.evaluate("We covered the home network already today.", now=0, speaker="Them")
    only_one.evaluate("The pilot stays at forty customers.", now=1, speaker="Me")
    later = only_one.evaluate("Can we ship the pilot to those customers?", now=2)
    assert later.context == (("Me", "The pilot stays at forty customers."),)
