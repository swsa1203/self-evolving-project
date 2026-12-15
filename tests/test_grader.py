"""Known-defect ledger for the open-ended grader.

Each case feeds a realistic solver response to ``qa.grade`` and states the label a
human would award. Cases the current grader gets wrong are marked ``xfail(strict=True)``
rather than fixed here, so this file doubles as the list of known grading defects:
when a synonyms.json or matcher change repairs one, the strict xfail turns into a
hard XPASS failure and the mark has to be removed -- the ledger cannot silently rot.

The defects fall into three families (see the audit that introduced this file):
  - contrast/hedge sentences name two labels -> parse_fail on a correct answer
  - the bare adverb "still" is a does_not_move surface form -> false second label
  - up/down lack surface forms that left/right have ("to the top", "ascends")
"""

from __future__ import annotations

import pytest

from motionworld import qa


def open_question(answer_label: str) -> qa.Question:
    """A minimal open-ended question; grading only reads qtype and answer_label."""
    return qa.Question(
        qid="direction_open", qtype="open", prompt="", answer_label=answer_label,
    )


defect = pytest.mark.xfail(strict=True)

# (solver response, label a human grader would award). "parse_fail" as the label
# means the response genuinely names no option and refusing to score it is right.
CASES = [
    pytest.param(
        "right", "right",
        id="bare-label"),
    pytest.param(
        "The object moves to the right, not the left.", "right",
        id="contrast-sentence",
        marks=defect),  # names both labels -> parse_fail, though the claim is clear
    pytest.param(
        "It is still moving to the right.", "right",
        id="adverb-still",
        marks=defect),  # "still" matches does_not_move -> two labels -> parse_fail
    pytest.param(
        "It doesn't move.", "does_not_move",
        id="apostrophe"),  # dictionary entries ARE normalised; this works
    pytest.param(
        "The ball stays on the right side.", "does_not_move",
        id="position-not-motion",
        marks=defect),  # "right" names a position here -> graded wrong, worse than parse_fail
    pytest.param(
        "It moves to the top of the screen.", "up",
        id="to-the-top",
        marks=defect),  # "to the top" missing; left/right have "to the left/right"
    pytest.param(
        "The circle ascends slowly.", "up",
        id="ascends",
        marks=defect),  # "ascends" missing though down has "descends"
    pytest.param(
        "The upper part shows a ball.", "parse_fail",
        id="word-boundary"),  # "up" must not fire inside "upper"
    pytest.param(
        "It falls quickly.", "down",
        id="falls"),
    pytest.param(
        "no movement", "does_not_move",
        id="no-movement"),
]


@pytest.mark.parametrize("response, expected", CASES)
def test_open_grading(response: str, expected: str):
    if expected == "parse_fail":
        assert qa.grade(open_question("right"), response) == "parse_fail"
    else:
        assert qa.grade(open_question(expected), response) == "correct"
