"""R0 Part B: the QA compiler -- question construction and grading."""

from __future__ import annotations

import pytest

from motionworld import qa
from motionworld.qa import LABELS

from conftest import build_spec


@pytest.fixture
def moving():
    return build_spec(velocity=(58.0, 0.0))          # answer: right


@pytest.fixture
def questions(moving):
    return qa.build_questions(moving)


# ------------------------------------------------------------------ data files


def test_phrase_bank_has_sixteen_of_each_type():
    bank = qa.load_phrase_bank()
    assert set(bank) == {"direction_mcq", "direction_open"}
    for kind, phrases in bank.items():
        assert len(phrases) == 16, kind
        assert len(set(phrases)) == 16, f"{kind} has duplicates"


def test_phrase_bank_never_leaks_the_answer():
    """No stem may name a direction, or the question answers itself."""
    leaks = ("right", "left", "upward", "downward", "horizontal", "vertical")
    for kind, phrases in qa.load_phrase_bank().items():
        for p in phrases:
            low = p.lower()
            assert not any(w in low for w in leaks), f"{kind}: {p!r}"


def test_synonyms_cover_exactly_the_five_labels():
    syn = qa.load_synonyms()
    assert set(syn) == set(LABELS)
    for label, phrases in syn.items():
        assert phrases, label
        assert all(p == p.lower() for p in phrases), label


# ------------------------------------------------------------------- questions


def test_two_questions_of_the_expected_types(questions):
    assert [q.qid for q in questions] == ["direction_mcq", "direction_open"]
    assert [q.qtype for q in questions] == ["mcq", "open"]


def test_answer_comes_from_the_chain(moving, questions):
    assert questions[0].answer_label == "right"
    assert qa.run_chain(moving, qa.CHAIN_DIRECTION) == "right"
    assert questions[0].answer_label == questions[1].answer_label


def test_mcq_offers_all_five_labels_exactly_once(questions):
    mcq = questions[0]
    assert sorted(mcq.options) == sorted(LABELS)


def test_option_tags_describe_the_four_wrong_answers(questions):
    mcq = questions[0]
    tags = dict(zip(mcq.options, mcq.option_tags))
    assert tags["right"] == "correct"
    assert tags["left"] == "opposite"
    assert tags["up"] == tags["down"] == "perpendicular"
    assert tags["does_not_move"] == "not_moving"
    assert sorted(mcq.option_tags).count("correct") == 1


def test_option_tags_for_a_static_answer():
    """Nothing is "opposite" to standing still, so the tags carry compass names."""
    mcq = qa.build_questions(build_spec(velocity=(0.0, 0.0), is_static=True))[0]
    tags = dict(zip(mcq.options, mcq.option_tags))
    assert tags["does_not_move"] == "correct"
    assert {tags[d] for d in ("right", "left", "up", "down")} == {"right", "left", "up", "down"}


def test_rotations_are_circular_shifts(questions):
    mcq = questions[0]
    base = mcq.rotations[0]
    assert len(mcq.rotations) == 5
    for r, rot in enumerate(mcq.rotations):
        assert rot == base[r:] + base[:r]
    assert len({tuple(r) for r in mcq.rotations}) == 5


def test_answer_letter_tracks_the_rotation(questions):
    mcq = questions[0]
    for r in range(5):
        letter = mcq.answer_letter(r)
        idx = "ABCDE".index(letter)
        assert mcq.rotations[r][idx] == mcq.answer_label


def test_questions_are_deterministic_in_the_seed(moving):
    a = qa.build_questions(moving)[0]
    b = qa.build_questions(moving)[0]
    assert a.prompt == b.prompt and a.options == b.options


def test_different_seeds_give_different_option_orders():
    orders = {qa.build_questions(build_spec(seed=s, velocity=(58.0, 0.0)))[0].options
              for s in range(30)}
    assert len(orders) > 1


# --------------------------------------------------------------------- grading


def test_mcq_correct_by_letter_and_by_text(questions):
    mcq = questions[0]
    assert qa.grade(mcq, mcq.answer_letter(0), 0) == "correct"
    assert qa.grade(mcq, "It moves to the right", 0) == "correct"
    assert qa.grade(mcq, f"The answer is {mcq.answer_letter(0)}.", 0) == "correct"


def test_mcq_wrong(questions):
    mcq = questions[0]
    wrong = "A" if mcq.answer_letter(0) != "A" else "B"
    assert qa.grade(mcq, wrong, 0) == "wrong"
    assert qa.grade(mcq, "it moves to the left", 0) == "wrong"


def test_mcq_multiple_matches_is_parse_fail(questions):
    mcq = questions[0]
    assert qa.grade(mcq, "I think A or C", 0) == "parse_fail"
    assert qa.grade(mcq, "either left or right", 0) == "parse_fail"


def test_mcq_no_match_is_parse_fail(questions):
    assert qa.grade(questions[0], "a purple triangle", 0) == "parse_fail"
    assert qa.grade(questions[0], "", 0) == "parse_fail"
    assert qa.grade(questions[0], None, 0) == "parse_fail"


def test_option_letters_survive_the_forms_an_answer_takes():
    for text in ("D", "D.", "(D)", "**D**", "Answer: D", "D) it moves right"):
        assert qa._letters_in_text(text, 5) == {"D"}, text
    # 'A' must keep working as an answer -- the article rule below must not eat it.
    for text in ("A", "A.", "(A)", "The answer is A", "A. It does not move"):
        assert qa._letters_in_text(text, 5) == {"A"}, text
    assert qa._letters_in_text("I think D, but maybe B.", 5) == {"B", "D"}


def test_the_english_article_is_not_read_as_option_a():
    """'A' is a word as well as an option letter; B-E are not."""
    for text in ("A yellow circle moves to the right.",
                 "A red square drifts upward.",
                 "A moving object goes left.",
                 "A orange shape shifts down."):     # 'orange' must not read as 'or'
        assert qa._letters_in_text(text, 5) == set(), text
    # An article introduces a noun phrase, never a connective, so these stay choices.
    assert qa._letters_in_text("I think A or C", 5) == {"A", "C"}
    assert qa._letters_in_text("A and B both fit", 5) == {"A", "B"}


def test_open_grading_paths(questions):
    opn = questions[1]
    assert qa.grade(opn, "moves right") == "correct"
    assert qa.grade(opn, "it drifts rightward across the frame") == "correct"
    assert qa.grade(opn, "it goes left") == "wrong"
    assert qa.grade(opn, "stationary") == "wrong"
    assert qa.grade(opn, "hard to tell") == "parse_fail"


def test_answer_channel_reports_how_the_grade_was_reached(questions):
    """Instrumentation for a known softness: an MCQ answered in prose still scores."""
    mcq = questions[0]
    letter = "ABCDE"[mcq.rotations[0].index("right")]
    assert qa.answer_channel(mcq, letter, 0) == "letter"
    assert qa.answer_channel(mcq, "It moves to the right.", 0) == "phrase"
    assert qa.answer_channel(mcq, f"{letter}. It moves to the right", 0) == "both"
    assert qa.answer_channel(mcq, "purple triangle", 0) == "none"
    assert qa.answer_channel(mcq, None, 0) == "none"
    # Letter and prose naming different options: unscoreable, and told apart from
    # naming nothing at all.
    wrong_letter = "ABCDE"[mcq.rotations[0].index("up")]
    assert qa.answer_channel(mcq, f"{wrong_letter}. It moves to the right", 0) == "conflict"


def test_answer_channel_never_changes_a_grade(questions):
    mcq = questions[0]
    letter = "ABCDE"[mcq.rotations[0].index("right")]
    for text in (letter, "It moves to the right.", "purple triangle", None):
        before = qa.grade(mcq, text, 0)
        qa.answer_channel(mcq, text, 0)
        assert qa.grade(mcq, text, 0) == before


def test_ambiguous_phrasing_is_parse_fail_not_a_guess(questions):
    """Leftmost-longest matching keeps a confusing answer from reading as confident."""
    assert qa.grade(questions[1], "not moving right") == "parse_fail"


def test_static_answer_grades_against_the_static_label():
    opn = qa.build_questions(build_spec(velocity=(0.0, 0.0), is_static=True))[1]
    assert qa.grade(opn, "it does not move") == "correct"
    assert qa.grade(opn, "stationary") == "correct"
    assert qa.grade(opn, "moves up") == "wrong"


# ---------------------------------------------------------- circular scoring


def test_circular_requires_every_rotation(questions):
    mcq = questions[0]
    allright = [mcq.answer_letter(r) for r in range(5)]
    assert qa.grade_circular(mcq, allright) == "correct"


def test_circular_rejects_a_fixed_option_position(questions):
    """Answering "B" every time cannot survive rotation -- that is the whole point."""
    assert qa.grade_circular(questions[0], ["B"] * 5) == "wrong"


def test_circular_rejects_one_slip(questions):
    mcq = questions[0]
    answers = [mcq.answer_letter(r) for r in range(5)]
    answers[2] = "A" if answers[2] != "A" else "B"
    assert qa.grade_circular(mcq, answers) == "wrong"


def test_circular_propagates_parse_fail(questions):
    mcq = questions[0]
    answers = [mcq.answer_letter(r) for r in range(5)]
    answers[1] = "no idea"
    assert qa.grade_circular(mcq, answers) == "parse_fail"


def test_circular_requires_one_response_per_rotation(questions):
    with pytest.raises(ValueError):
        qa.grade_circular(questions[0], ["A", "B"])
