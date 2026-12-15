"""Prompt construction for the solver and the proposer.

Kept in one place and free of model-specific formatting so the same text can be sent
to any backend. Nothing here consults ``state()`` or the answer -- a prompt that knew
the answer could leak it.
"""

from __future__ import annotations

import json
from typing import Any

from .config import Config, load_config
from .knobs import BACKGROUNDS, DIRECTIONS, DIRECTION_VOCABS, FOREGROUNDS
from .qa import Question

SOLVE_ROLE = (
    "You are looking at eight frames sampled in order from a short video. "
    "They are evenly spaced in time, half a second apart, and show the same scene. "
    "One object is present. Judge only what the frames show."
)

#: Constrains the answer's *vocabulary* without listing the five option strings.
#: The distinction matters: handing over the option texts would turn this into a
#: disguised multiple choice and destroy the MCQ-minus-open gap R0 measures, but
#: saying nothing about vocabulary produces answers like "moves toward the centre
#: of the frame" -- not wrong, just unscoreable, which inflates parse_fail and would
#: read as difficulty. Naming the axis and the standing-still case is the minimum
#: that makes an answer gradeable while still requiring the model to produce it
#: rather than select it.
#: "stays in place" rather than the option's own wording, so no MCQ option string is
#: reproduced here verbatim; both forms are in synonyms.json, so either grades.
_OPEN_FORMAT = (
    "Answer on a single line with a direction along one axis of the frame, "
    "or say that it stays in place. "
    "Answer relative to the frame, not to any object in the scene. "
    "Do not explain and do not describe anything else."
)

_MCQ_FORMAT = (
    "Answer on a single line with one option letter and nothing else."
)


#: The one token the CoT contract asks for. Everything before it is the explanation;
#: whatever follows it is handed to motionworld.qa.grade -- the SAME grader direct mode
#: uses, so "C", "C. It moves to the left", "(C)" and a bare direction phrase all read
#: the way they already do, and "C. It moves to the right" is the same conflict it
#: already is. The tag only says WHERE to look. It does not change what counts as an
#: answer, which is what keeps solver_cot=True/False comparable.
#:
#: No closing tag and no <think> envelope, on evidence rather than taste. Three smoke
#: runs on Qwen3-VL-2B (jobs 213231/213252/213257, 16 samples each at the training
#: temperature): asked for <think>..</think><answer>X</answer>, the model opened <think>
#: 0/16 times even with worked examples, and with the opening tag PREFILLED into the
#: assistant turn it still failed to CLOSE it 10/16 times -- it writes the explanation
#: and never decides it is finished. The full envelope graded 3 of 32 responses; "find
#: <answer>, grade what follows" graded 15 of 32, i.e. every response that contained
#: the tag at all. </think> was the bottleneck and </answer> would be a second one;
#: neither contributes a character to the grade, so neither is required.
SOLVER_ANSWER_TAG = "<answer>"

#: Worked examples, not decoration: zero-shot the 2B ignored the tag instruction in
#: 16/16 samples; three examples moved <answer> adoption to 9/16 (job 213252). They
#: show exactly the shape asked for -- explanation, newline, tag, letter -- and stop
#: there, so the model is not taught a closing token the grader never needs.
#:
#: Three constraints shaped them:
#:   * They must not leak. Like everything else in this module they never consult the
#:     spec or the answer; they describe other, unrelated videos.
#:   * Their letters differ (B, D, A). Three examples all answering C would hand the
#:     model a position prior, which is exactly the shortcut the rotation machinery and
#:     shortcut.py exist to stamp out. Because qa.build_questions shuffles the options
#:     per spec, an example's letter will often contradict the letter the live options
#:     give that motion, so the framing line says outright that the examples had their
#:     own orderings -- otherwise the model is shown what looks like three wrong answers
#:     and has no reason to trust the format they demonstrate.
#:   * Their motions differ (horizontal, vertical, stationary). The 2B already
#:     over-predicts "does not move"; examples weighted toward one outcome would deepen
#:     a bias the run is trying to measure.
#: Each is one sentence carrying both cue types, so the length being modelled is the
#: length being asked for.
_SOLVER_COT_EXAMPLES = (
    "Examples of the required shape. Each is a different video that had its own "
    "option ordering, so an example's letter says nothing about which letter the "
    "options above assign to that motion -- copy the shape of the reply, not its "
    "answer:\n"
    "The shape sits near the top edge in every frame, while its distance from the "
    f"left edge grows steadily from the first frame to the last.\n{SOLVER_ANSWER_TAG}B\n"
    "In the first frame the object is close to the bottom of the frame, and by the "
    "last frame it has risen to the upper half with its horizontal position "
    f"unchanged.\n{SOLVER_ANSWER_TAG}D\n"
    "The object stays in the middle of the frame, and its distance to each edge is "
    f"the same in the first frame as in the last.\n{SOLVER_ANSWER_TAG}A"
)

_SOLVER_COT_FORMAT = (
    "Read the question and options carefully. First give a concise 1–3 sentence "
    "explanation identifying at least one spatial cue (where the object is relative "
    "to the frame) and at least one temporal cue (how its position changes or stays "
    "the same across frames). Use only visible evidence. Then, on a new line, write "
    f"{SOLVER_ANSWER_TAG} followed immediately by the single option letter "
    f"(A, B, C, D, or E), like {SOLVER_ANSWER_TAG}C. Write nothing after the letter.\n\n"
    f"{_SOLVER_COT_EXAMPLES}\n\n"
    "Now answer the question above in that exact shape. Do not copy the examples' "
    "letters or motions; judge this video's frames."
)


def solve_prompt(question: Question, rotation: int = 0, *, solver_cot: bool = False) -> str:
    """The text sent alongside the eight frames."""
    if question.qtype == "mcq":
        return (
            f"{SOLVE_ROLE}\n\n"
            f"{question.prompt}\n\n"
            f"{question.rendered_options(rotation)}\n\n"
            f"{_SOLVER_COT_FORMAT if solver_cot else _MCQ_FORMAT}"
        )
    return f"{SOLVE_ROLE}\n\n{question.prompt}\n\n{_OPEN_FORMAT}"


# ------------------------------------------------------------------- proposer

_PROPOSE_ROLE = (
    "You design short synthetic videos that test whether a vision model can read "
    "the direction an object moves. Each video is defined by a small set of knobs."
)


#: What the appearance values mean, for a proposer that has only ever seen the
#: words. `cutout` and `real_crop` name things the model cannot infer: nothing in
#: the prompt says whether a cutout is a shape or a photograph, and the reference
#: block is knob JSON, never pixels. Measured consequence -- real_crop was 38% of
#: arm2's seed buffer and 0.05% of its buffer by step 600, and cutout was 0% at
#: both ends (it was absent from the seed draw until 2026-08-12).
#:
#: DESCRIPTION ONLY, deliberately. The axis is synthetic-vs-photographic and
#: nothing here says which is harder or which to prefer. Saying either would hand
#: the proposer the thing the reward is supposed to teach it, and the open
#: question -- whether this structure finds the hard region on its own -- stops
#: being measurable the moment the prompt answers it.
#:
#: The parenthesised examples are real: the texture kinds are knobs.TEXTURE_KINDS,
#: the cutouts are COCO categories and the scenes are Places365 categories that
#: exist in the registry. Inventing examples would have the proposer reach for
#: values that are not there.
_KNOB_GLOSSARY_FG = (
    " -- circle, square and triangle draw a solid shape in one colour; cutout "
    "pastes a real object photographed on its own, such as a bicycle, a bird or "
    "a suitcase"
)
#: The shapebias vocabulary has no cutout, so the legacy glossary would describe
#: a value the proposer cannot pick. Same description-only stance as above.
_KNOB_GLOSSARY_FG_SHAPEBIAS = (
    " -- each draws a solid shape in one colour; the diamond is a square standing "
    "on a corner, the pentagon points upward"
)
_KNOB_GLOSSARY_FG_SHAPE9 = (
    " -- each draws a solid shape in one colour: circle, square, apex-up "
    "triangle, diamond, apex-up pentagon, horizontal oval, plus-shaped cross, "
    "five-point star, or upright heart"
)


def _fg_glossary(foregrounds: tuple[str, ...]) -> str:
    if "cutout" in foregrounds:
        return _KNOB_GLOSSARY_FG
    return _KNOB_GLOSSARY_FG_SHAPE9 if len(foregrounds) == 9 \
        else _KNOB_GLOSSARY_FG_SHAPEBIAS
_KNOB_GLOSSARY_BG = (
    " -- plain is a flat grey field; texture is a generated pattern (stripes, "
    "checkerboard, dot grid or gradient); real_crop is a photograph of a real "
    "scene, such as a kitchen, a ski slope or a train interior"
)


def _knob_contract(
    cfg: Config, knob_glossary: bool = False,
    foregrounds: tuple[str, ...] = FOREGROUNDS,
    direction_vocab: str = "legacy",
) -> str:
    """The rules a proposal must satisfy, stated once.

    These are the documented generator constraints, not hints about any answer. A
    proposer that does not know the speed band or the margin wastes most of its
    budget on specs the validator rejects for arithmetic it could not have guessed.

    ``knob_glossary`` adds _KNOB_GLOSSARY_* to the two appearance keys. Off by
    default because it changes the proposer's input, and every run measured so far
    -- including the arm2 job still running -- was proposed without it.
    """
    fg_gloss = _fg_glossary(foregrounds) if knob_glossary else ""
    bg_gloss = _KNOB_GLOSSARY_BG if knob_glossary else ""
    if direction_vocab == "direction9":
        start_contract = (
            '  "start_along":  number in [0, 1] -- x fraction within the legal x '
            'interval for the whole trajectory; 0 is left, 1 is right\n'
            '  "start_across": number in [0, 1] -- y fraction within the legal y '
            'interval for the whole trajectory; 0 is top, 1 is bottom. These '
            'meanings are identical for every direction and for static clips\n')
    else:
        start_contract = (
            '  "start_along":  number in [0, 1] -- where along its path the object '
            'begins. 0 is as far back as it can start, 1 is as far forward as it can '
            'and still have room to finish. 0.5 is the middle of that range\n'
            '  "start_across": number in [0, 1] -- position on the other axis, 0 to 1 '
            'across the usable width\n')
    return (
        "Emit a single JSON object with exactly these keys:\n"
        f'  "direction":  one of {list(DIRECTION_VOCABS[direction_vocab])}, '
        'or null when "is_static" is true\n'
        f'  "speed_pct":  number in [{cfg.speed_pct_min}, {cfg.speed_pct_max}] -- how far '
        "the object moves between neighbouring frames, as a percentage of frame width\n"
        f'  "size_px":    number in [{cfg.size_px_min}, {cfg.size_px_max}] -- radius of the '
        "object\n"
        f"{start_contract}"
        f'  "foreground": one of {list(foregrounds)}{fg_gloss}\n'
        f'  "background": one of {list(BACKGROUNDS)}{bg_gloss}\n'
        '  "is_static":  true or false\n'
        "\n"
        "Constraints the video must satisfy, or it is discarded:\n"
        f"  - The object must stay at least {cfg.margin_px} pixels inside every edge for "
        "the whole 4 second clip.\n"
        # The position knobs are fractions of an already-legal interval, and that
        # is the third answer to a question two earlier versions got wrong. Giving
        # only the rightward example ("x below 100") had the proposer generalise it
        # to "x should be small" for every direction; giving worked coordinates for
        # all four had it copy them verbatim, 721 proposals collapsing to 44 distinct
        # (direction, start) pairs, which made position a perfect lookup table for
        # the answer. Giving the formula instead had it apply the rule on x and
        # ignore it on y, so 199 of 200 "up" proposals breached the margin; naming
        # the start side in words fixed the direction but the word "edge" was taken
        # literally and acceptance halved.
        #
        # None of that reasoning has anything to do with how hard a clip is to
        # answer, so the code now owns it. What the proposer still owns is the part
        # that does bear on difficulty: how far along its run the object starts.
        #
        # A third bullet used to warn that a fast, large object may have no room
        # to travel at all. True at the 5-9% speed band it was written for,
        # unreachable at 3-7%: the worst in-range combination still has a 50px
        # start interval, measured with start_ranges over every foreground x
        # direction. A warning about a rejection that cannot happen only buys
        # self-censorship in the fast-large corner, so it is gone. (Ported from
        # main, where loop_r0's selfcheck asserts the every-combination-is-feasible
        # premise at startup and refuses to run if a future band breaks it.)
        '  - "start_along" and "start_across" are positions inside the range that is '
        "already legal for this direction, speed and size, so any value in [0, 1] "
        "keeps the object on screen with its margin intact. You do not need to work "
        "out coordinates, which side to begin on, or which way an axis points. "
        "Values outside [0, 1] are not clamped -- they fall outside the legal "
        "range and the video is discarded.\n"
        "  - The object must be clearly visible against the background.\n"
        '  - If "is_static" is true the object must not move at all.\n'
        "\n"
        "Choose fresh numbers. Do not reuse the values from the videos listed above, "
        "and vary speed, size and position between proposals -- a set of videos that "
        "all share a few values teaches nothing, however well each one is judged.\n"
        "\n"
        "Reply with the JSON object only. No prose, no code fences."
    )


#: References shown per proposer prompt. AZR uses 6; sampled uniformly, never by
#: recency -- they report recency-weighted sampling showing signs of collapse.
N_REFS = 6


# ---- ARM2 prompt-comparison experiment (shapebias) --------------------------
#: Heading used when the reference block is replaced by the PREVIOUS step's own
#: proposals with their measured solver accuracy (the "feedback" arms). The
#: r_bar lines are forced ON in that block regardless of ``show_r_bar``: showing
#: the measured accuracy is the arm's definition, not a display preference.
_FEEDBACK_HEADING = (
    "Here are the videos you designed in the previous step, with the fraction "
    "of attempts the solver answered correctly:")

#: Arm sentences come in two variants each because the treatment must apply
#: from step 1, when there are no previous results to refer to. The
#: no-feedback variants therefore must not say "the results above".
#: Bias-Given names the shape-shortcut *possibility* only -- never the mapping,
#: which shape combinations to build, balance instructions, or counterfactual
#: recipes. Find-Bias must not contain the word "shape" in either variant.
FEEDBACK_NOTE_BIAS_GIVEN = (
    "The solver may be reading the moving object's shape rather than the "
    "direction it actually moves. Use the results above to design videos that "
    "improve its reading of the actual motion.")
NOFEEDBACK_NOTE_BIAS_GIVEN = (
    "The solver may be reading the moving object's shape rather than the "
    "direction it actually moves. Design videos that test and reduce this "
    "weakness.")
FEEDBACK_NOTE_FIND_BIAS = (
    "Look across the results above for conditions that keep appearing when "
    "the solver answers incorrectly. Design videos that test and reduce that "
    "suspected weakness, without assuming in advance which condition matters.")
NOFEEDBACK_NOTE_FIND_BIAS = (
    "Design videos that actively test which visual or motion conditions cause "
    "the solver to fail. Vary conditions systematically and use the resulting "
    "evidence to identify and reduce a suspected weakness, without assuming "
    "in advance which condition matters.")


def _format_refs(refs: list[dict[str, Any]], show_r_bar: bool = True) -> str:
    """Render the reference block, or say plainly that there is nothing yet.

    An empty list under the heading "here are videos that have already been tried"
    reads as a truncated prompt: the model is told to expect examples and given
    none. The seeding stage means this should now only be hit on a cold start.

    ``show_r_bar=False`` prints the knobs alone, which is what AZR does -- its
    proposer prompts carry reference snippets with no measured difficulty
    attached. See ``propose_prompt`` for why that matters once the solve phase
    stops refreshing r_bar.
    """
    if not refs:
        return "(none yet -- this is the first video being designed.)"
    lines = []
    for i, r in enumerate(refs, 1):
        line = f"{i}. {json.dumps(r['knobs'], sort_keys=True)}"
        if show_r_bar:
            rbar = r.get("r_bar")
            rbar_txt = "unknown" if rbar is None else f"{float(rbar):.2f}"
            line += f"\n   solver success rate: {rbar_txt}"
        lines.append(line)
    return "\n".join(lines)


#: The start-side hint that used to live here is gone. It existed because the
#: proposer had to derive its own pixel coordinates and kept starting movers on the
#: wrong side; with "start_along" a fraction of an interval the code computes, there
#: is no side to get wrong, and telling it to "begin in the BOTTOM half" would now
#: contradict a knob where 0 already means "as far back as possible".
def target_instruction(target: dict[str, Any] | None) -> str:
    """The class this proposal must belong to, if the loop assigned one.

    Left to itself the proposer never proposed a static clip -- zero out of 721 --
    so one of the five answers was entirely absent from the self-play data, and the
    directions it did pick were lopsided. Assigning the class per proposal
    guarantees coverage while leaving what actually matters (speed, size, position,
    appearance, background) for the proposer to choose.

    """
    if not target:
        return ""
    if target.get("is_static"):
        return ("This particular video must be one where the object DOES NOT MOVE: "
                'set "is_static" to true and "direction" to null. A stationary object '
                "may begin anywhere, including the middle of the frame.\n\n")
    d = target.get("direction")
    if not d:
        return ""
    return (f'This particular video must move {d}: set "direction" to "{d}" and '
            '"is_static" to false.\n\n')


def propose_prompt(
    refs: list[dict[str, Any]], cfg: Config | None = None,
    target: dict[str, Any] | None = None,
    diversity_note: str | None = None,
    show_r_bar: bool = True,
    knob_glossary: bool = False,
    foregrounds: tuple[str, ...] = FOREGROUNDS,
    direction_vocab: str = "legacy",
    *,
    feedback: list[dict[str, Any]] | None = None,
    feedback_note: str | None = None,
) -> str:
    """Ask the proposer for one new video.

    ``refs`` are previous videos, optionally with their measured solver success
    rate ``r_bar``.

    THE BAND IS STILL 0.2-0.5 -- ``show_r_bar`` only decides whether the model is
    TOLD the number, not what the reward optimises. Keep this rationale: the band
    is deliberately not centred on 0.5. The proposer reward is ``1 - r_bar`` with
    a cliff at both ends, so on paper it wants the hardest video that is still
    occasionally solved. What stops it going all the way is that the proposer
    controls the true difficulty, not the measured rate: at very low difficulty
    the chance of all rollouts failing -- and the reward collapsing -- rises fast.
    Together those make the *expected* reward a tent peaking near 0.22 at
    ``n_rollouts=10`` (0.26 at 8). See ``rewards.proposer_reward``.

    ``show_r_bar=False`` drops the per-reference number AND swaps the numeric
    instruction for a qualitative one, because the two are one decision: with no
    measured rates in front of it the model cannot calibrate "0.2 to 0.5" against
    anything, so asking for a number it cannot observe is a prompt that argues
    with itself. AZR's own proposer prompts carry references without accuracies
    and ask for difficulty qualitatively.

    Why this is the better default once the solve phase runs one rollout per
    clip: r_bar then stops being refreshed (a single 0/1 would overwrite an
    8-10 sample estimate), so what the reference shows is frozen at proposal
    time. That staleness is not neutral noise -- the solver only improves, so an
    old r_bar always reads LOWER than the truth, and the model is told a clip was
    hard when it has since become easy. Designing "something about that hard"
    then produces something far too easy, which is precisely the failure already
    on record (right at r_bar 0.93, stationary at ~1.0).

    There used to be a second mode, "mutation", which asked for at most two fields
    changed on one of the references; half of every batch went through it. The split
    was ours rather than AZR's -- AZR proposes new tasks from references and has no
    edit-an-existing-one mode -- and once it was finally measured it did not pay:
    over 768 clips, generate landed 20.0% of them in the usable difficulty band
    against mutation's 13.6%, at the same acceptance rate. Removed rather than left
    switched off, since a mode nothing selects is a mode nothing maintains.
    """
    cfg = cfg or load_config()
    if show_r_bar:
        heading = ("Here are videos that have already been tried, with the fraction "
                   "of attempts the solver answered correctly:")
        difficulty = ("Design a new video whose success rate you expect to land "
                      "between 0.2 and 0.5. A video the solver always gets right "
                      "teaches nothing, and one it never gets right teaches "
                      "nothing either.")
    else:
        heading = "Here are videos that have already been tried:"
        difficulty = ("Design a new video that is challenging but still solvable. "
                      "A video the solver always gets right teaches nothing, and "
                      "one it never gets right teaches nothing either -- aim just "
                      "inside the edge of what it can do.")
    # ARM2 prompt-comparison: ``feedback`` swaps the reference block for the
    # previous step's own proposals with their measured rates (rates forced on
    # -- that is the arm's definition). The difficulty paragraph deliberately
    # keeps following ``show_r_bar``: changing it too would add a second
    # uncontrolled variable between arms. ``feedback_note`` is commentary on
    # the block, so it renders right after it, before the difficulty ask.
    # Both None -> the string is byte-identical to the pre-experiment prompt
    # (pinned by test_arm2_original_prompt_golden).
    if feedback:
        heading = _FEEDBACK_HEADING
        block = _format_refs(feedback, show_r_bar=True)
    else:
        block = _format_refs(refs, show_r_bar)
    return (
        f"{_PROPOSE_ROLE}\n\n"
        f"{heading}\n\n"
        f"{block}\n\n"
        + (feedback_note + "\n\n" if feedback_note else "")
        + f"{difficulty}\n\n"
        + (diversity_note + "\n\n" if diversity_note else "")
        + target_instruction(target) + _knob_contract(
            cfg, knob_glossary, foregrounds, direction_vocab)
    )


def parse_proposal(raw: str) -> dict[str, Any]:
    """Pull the knob object out of a model response.

    Tolerates a code fence or surrounding chatter by taking the first balanced JSON
    object, because a refusal to parse costs a whole proposal. Raises ValueError when
    there is no object at all -- the loop records that as a parse failure, which is a
    reported outcome rather than a crash.
    """
    if raw is None:
        raise ValueError("empty response")
    text = str(raw).strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in response")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                obj = json.loads(text[start : i + 1])
                if not isinstance(obj, dict):
                    raise ValueError("top-level JSON is not an object")
                return obj
    raise ValueError("unterminated JSON object")
