"""QA compiler: spec -> questions with code-computed answers, plus grading.

This is the layer that turns the numbers ``state.py`` produces into the discrete
answers a solver is scored against. It never looks at rendered pixels; the renderer
and this module are siblings that both read the spec and never talk to each other.

A question is described as a chain of atomic operations rather than a bespoke
function, so later question types (turn counting, per-moment direction, position
under occlusion) are new chains rather than new plumbing:

    ("window", "first_last") -> ("displacement", "obj1") -> ("to_label_5", None)

The PoC registers two fixed chains. This is deliberately not a DSL -- there is no
parser and no user-supplied chain; the ops are a small closed registry.

Answers are computed over the **sampled window** [0.2s, 3.7s] via
``net_displacement_sampled``, never the whole clip, so ground truth can never
describe motion that never appeared on screen.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Config, load_config
from .spec import Spec, derive_rng
from .state import net_displacement_sampled

_HERE = Path(__file__).resolve().parent
PHRASE_BANK_PATH = _HERE / "phrase_bank.json"
SYNONYMS_PATH = _HERE / "synonyms.json"

#: The five answers. Order is fixed and is the canonical label order everywhere.
LABELS: tuple[str, ...] = ("right", "left", "up", "down", "does_not_move")
DIRECTION9_LABELS: tuple[str, ...] = (
    "right", "up_right", "up", "up_left", "left",
    "down_left", "down", "down_right", "does_not_move",
)
LABEL_VOCABS = {"legacy": LABELS, "direction9": DIRECTION9_LABELS}

OPTION_TEXT: dict[str, str] = {
    "right": "It moves to the right",
    "up_right": "It moves up and to the right",
    "left": "It moves to the left",
    "up": "It moves up",
    "up_left": "It moves up and to the left",
    "down": "It moves down",
    "down_left": "It moves down and to the left",
    "down_right": "It moves down and to the right",
    "does_not_move": "It does not move",
}

_OPPOSITE = {"right": "left", "left": "right", "up": "down", "down": "up"}
_OPPOSITE.update({
    "up_right": "down_left", "down_left": "up_right",
    "up_left": "down_right", "down_right": "up_left",
})
_LETTERS = "ABCDE"


# --------------------------------------------------------------- label from numbers


def direction_label_5(dx: float, dy: float, static_threshold: float) -> str:
    """Map a displacement to one of the five answers.

    ``dy`` grows downward (screen convention), so positive ``dy`` is "down".

    Raises ValueError on a near-diagonal displacement. The current knobs move along
    exactly one axis, so a diagonal means something upstream is wrong -- failing
    loudly here is much better than silently rounding it to the nearest axis and
    teaching the solver a wrong answer.
    """
    ax, ay = abs(float(dx)), abs(float(dy))
    if max(ax, ay) < static_threshold:
        return "does_not_move"
    if ax > 0.0 and ay > 0.0:
        ratio = ax / ay
        if 0.83 <= ratio <= 1.2:
            raise ValueError(
                f"ambiguous diagonal displacement dx={dx!r} dy={dy!r} "
                f"(|dx|/|dy|={ratio:.3f} within [0.83, 1.2]); the PoC knobs move along "
                "one axis, so this indicates an upstream bug"
            )
    if ax >= ay:
        return "right" if dx > 0 else "left"
    return "down" if dy > 0 else "up"


def direction_label_9(dx: float, dy: float, static_threshold: float) -> str:
    """Map a displacement to the nearest of eight compass directions or static."""
    import math
    dx, dy = float(dx), float(dy)
    if math.hypot(dx, dy) < static_threshold:
        return "does_not_move"
    # Screen y is downward.  atan2(-dy, dx) therefore has mathematical compass
    # orientation; rounding into 45-degree sectors exactly recovers generated
    # unit vectors without collapsing diagonals into cardinal classes.
    sector = int(round(math.atan2(-dy, dx) / (math.pi / 4.0))) % 8
    return (
        "right", "up_right", "up", "up_left", "left",
        "down_left", "down", "down_right",
    )[sector]


def answer_label(spec: Spec, cfg: Config | None = None, object_id: str = "obj1",
                 direction_vocab: str = "legacy") -> str:
    """The ground-truth answer for the direction questions.

    ``meta.is_static`` wins outright: a spec tagged static is answered
    ``does_not_move`` without consulting the arithmetic, so the tag and the answer
    can never disagree.
    """
    cfg = cfg or load_config()
    if spec.meta.is_static:
        return "does_not_move"
    dx, dy = net_displacement_sampled(spec, object_id)
    if direction_vocab == "direction9":
        return direction_label_9(dx, dy, cfg.static_threshold)
    if direction_vocab != "legacy":
        raise ValueError(f"unknown direction vocabulary {direction_vocab!r}")
    return direction_label_5(dx, dy, cfg.static_threshold)


# ------------------------------------------------------------------- the op chain


def _op_window(ctx: dict, arg: Any) -> dict:
    if arg != "first_last":
        raise ValueError(f"unknown window {arg!r}")
    ctx["window"] = arg
    return ctx


def _op_displacement(ctx: dict, arg: Any) -> dict:
    if ctx.get("window") != "first_last":
        raise ValueError("displacement needs a window op first")
    ctx["value"] = net_displacement_sampled(ctx["spec"], arg or "obj1")
    ctx["object_id"] = arg or "obj1"
    return ctx


def _op_to_label_5(ctx: dict, arg: Any) -> dict:
    ctx["value"] = answer_label(ctx["spec"], ctx["cfg"], ctx.get("object_id", "obj1"))
    return ctx


_OPS = {
    "window": _op_window,
    "displacement": _op_displacement,
    "to_label_5": _op_to_label_5,
}

CHAIN_DIRECTION: tuple[tuple[str, Any], ...] = (
    ("window", "first_last"),
    ("displacement", "obj1"),
    ("to_label_5", None),
)


def run_chain(spec: Spec, chain, cfg: Config | None = None) -> Any:
    ctx: dict = {"spec": spec, "cfg": cfg or load_config()}
    for op, arg in chain:
        ctx = _OPS[op](ctx, arg)
    return ctx["value"]


# ------------------------------------------------------------------ phrase / lexicon


def load_phrase_bank(path: Path | str | None = None) -> dict[str, list[str]]:
    raw = json.loads(Path(path or PHRASE_BANK_PATH).read_text(encoding="utf-8"))
    return {k: v for k, v in raw.items() if not k.startswith("_")}


def load_synonyms(path: Path | str | None = None,
                  direction_vocab: str = "legacy") -> dict[str, list[str]]:
    """Surface forms per canonical label for one vocabulary.

    The legacy five-label dictionary is returned untouched for ``"legacy"`` so
    that grading of every pre-Direction9 run stays bit-identical. The four
    diagonal classes live in a separate block and are merged in only for
    ``"direction9"`` -- leftmost-longest matching means a shared dictionary
    would otherwise re-read "upper right" in a legacy open answer as up_right.
    """
    raw = json.loads(Path(path or SYNONYMS_PATH).read_text(encoding="utf-8"))
    if direction_vocab not in LABEL_VOCABS:
        raise ValueError(f"unknown direction_vocab {direction_vocab!r}")
    synonyms = dict(raw["labels"])
    if direction_vocab == "direction9":
        synonyms.update(raw["direction9_extra_labels"])
        missing = set(DIRECTION9_LABELS) - set(synonyms)
        if missing:
            raise ValueError(f"synonyms missing for direction9 labels {sorted(missing)}")
    return synonyms


def _question_vocab(question: "Question") -> str:
    return question.meta.get("direction_vocab", "legacy")


# ------------------------------------------------------------------------ questions


@dataclass(frozen=True)
class Question:
    qid: str
    qtype: str                       # "mcq" | "open"
    prompt: str
    answer_label: str
    chain: tuple = CHAIN_DIRECTION
    #: MCQ only. Labels in presentation order for rotation 0.
    options: tuple[str, ...] = ()
    #: MCQ only. Per-option relationship to the answer, aligned with ``options``.
    option_tags: tuple[str, ...] = ()
    #: MCQ only. All five circular shifts, so option position can be controlled for.
    rotations: tuple[tuple[str, ...], ...] = ()
    meta: dict = field(default_factory=dict)

    def option_texts(self, rotation: int = 0) -> tuple[str, ...]:
        return tuple(OPTION_TEXT[k] for k in self.rotations[rotation])

    def answer_letter(self, rotation: int = 0) -> str:
        return _LETTERS[self.rotations[rotation].index(self.answer_label)]

    def rendered_options(self, rotation: int = 0) -> str:
        return "\n".join(
            f"{_LETTERS[i]}. {t}" for i, t in enumerate(self.option_texts(rotation))
        )


def _option_tag(label: str, answer: str) -> str:
    if label == answer:
        return "correct"
    if answer == "does_not_move":
        # Every direction is wrong here and none is "opposite" to standing still,
        # so the tag carries the compass name instead.
        return label
    if label == "does_not_move":
        return "not_moving"
    if label == _OPPOSITE[answer]:
        return "opposite"
    return "perpendicular"


def build_questions(spec: Spec, cfg: Config | None = None,
                    direction_vocab: str = "legacy") -> list[Question]:
    """The two fixed PoC questions for a spec. Deterministic in ``spec.seed``."""
    cfg = cfg or load_config()
    answer = answer_label(spec, cfg, direction_vocab=direction_vocab)
    bank = load_phrase_bank()
    rng = derive_rng(spec.seed, "qa")

    labels = LABEL_VOCABS[direction_vocab]
    if direction_vocab == "direction9":
        option_rng = derive_rng(spec.seed, "direction9_options")
        distractors = [label for label in labels if label != answer]
        option_rng.shuffle(distractors)
        order = distractors[:4] + [answer]
    else:
        option_rng = rng
        order = list(labels)
    for i in range(len(order) - 1, 0, -1):          # explicit Fisher-Yates
        j = int(option_rng.integers(0, i + 1))
        order[i], order[j] = order[j], order[i]
    options = tuple(order)
    rotations = tuple(options[r:] + options[:r] for r in range(len(options)))

    mcq_phrase = bank["direction_mcq"][int(rng.integers(0, len(bank["direction_mcq"])))]
    open_phrase = bank["direction_open"][int(rng.integers(0, len(bank["direction_open"])))]

    return [
        Question(
            qid="direction_mcq", qtype="mcq", prompt=mcq_phrase, answer_label=answer,
            options=options,
            option_tags=tuple(_option_tag(k, answer) for k in options),
            rotations=rotations,
            meta={"n_rotations": len(rotations), "direction_vocab": direction_vocab},
        ),
        Question(
            qid="direction_open", qtype="open", prompt=open_phrase, answer_label=answer,
            meta={"direction_vocab": direction_vocab},
        ),
    ]


# -------------------------------------------------------------------------- grading

_PUNCT = re.compile(r"[^\w\s]+")
_WS = re.compile(r"\s+")


def _normalise(text: str) -> str:
    return _WS.sub(" ", _PUNCT.sub(" ", str(text).lower()).replace("_", " ")).strip()


def _phrase_matcher(synonyms: dict[str, list[str]]):
    """Leftmost-longest matcher over every surface form.

    Scanning left to right and taking the longest phrase that starts at each position
    is what makes "not moving right" ambiguous rather than confidently rightward.
    Picking globally-longest-first instead would let "moving right" swallow the text
    before "not moving" ever got a chance, turning a confusing answer into a
    confident wrong one. Regex alternation tries branches in order, so sorting the
    branches longest-first gives longest-match-at-this-position, and ``finditer``
    supplies the left-to-right, non-overlapping scan.
    """
    lookup = {}
    for label, phrases in synonyms.items():
        for phrase in phrases:
            lookup[_normalise(phrase)] = label
    branches = sorted(lookup, key=len, reverse=True)
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(p) for p in branches) + r")\b")
    return pattern, lookup


def _labels_in_text(text: str, synonyms: dict[str, list[str]]) -> set[str]:
    """Canonical labels whose surface forms appear in the response."""
    pattern, lookup = _phrase_matcher(synonyms)
    return {lookup[m.group(0)] for m in pattern.finditer(_normalise(text))}


#: ``A`` followed by a lowercase word is the English article, not a choice -- except
#: before a connective, which an article never introduces but "A or C" does.
_ARTICLE_A = re.compile(r"\s+(?!(?:or|and|but|nor|then|vs|versus)\b)[a-z]")


def _letters_in_text(text: str, n_options: int) -> set[str]:
    """Option letters chosen in the response.

    A letter counts when no letter abuts it, which reads ``D``, ``D.``, ``(D)``,
    ``**D**`` and ``Answer: D`` as choices while ignoring the ``D`` inside a word.

    ``A`` needs one rule more, because it is also the English article: without it
    "A yellow circle moves right" scores as choosing option A. Rejecting ``A`` when
    a lowercase word follows drops the article while keeping every form an answer
    actually takes -- ``A``, ``A.``, ``(A)``, ``A, but maybe B``, and ``A`` ending
    the response. Connectives are the exception the rule needs: an article
    introduces a noun phrase and never "or", so "A or C" stays two choices and
    stays ``parse_fail``. B-E are not English words and need no guard. Lowercase
    letters are not matched at all for the same reason, which does lose a bare
    ``d`` as an answer: matching lowercase would find an article "a" in nearly
    every prose response, which is far worse than losing one terse reply.

    This filters, it does not guarantee. ``grade`` unions these letters with the
    phrases found in the same response and refuses to score when the two name
    different options, so a stray match degrades to ``parse_fail`` rather than to
    a confidently wrong answer.
    """
    valid = set(_LETTERS[:n_options])
    text = str(text)
    out: set[str] = set()
    for m in re.finditer(r"(?<![A-Za-z])([A-E])(?![A-Za-z])", text):
        c = m.group(1)
        if c not in valid:
            continue
        if c == "A" and _ARTICLE_A.match(text, m.end()):
            continue
        out.add(c)
    return out


def _channels(question: Question, raw_response: str, rotation: int,
              synonyms: dict[str, list[str]]) -> tuple[set[str], set[str]]:
    """The options each channel names, as canonical labels.

    Both channels have to speak labels rather than letters for the union in
    ``grade`` to mean anything, so letters are mapped through this rotation's order
    before they are returned. Shared with ``answer_channel`` so the two cannot drift.
    """
    if question.qtype != "mcq":
        return set(), _labels_in_text(raw_response, synonyms)
    order = question.rotations[rotation]
    by_letter = {order[_LETTERS.index(c)]
                 for c in _letters_in_text(raw_response, len(order))}
    return by_letter, _labels_in_text(raw_response, synonyms) & set(order)


def answer_channel(question: Question, raw_response: str, rotation: int = 0) -> str:
    """Which channel decided the grade. Instrumentation only -- never grades.

    ``"letter"`` | ``"phrase"`` | ``"both"`` | ``"conflict"`` | ``"none"``.

    The one worth watching is ``"phrase"``: an MCQ answered in prose with no option
    letter at all. ``grade`` currently credits those, which quietly makes the MCQ
    part open-ended and compresses the MCQ-minus-open gap the probe reports. How
    much that matters depends entirely on how often it happens, and nothing recorded
    it -- ``parse_fail`` counts responses that could not be read, not the route by
    which the readable ones were read. Measure first, then decide whether the MCQ
    should demand a letter.

    ``conflict`` and ``none`` split ``parse_fail`` into its two causes: naming two
    different options, versus naming none.
    """
    if raw_response is None:
        return "none"
    by_letter, by_phrase = _channels(
        question, raw_response, rotation,
        load_synonyms(direction_vocab=_question_vocab(question)))
    picked = by_letter | by_phrase
    if len(picked) != 1:
        return "conflict" if picked else "none"
    if by_letter and by_phrase:
        return "both"
    return "letter" if by_letter else "phrase"


def grade(question: Question, raw_response: str, rotation: int = 0) -> str:
    """``"correct" | "wrong" | "parse_fail"``. Shared by training and evaluation.

    ``parse_fail`` is a distinct outcome from ``wrong`` on purpose: it says the
    response could not be read, which is a formatting failure, not a claim about the
    motion. Collapsing the two would let prompt problems look like reasoning errors.
    """
    synonyms = load_synonyms(direction_vocab=_question_vocab(question))
    if raw_response is None:
        return "parse_fail"

    if question.qtype == "mcq":
        by_letter, by_phrase = _channels(question, raw_response, rotation, synonyms)
        picked = by_letter | by_phrase
        if len(picked) != 1:
            return "parse_fail"      # nothing found, or two different options named
        return "correct" if picked.pop() == question.answer_label else "wrong"

    picked = _labels_in_text(raw_response, synonyms)
    if len(picked) != 1:
        return "parse_fail"
    return "correct" if picked.pop() == question.answer_label else "wrong"


def grade_circular(question: Question, responses) -> str:
    """Strict circular scoring: correct only if every rotation is answered correctly.

    A model that has memorised an option position rather than read the motion will
    fail at least one rotation, so this refuses to credit it. ``responses`` must be
    one response per rotation.
    """
    if len(responses) != len(question.rotations):
        raise ValueError(
            f"expected {len(question.rotations)} responses, got {len(responses)}")
    grades = [grade(question, r, rotation=i) for i, r in enumerate(responses)]
    if any(g == "parse_fail" for g in grades):
        return "parse_fail"
    return "correct" if all(g == "correct" for g in grades) else "wrong"
