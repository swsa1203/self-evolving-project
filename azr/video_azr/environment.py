"""MotionEnvironment: the executor-seam replacement for Video-AZR.

Plays the role PythonExecutor/SandboxfusionExecutor play in AZR: validate a
proposal, produce the task artifact (here: rendered frames instead of executed
code), and grade solver answers. All motion/rendering logic is delegated to the
vendored ``motionworld`` package (never modified); this module only adapts its
API to the shapes the Video-AZR trainer and reward manager consume.

Gate mapping (plan.md §3 + user decisions):
  - gate A (``parse_fail``, reward -1): no JSON / missing knobs / KnobError
  - gate B (``rejected``, reward -0.5): motionworld validate() rejection
    (bounds / speed / contrast / asset / schema)
  - ``scored``: valid; rendered and solved, proposer reward from learnability.

The proposer picks its own motion class (AZR-style free proposal): there is no
assigned target class and no class-mismatch rejection. The per-step class
distribution is monitored instead (motion/prop_class/*).
"""

from __future__ import annotations

import json
import re
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from motionworld import prompts as P
from motionworld import qa
from motionworld.config import Config, load_config
from motionworld.knobs import (
    DIRECTION_VOCABS,
    FOREGROUND_VOCABS,
    KnobError,
    check_knob_schema,
    knobs_from_spec,
    spec_from_knobs,
)
from motionworld.render import render_clip
from motionworld.spec import (
    RenderSpec,
    Spec,
    derive_rng,
    spec_from_dict,
    spec_sha256,
)
from motionworld.validate import validate


#: shapebias v1 SFT/eval prompt pieces, reproduced verbatim (equality with
#: shapebias.emit_jsonl / shapebias.config is pinned by tests; not imported at
#: runtime so the trainer does not grow a dependency on the shapebias package).
#: The harness template's leading "<video>\n" token is absent here: the frames
#: or video ride as their own content entries in the chat message.
_SFT_LETTERS = "ABCDE"
_SFT_QUESTION = "Which option best describes the object's motion in this video?"
SFT_SYSTEM_PROMPT = "You are a helpful assistant."


#: solver 채점 결과에 더해진 네 번째 등급. 응답 토큰 수가 상한(motion.solver_max_answer_tokens)에
#: 닿았으면 EOS 없이 잘린 것이라 letter 가 보여도 이 등급이다 (출처: uroboros base.LENGTH_EXCEEDED, 결정 #21).
LENGTH_EXCEEDED = "length_exceeded"


def grade_with_cap(env, rows: list, responses: list[str], lengths: list[int], cap: int) -> list[str]:
    """cap(>0)에 닿은 응답은 채점 전에 length_exceeded, 나머지는 env.grade_row. cap 0 이면 grade_row 그대로.
    출처: uroboros trainer.grade_with_cap @ e229fa7."""
    out = []
    for row, resp, n in zip(rows, responses, lengths):
        if cap and n >= cap:
            out.append(LENGTH_EXCEEDED)
        else:
            out.append(env.grade_row(row, resp))
    return out


def solver_system_prompt_for(fmt: str) -> str | None:
    """The system turn the solver rows need: the SFT format trains and
    evaluates with one, the legacy format never had one."""
    return SFT_SYSTEM_PROMPT if fmt in ("shapebias_sft", "direction9_circular") else None


def sft_solver_prompt_text() -> str:
    options = "\n".join(
        f"{_SFT_LETTERS[i]}. {qa.OPTION_TEXT[k]}"
        for i, k in enumerate(qa.LABELS))
    return (f"{_SFT_QUESTION}\n\nOptions:\n{options}\n\n"
            "Answer with the option letter only (A, B, C, ...).")


@dataclass
class MotionProposal:
    """Outcome of parsing + validating one proposer response."""

    uid: str
    outcome: str                     # 'parse_fail' | 'rejected' | 'scored'
    reasons: list[str] = field(default_factory=list)
    knobs: dict[str, Any] | None = None
    spec: Spec | None = None
    # class conditioning (motion.class_conditioned); both None when off
    target_class: str | None = None      # what the environment asked for
    realized_class: str | None = None    # what the proposal actually builds


class MotionEnvironment:
    def __init__(
        self,
        config_path: str | Path,
        asset_root: str | Path | None = None,
        out_root: str | Path = "motion_render",
        *,
        n_mcq_rollouts: int = 10,
        n_open_rollouts: int = 0,
        write_video: bool = False,
        action_vocab: str = "legacy",
        solver_prompt_format: str = "legacy",
        seed_foreground_by_class: dict[str, str] | None = None,
        direction_vocab: str = "legacy",
        strict_knob_schema: bool = False,
        solver_cot: bool = False,
    ):
        self.cfg: Config = load_config(config_path)
        # motion.strict_knob_schema: gate A also enforces the prompt's contract
        # -- exactly the eight KNOB_FIELDS keys, JSON-typed (knobs.check_knob_
        # schema). Off (every run so far) the parser only asks for three keys
        # and spec_from_knobs quietly fills foreground/background/is_static with
        # defaults, so a proposal that omitted them was scored as if it had
        # chosen circle/plain/moving. Range checks stay with the validator.
        self.strict_knob_schema = bool(strict_knob_schema)
        # Which foregrounds the proposer may name (motionworld.knobs.
        # FOREGROUND_VOCABS). "legacy" is what every existing arm ran with and
        # stays the default so a resumed job sees byte-identical prompts;
        # "shapebias" opens the 5-primitive set for the shortcut-discovery PoC.
        if action_vocab not in FOREGROUND_VOCABS:
            raise ValueError(
                f"action_vocab must be one of {sorted(FOREGROUND_VOCABS)}, "
                f"got {action_vocab!r}")
        self.action_vocab = action_vocab
        self.foregrounds: tuple[str, ...] = FOREGROUND_VOCABS[action_vocab]
        if direction_vocab not in DIRECTION_VOCABS:
            raise ValueError(f"unknown direction_vocab {direction_vocab!r}")
        self.direction_vocab = direction_vocab
        self.classes = tuple(qa.LABEL_VOCABS[direction_vocab])
        # "legacy" keeps motionworld's 8-frame MCQ with per-spec shuffled
        # options; "shapebias_sft" reproduces the shapebias v1 SFT/eval prompt
        # (fixed question, Options A..E in LABELS order, letter = pure function
        # of the label) so a solver SFT'd on v1 sees the format it was trained
        # on inside the self-play loop.
        if solver_prompt_format not in ("legacy", "shapebias_sft", "direction9_circular"):
            raise ValueError(
                f"solver_prompt_format must be 'legacy', 'shapebias_sft', or "
                "'direction9_circular', "
                f"got {solver_prompt_format!r}")
        self.solver_prompt_format = solver_prompt_format
        # ARM2 prompt-comparison: pin each seed clip's foreground to its
        # class's mapping shape, so the initial buffer holds zero
        # mapping-conflict problems (a handful of conflicts is enough to
        # repair the bias on its own -- repair experiment, N=250).
        if seed_foreground_by_class is not None:
            bad = {c: s for c, s in seed_foreground_by_class.items()
                   if s not in self.foregrounds}
            if bad:
                raise ValueError(
                    f"seed_foreground_by_class values not in the "
                    f"{action_vocab} vocab {self.foregrounds}: {bad}")
            missing = [c for c in self.classes
                       if c not in seed_foreground_by_class]
            if missing:
                raise ValueError(
                    f"seed_foreground_by_class must cover every class; "
                    f"missing {missing}")
        self.seed_foreground_by_class = seed_foreground_by_class
        self.registry = None
        if asset_root is not None:
            from motionworld.assets import load_registry
            self.registry = load_registry(asset_root)
        self.render_spec = RenderSpec()
        self.out_root = Path(out_root)
        self.n_mcq_rollouts = n_mcq_rollouts
        self.n_open_rollouts = n_open_rollouts
        self.write_video = write_video
        self.solver_cot = solver_cot
        if solver_cot and solver_prompt_format == "shapebias_sft":
            # shapebias_sft 는 v1 SFT 의 고정 문장(sft_solver_prompt_text)이라 CoT 형식 문구를 붙일 자리가
            # 없다. 켜 두면 채점기만 <answer> 를 찾아 전부 parse_fail 이 되어 보상이 상수가 된다 -- 조용히
            # 도는 대신 여기서 막는다. legacy 와 direction9_circular 는 같은 solve_prompt 빌더라 켤 수 있다.
            raise ValueError("motion.solver_cot=true 는 solver_prompt_format=shapebias_sft 와 함께 쓸 수 없다 "
                             "(고정 SFT 프롬프트에 CoT 변형이 없다)")
        # per-step cache: instance_uid -> (mcq Question, open Question); grading
        # happens in the same step the rows were built, so no persistence needed.
        self._questions: dict[str, tuple[qa.Question, qa.Question]] = {}
        # spec_sha -> frame paths from a previous render. Renders are
        # deterministic per spec, so a buffer instance scored last step reuses
        # its frames; entries whose files were cleaned up re-render.
        self._frame_cache: dict[str, list[str]] = {}

    # ------------------------------------------------------------- propose

    def propose_prompt(self, refs: list[dict[str, Any]],
                       diversity_note: str | None = None,
                       *, target: dict[str, Any] | None = None,
                       show_r_bar: bool = True,
                       knob_glossary: bool = False,
                       feedback: list[dict[str, Any]] | None = None,
                       feedback_note: str | None = None) -> str:
        """``target=None`` is AZR-style free proposal: the proposer picks its own
        class. Pass a target dict (see ``target_dict_for_class``) to condition it
        instead -- that is what AZR actually does, conditioning the proposer on
        the task type rather than letting it choose (paper 3.2, Algorithm 1's
        ``for alpha in {ded, abd}``).

        ``diversity_note`` is the weaker alternative: a NUDGE, with nothing
        rejected for ignoring it (see ``diversity_note_for``). The two are
        mutually exclusive -- once a class is assigned there is nothing to nudge.
        """
        return P.propose_prompt(refs, self.cfg, target=target,
                                diversity_note=diversity_note,
                                show_r_bar=show_r_bar,
                                knob_glossary=knob_glossary,
                                foregrounds=self.foregrounds,
                                direction_vocab=self.direction_vocab,
                                feedback=feedback,
                                feedback_note=feedback_note)

    def parse_and_validate(self, raw: str, seed: int,
                           *, target_class: str | None = None) -> MotionProposal:
        uid = str(uuid.uuid4())
        # ---- gate A: parse / schema -------------------------------------
        # Every gate-A return keeps ``target_class``: the class was ASSIGNED by
        # the environment, not read off the (nonexistent) spec, so it is known
        # even when nothing could be built. Dropping it -- as this code did
        # until 2026-09-14 -- merged every class's parse failures into one
        # target_class=None group under class_zscore, where their identical
        # -1.0 rewards z-scored to advantage 0 and the proposer received no
        # gradient at all against malformed output. Kept in its class, a parse
        # failure is compared with that class's other proposals and comes out
        # below them. (A class whose proposals ALL failed to parse still gets
        # advantage 0 everywhere -- no contrast, not a lost label.)
        # ``realized_class`` stays None: there is no spec to classify.
        try:
            knobs = P.parse_proposal(raw)
        except ValueError as e:
            return MotionProposal(uid, "parse_fail",
                                  reasons=[f"parse:{str(e)[:120]}"],
                                  target_class=target_class)
        if self.strict_knob_schema:
            errors = check_knob_schema(knobs, self.direction_vocab)
            if errors:
                # same outcome and reward as every other gate-A failure; the
                # reason prefix makes it countable as motion/reject/schema
                return MotionProposal(uid, "parse_fail",
                                      reasons=[f"schema:{'; '.join(errors)[:160]}"],
                                      knobs=knobs, target_class=target_class)
        missing = [k for k in ("size_px", "start_along", "start_across")
                   if k not in knobs]
        if missing:
            return MotionProposal(uid, "parse_fail",
                                  reasons=[f"missing:{missing}"], knobs=knobs,
                                  target_class=target_class)
        try:
            spec = spec_from_knobs(knobs, seed=seed, cfg=self.cfg,
                                   render=self.render_spec,
                                   registry=self.registry,
                                   foregrounds=self.foregrounds,
                                   direction_vocab=self.direction_vocab)
        except (KnobError, TypeError, ValueError) as e:
            # KnobError는 motionworld가 의도적으로 던지는 것. TypeError/ValueError는
            # 모델이 낸 JSON의 값 타입이 스키마와 다를 때 knobs.py 내부에서 새어
            # 나온다 (실측: 0.8B가 direction을 문자열 대신 dict로 내보내
            # `direction not in _DIR_VEC`가 unhashable로 터짐, 잡 181770).
            # 셋 다 "제안이 형식을 못 지켰다"는 같은 사건이므로 gate A로 처리한다.
            # 여기서 막지 않으면 제안 하나가 학습 런 전체를 죽인다.
            return MotionProposal(uid, "parse_fail",
                                  reasons=[f"knob:{type(e).__name__}:{str(e)[:100]}"],
                                  knobs=knobs, target_class=target_class)
        # ---- class gate: did the proposal obey the class it was given? ----
        # Before gate B on purpose: "ignored the instruction" is a more specific
        # and more actionable diagnosis than "out of bounds", and measuring the
        # mismatch rate over all PARSEABLE proposals (rather than only the ones
        # that also happened to be in-bounds) is what makes the curve readable.
        #
        # qa.answer_label is the same function that builds the graded answer key
        # (via qa.build_questions), so the gate and the grader cannot disagree.
        # No threshold reasoning is needed: knobs.py forces velocity to exactly
        # (0,0) when is_static is set and discards direction/speed_pct, so a
        # knob-built spec's realized class always equals its declared one.
        realized = None
        if target_class is not None:
            realized = qa.answer_label(spec, self.cfg,
                                       direction_vocab=self.direction_vocab)
            if realized != target_class:
                # Same outcome and reward as gate B (-0.5). The reason string is
                # split on ':' by rewards.motion_metrics, so this shows up as
                # motion/reject/class_mismatch with no extra plumbing.
                return MotionProposal(
                    uid, "rejected",
                    reasons=[f"class_mismatch:{target_class}->{realized}"],
                    knobs=knobs, spec=spec,
                    target_class=target_class, realized_class=realized)
        # ---- gate B: motionworld validator -------------------------------
        rejections = validate(spec, registry=self.registry, cfg=self.cfg)
        if rejections:
            return MotionProposal(uid, "rejected",
                                  reasons=[r.rule for r in rejections],
                                  knobs=knobs, spec=spec,
                                  target_class=target_class, realized_class=realized)
        return MotionProposal(uid, "scored", knobs=knobs, spec=spec,
                              target_class=target_class, realized_class=realized)

    # -------------------------------------------------------------- render

    def render(self, spec: Spec, step: int, *, persistent: bool = False) -> list[str]:
        """Render and return the 8 sampled frame paths (as str, parquet-safe).

        ``persistent=True`` writes under ``<out_root>/persistent`` instead of the
        per-step folder. ``cleanup_renders`` only deletes ``step*`` folders, so
        those frames survive the run: the held-out validation set is the same
        200 clips every time, and re-rendering them serially cost ~166 s per
        validation (2026-09-26 efficiency audit). The pixels are identical --
        same spec, same renderer -- only the directory differs, and the
        sha-keyed frame cache hits on every later validation.
        """
        sha = spec_sha256(spec)
        cached = self._frame_cache.get(sha)
        if cached is not None and all(Path(p).exists() for p in cached):
            return cached
        root = (self.out_root / "persistent" if persistent
                else self.out_root / f"step{step:04d}")
        result = render_clip(spec, root, sha[:16],
                             registry=self.registry, cfg=self.cfg,
                             write_video=self.write_video)
        paths = [str(p) for p in result.frame_paths]
        self._frame_cache[sha] = paths
        return paths

    def cleanup_renders(self, current_step: int, keep_last_steps: int) -> None:
        if not self.out_root.exists():
            return
        for d in self.out_root.glob("step*"):
            try:
                s = int(d.name[4:])
            except ValueError:
                continue
            if s <= current_step - keep_last_steps:
                shutil.rmtree(d, ignore_errors=True)

    # ------------------------------------------------------------- solving

    def build_solver_rows(self, spec: Spec, frame_paths: list[str],
                          instance_uid: str, *, replay: bool = False,
                          n_mcq: int | None = None,
                          n_open: int | None = None,
                          answer_letter: int | None = None) -> list[dict[str, Any]]:
        """Circular-MCQ rows plus repeated open rows for grouped advantages.

        ``n_mcq``/``n_open`` override the environment defaults (used by the
        proposer-scoring pass, which may run fewer rollouts than training).

        ``answer_letter`` (0=A .. 4=E) puts the correct answer on that letter by
        picking the rotation that lands it there, instead of cycling rotations
        within the clip. With ten rows per clip the cycle covered every letter
        twice, so letter bias cancelled inside each clip; with AZR's one rollout
        per clip there is nothing left to cycle, and balance has to be arranged
        ACROSS clips. Note that rotating the *rotation index* would achieve
        nothing here -- qa.build_questions already Fisher-Yates shuffles the
        options per spec, so the answer's letter is already uniform at random.
        What one rollout loses is not fairness but exactness, and choosing the
        letter is how to get exactness back.
        """
        n_mcq = self.n_mcq_rollouts if n_mcq is None else n_mcq
        n_open = self.n_open_rollouts if n_open is None else n_open
        mcq, opn = qa.build_questions(spec, self.cfg,
                                      direction_vocab=self.direction_vocab)
        self._questions[instance_uid] = (mcq, opn)
        knobs = knobs_from_spec(spec, direction_vocab=self.direction_vocab)
        if self.solver_prompt_format == "direction9_circular":
            base = {
                "instance_uid": instance_uid, "images": frame_paths,
                "answer_label": mcq.answer_label,
                "is_static": bool(spec.meta.is_static),
                "target_class": mcq.answer_label, "replay": replay,
                "spec_sha": spec_sha256(spec), "format": "direction9_circular",
            }
            answer_idx = mcq.options.index(mcq.answer_label)
            rows = []
            for i in range(n_mcq):
                rot = (i % len(mcq.rotations) if answer_letter is None
                       else (answer_idx - answer_letter - i) % len(mcq.rotations))
                rows.append({**base, "qtype": "mcq", "rotation": rot,
                             "answer_letter": mcq.answer_letter(rot),
                             "prompt_text": P.solve_prompt(mcq, rot, solver_cot=self.solver_cot)})
            return rows
        if self.solver_prompt_format == "shapebias_sft":
            # shapebias v1 SFT format: fixed question, Options A..E in LABELS
            # order, no rotation -- the letter is a pure function of the label
            # (class round-robin balances letters across the batch), so the
            # ``answer_letter`` argument has no rotation to steer and is
            # ignored. All n_mcq rollouts repeat the same row; they differ only
            # by sampling, which is exactly what r_bar should measure.
            label = mcq.answer_label
            letter = _SFT_LETTERS[qa.LABELS.index(label)]
            base = {
                "instance_uid": instance_uid,
                "images": frame_paths,
                "answer_label": label,
                "is_static": bool(spec.meta.is_static),
                "target_class": "does_not_move" if spec.meta.is_static
                                else (knobs["direction"] or "does_not_move"),
                "replay": replay,
                "spec_sha": spec_sha256(spec),
            }
            return [{**base, "qtype": "mcq", "rotation": 0,
                     "answer_letter": letter,
                     "format": "shapebias_sft",
                     "prompt_text": sft_solver_prompt_text()}
                    for _ in range(n_mcq)]
        base = {
            "instance_uid": instance_uid,
            "images": frame_paths,
            "answer_label": mcq.answer_label,
            "is_static": bool(spec.meta.is_static),
            "target_class": "does_not_move" if spec.meta.is_static
                            else (knobs["direction"] or "does_not_move"),
            "replay": replay,
            "spec_sha": spec_sha256(spec),
        }
        rows = []
        n_rot = len(mcq.rotations)
        # answer_letter(r) == LETTERS[(answer_idx - r) mod 5], so inverting it
        # gives the rotation that puts the answer on a chosen letter.
        answer_idx = mcq.options.index(mcq.answer_label)
        for i in range(n_mcq):
            rot = (i % n_rot if answer_letter is None
                   else (answer_idx - answer_letter - i) % n_rot)
            rows.append({**base, "qtype": "mcq", "rotation": rot,
                         "answer_letter": mcq.answer_letter(rot),
                         "prompt_text": P.solve_prompt(mcq, rot, solver_cot=self.solver_cot)})
        for _ in range(n_open):
            rows.append({**base, "qtype": "open", "rotation": 0,
                         "prompt_text": P.solve_prompt(opn)})
        return rows

    @staticmethod
    def strip_think(text: str) -> str:
        """Drop <think>...</think> reasoning before grading.

        Qwen3.5 emits think blocks even as a base model. The rule grader scans
        the whole text for direction words/letters, so reasoning that mentions
        several directions would grade as 'wrong' (multi-direction rule). An
        unterminated think block surfaces no answer -> empty -> parse_fail.
        """
        if "</think>" in text:
            return text.rsplit("</think>", 1)[-1]
        if text.lstrip().startswith("<think>"):
            return ""
        return text

    def extract_solver_answer(self, response: str, qtype: str = "mcq") -> str:
        """The text motionworld.qa.grade should read. CoT only changes WHERE.

        Direct mode hands the grader the whole (think-stripped) response. CoT mode
        hands it whatever follows the last ``<answer>`` -- cut at ``</answer>`` if the
        model wrote one, else at the first newline -- and nothing else. The grader
        then applies exactly the rules it applies in direct mode: a letter, a letter
        plus its own option text, a bare direction phrase all read; a letter that
        contradicts its phrase, or two options, is the same conflict it already is;
        lowercase alone is the same miss. Keeping the answer semantics identical
        across the two modes is what makes their comparison about the explanation.

        Why cut: on the real responses the paragraph the model sometimes keeps
        writing after the letter mentions other directions, and handing it to the
        grader turned a readable answer into a conflict (1 of 15 in job 213257).
        The closing tag is used when present, never required, never supplied.

        Why the explanation must be non-empty: a reply that is just ``<answer>C`` is
        not chain-of-thought, and under outcome-only reward it is the shortest path
        to +1. Refusing it is the one place this contract insists on the "thought".
        Returns "" for anything unreadable; qa.grade turns that into parse_fail.
        """
        if not isinstance(response, str):
            return ""
        if not self.solver_cot or qtype != "mcq":
            return self.strip_think(response)
        tag = P.SOLVER_ANSWER_TAG
        i = response.rfind(tag)
        if i < 0 or not response[:i].strip():
            return ""
        # `<answer>\nC` 처럼 태그 뒤에 줄바꿈이 오는 것은 형식 위반이 아니라 서식이다 -- 앞 공백을 걷어낸 뒤 첫 줄.
        return re.split(r"</answer>|\n", response[i + len(tag):].lstrip(), maxsplit=1)[0]

    def cot_format_reason(self, row: dict[str, Any], response: str) -> str:
        """Why an MCQ response failed. Logging only -- never grades.

        parse_fail lumps together "never wrote the tag", "wrote nothing before it"
        and "the grader could not settle what followed it"; those point at the
        prompt, the reward, and the answer text respectively. The grader's own
        channels name the last group so the log speaks the same words as qa.py.
        """
        if not self.solver_cot or row["qtype"] != "mcq":
            return "n/a"
        if not isinstance(response, str) or not response.strip():
            return "empty"
        if P.SOLVER_ANSWER_TAG not in response:
            return "no_answer_tag"
        answer = self.extract_solver_answer(response, "mcq")
        if not answer:
            return "empty_thought"           # tag present, nothing before it
        mcq, _ = self._questions[row["instance_uid"]]
        channel = qa.answer_channel(mcq, answer, int(row["rotation"]))
        return "ok" if channel in ("letter", "phrase", "both") else channel  # conflict | none

    def cot_format_metrics(self, rows: list[dict[str, Any]], responses: list[str],
                           prefix: str) -> dict[str, float]:
        """Share of MCQ rows per outcome, as ``{prefix}/cot_format/<reason>``.

        Empty when solver_cot is off, so the direct-mode dashboard is unchanged.
        """
        if not self.solver_cot:
            return {}
        reasons = [self.cot_format_reason(row, resp)
                   for row, resp in zip(rows, responses) if row["qtype"] == "mcq"]
        if not reasons:
            return {}
        keys = ("ok", "empty", "no_answer_tag", "empty_thought", "conflict", "none")
        return {f"{prefix}/cot_format/{k}": reasons.count(k) / len(reasons)
                for k in keys}

    def grade_row(self, row: dict[str, Any], response: str) -> str:
        """'correct' | 'wrong' | 'parse_fail' via motionworld's rule grader."""
        answer = self.extract_solver_answer(response, row["qtype"])
        if row.get("format") == "shapebias_sft" and row["qtype"] == "mcq":
            # The SFT format has no rotations and a fixed letter; grade like
            # the shapebias eval does (predict.py emits the raw text, the
            # aggregator reads the leading letter): first character decides.
            text = answer.strip()
            if not text or text[0].upper() not in _SFT_LETTERS:
                return "parse_fail"
            return ("correct" if text[0].upper() == row["answer_letter"]
                    else "wrong")
        mcq, opn = self._questions[row["instance_uid"]]
        if row["qtype"] == "mcq":
            return qa.grade(mcq, answer, int(row["rotation"]))
        return qa.grade(opn, answer)

    def question_for(self, instance_uid: str) -> tuple[qa.Question, qa.Question]:
        """The (mcq, open) question pair cached for this instance this step.

        Public for ShortcutMonitor's answer-channel audit; the cache itself
        stays private."""
        return self._questions[instance_uid]

    def clear_question_cache(self) -> None:
        self._questions.clear()

    # ------------------------------------------------------------- seeding

    def zero_spec(self) -> Spec:
        """The first canonical clip (kept for callers wanting exactly one)."""
        return self.zero_specs()[0]

    def zero_specs(self) -> list[Spec]:
        """One canonical valid clip per motion class, for cold-start seeding.

        Mirrors motionworld ``loop_r0.zero_spec`` (and AZR's identity seed
        program): give a cold proposer concrete legal examples to vary rather
        than the schema alone. Spec construction is delegated to motionworld, so
        this holds no coordinate/schema logic beyond the canonical knob values.

        One example per class, not one example: seeding shows the cold proposer
        refs drawn from the buffer, so whatever is in the buffer first is what it
        copies. With a single 'right' clip as the only ref, seeding itself came
        out 73-80% right with zero static (measured on the buffers of jobs
        181697 and 181795) -- the class collapse was already complete before
        step 1. The starting position is mirrored per class so no class gets a
        systematically easier run-up than another.
        """
        base = {"speed_pct": 4.0, "size_px": 20.0, "start_across": 0.5,
                "foreground": "circle", "background": "plain"}
        knobs = []
        for d in self.classes:
            static = d == "does_not_move"
            knobs.append({**base, "direction": None if static else d,
                          "start_along": 0.5 if static else 0.25,
                          "is_static": static,
                          "foreground": (self.seed_foreground_by_class or {}).get(d, "circle")})
        return [spec_from_knobs(k, seed=1 + i, cfg=self.cfg,
                                render=self.render_spec, registry=self.registry,
                                foregrounds=self.foregrounds,
                                direction_vocab=self.direction_vocab)
                for i, k in enumerate(knobs)]

    def seed_specs(self, n: int, seed: int = 0) -> list[Spec]:
        """``n`` valid clips, balanced across the five classes.

        The seed set decides the run. Seeding used to place one 'right' clip and
        then ask the cold proposer for the rest, which copies whatever the refs
        show it: the seed buffers of jobs 181697/181795 came out 73-80% right
        with zero static clips, so the class collapse was complete before step 1
        and the class the model never saw ended at 2% held-out accuracy.

        Classes are assigned round-robin and every other knob is drawn from ONE
        distribution shared by all classes -- including ``start_along``, which
        used to be 0.5 for static and uniform(0.15, 0.35) for movers. That put
        every stationary seed in the middle of the frame while every mover
        started near one edge, i.e. it made position predict the class. The
        solver read it: on job 181808 the seeded stationary clips scored 100%
        while held-out stationary sat at 11%. Measured with
        ``eval_stub.position_shortcut_accuracy`` (single-frame position, scored
        on each of the eight frames, worst one reported), the five-way leak falls
        **80.4% -> 37.3%** against a 20% chance line.

        The fractions span the FULL [0, 1] of each class's legal interval, and
        that width is doing real work: narrowing it to 0.15-0.85 measures 0.50,
        because a narrower band makes each class's positions more distinctive,
        not less. Widening past 1.0 is not possible -- the fraction already
        covers the whole interval motionworld allows.

        The remaining ~17 points are structural. ``start_along`` is a fraction of
        an interval that motionworld computes per class (knobs.start_ranges), and
        the intervals differ because a mover needs room ahead of it: at 7% speed
        a clip crosses 251px of a 448px frame, so a right-mover starts within
        x in [41, 156] while a static clip spans [41, 407]. Anchoring the
        trajectory's MIDPOINT instead of its start does not help either -- it was
        measured, and it just moves the leak from mid-clip to the two ends
        (0.74 worst vs 0.39 today), because concentrating one frame's
        distribution sharpens the others. Only shorter travel or wrap-around
        motion shrinks it further, and both trade against how visible the motion
        is. Out of scope here; see the shortcut work.

        Rejected draws are retried rather than clamped, so the set stays inside
        the same rules the proposer is held to.
        """
        rng = derive_rng(seed, "sampler")
        backgrounds = ["plain", "texture"] + (["real_crop"] if self.registry else [])
        # cutout is gated on the registry exactly like real_crop (spec_from_knobs
        # raises KnobError for a cutout with no assets). It used to be absent
        # here: the draw was rng.choice(SHAPES) while the proposer's legal set is
        # FOREGROUNDS = SHAPES + ("cutout",). So the seed buffer demonstrated
        # three of the four foregrounds and the fourth sat at 0% for 600 steps of
        # arm2 -- not a search failure, an exposure failure, since the references
        # are the only place the proposer sees what a knob value looks like.
        # Backgrounds already had this right, which is why real_crop appears at
        # 38% of the seed set and cutout at none.
        # The vocab decides what the seed set may demonstrate; cutout still needs
        # the registry (legacy vocab + no assets degrades to the three primitives,
        # exactly the pre-vocab behaviour).
        foregrounds = [f for f in self.foregrounds
                       if f != "cutout" or self.registry]
        # ARM2 prompt-comparison: a mapping-locked seed set. The foreground is
        # a function of the class instead of a draw, so the initial buffer
        # holds only mapping-consistent clips and zero conflicts -- every other
        # knob keeps its existing diversity.
        fg_of = self.seed_foreground_by_class
        specs: list[Spec] = []
        for i in range(n):
            cls = self.classes[i % len(self.classes)]
            static = cls == "does_not_move"
            for attempt in range(20):
                knobs = {
                    "direction": None if static else cls,
                    "is_static": static,
                    "speed_pct": float(rng.uniform(self.cfg.speed_pct_min,
                                                   self.cfg.speed_pct_max)),
                    "size_px": float(rng.uniform(self.cfg.size_px_min,
                                                 self.cfg.size_px_max)),
                    # full [0,1], NOT a narrowed band: the fraction spans each
                    # class's whole legal interval, which is what makes the
                    # classes' position distributions overlap. Narrowing it to
                    # 0.15-0.85 measured 0.50 leak; the full range measures 0.39.
                    "start_along": float(rng.uniform(0.0, 1.0)),
                    "start_across": float(rng.uniform(0.0, 1.0)),
                    "foreground": (fg_of[cls] if fg_of
                                   else str(rng.choice(foregrounds))),
                    "background": str(rng.choice(backgrounds)),
                }
                try:
                    spec = spec_from_knobs(knobs, seed=seed * 1000 + i * 20 + attempt,
                                           cfg=self.cfg, render=self.render_spec,
                                           registry=self.registry,
                                           foregrounds=self.foregrounds,
                                           direction_vocab=self.direction_vocab)
                except KnobError:
                    continue
                if not validate(spec, registry=self.registry, cfg=self.cfg):
                    specs.append(spec)
                    break
            else:
                if fg_of:
                    # the canonical fallback clip is a circle for every class,
                    # which under a mapping-locked seed set would BE a
                    # mapping-conflict -- exactly what this mode must never
                    # emit. 20 rejected draws in a row means something is
                    # structurally wrong; fail loudly instead.
                    raise RuntimeError(
                        f"seed_specs could not draw a valid mapping-locked "
                        f"seed for class {cls!r} in 20 attempts")
                # never silently drop a class: fall back to its canonical clip
                    specs.append(self.zero_specs()[i % len(self.classes)])
        return specs

    def load_eval_specs(self, path: str | Path) -> list[Spec]:
        """Fixed held-out eval specs from a frozen JSON file (list of spec dicts).

        Mirrors AZR's pre-built validation parquet: the eval set must be stable
        across training so the MCQ-accuracy trajectory is comparable, and must be
        independent of both our sampling and the (changing) proposer. Built once
        by ``scripts/build_eval_specs.py``; never generated at runtime.
        """
        with open(path) as f:
            dicts = json.load(f)
        return [spec_from_dict(d) for d in dicts]


def spec_from_transportable(d: dict) -> Spec:
    """Plain dict (from a Ray actor boundary crossing) -> Spec."""
    return spec_from_dict(d)


ALL_CLASSES = ("right", "left", "up", "down", "does_not_move")
DIVERSITY_MIN_HISTORY = 20      # judge a distribution only once it is one
DIVERSITY_UNDER_FRAC = 0.5      # "under-represented" = below half a fair share


def assign_target_classes(n: int, offset: int = 0,
                          classes: tuple[str, ...] = ALL_CLASSES) -> list[str]:
    """``n`` target classes, round-robin -- AZR's ``for alpha in {ded, abd}``.

    Deterministic, not sampled. Sampling a class per proposal would leave a
    class out of a batch by luck now and then, and a class missing from a step
    is exactly the failure this is meant to remove; round-robin over a multiple
    of five gives every class the same count with no variance.

    ``offset`` rotates which class leads, so the class does not correlate with
    position in the batch across steps.
    """
    return [classes[(offset + i) % len(classes)] for i in range(n)]


def target_dict_for_class(cls: str,
                          classes: tuple[str, ...] = ALL_CLASSES) -> dict[str, Any]:
    """The two shapes ``motionworld.prompts.target_instruction`` understands."""
    if cls not in classes:
        raise ValueError(f"unknown motion class {cls!r}; expected {classes}")
    if cls == "does_not_move":
        return {"is_static": True}
    return {"direction": cls}


def diversity_note_for(recent_classes: list[str]) -> str | None:
    """A prompt nudge away from the class the proposer is currently stuck on.

    Free proposal collapses. R0 measured zero static clips out of 721 (see
    ``prompts.target_instruction``), and both 2B campaigns re-derived it: the
    frames run drove ``motion/prop_class/right`` to 0.95 with static never once
    proposed, and the video run ended the same way -- held-out accuracy on the
    class that never appears fell 60% -> 2%, cancelling everything the vertical
    classes gained.

    Why a note and not an assigned target: the loop deliberately has no class
    assignment (AZR-style free proposal), and nothing here rejects a proposal
    for ignoring the note. The proposer still owns the decision; it is only told
    which classes its own recent history is missing.

    **Superseded by motion.class_conditioned, and REWRITE IT BEFORE REUSING IT.**
    Class coverage is now a structural guarantee, so this wording -- "prefer a
    scarce class" -- would argue with an assigned target rather than help it.
    The two are mutually exclusive for that reason. If a nudge is wanted
    alongside conditioning, it has to be about diversity WITHIN a class (speed,
    size, start position, appearance), which is the axis conditioning does not
    cover and where buffer novelty (nearest_dist) actually decayed: 0.36 -> 0.20
    over 48 steps on job 181808.

    Returns None -- no nudge at all -- until there is enough history to judge,
    and whenever every class already clears half a fair share.
    """
    if len(recent_classes) < DIVERSITY_MIN_HISTORY:
        return None
    counts = {c: recent_classes.count(c) for c in ALL_CLASSES}
    fair = len(recent_classes) / len(ALL_CLASSES)
    under = [c for c in ALL_CLASSES
             if counts[c] < DIVERSITY_UNDER_FRAC * fair]
    if not under:
        return None
    over = max(ALL_CLASSES, key=lambda c: counts[c])
    listed = ", ".join(f"'{c}'" for c in under)
    return (
        f"Coverage note: across your recent proposals the motion classes are "
        f"lopsided -- '{over}' is over-represented while {listed} "
        f"{'are' if len(under) > 1 else 'is'} scarce. The solver only learns a "
        f"class it has seen, so prefer one of the scarce classes for this video "
        f'unless the difficulty target rules it out. (For \'does_not_move\', set '
        f'"is_static" to true and "direction" to null.)'
    )
