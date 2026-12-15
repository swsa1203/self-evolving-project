"""S1a: vLLM rollout smoke -- does the model generate, and in the format we grade?

Renders one motionworld clip (CPU), then asks vLLM to answer the MCQ with the
8 frames as (a) an image list and (b) a video. Passes if both generate text.

    conda activate videoazr
    python azr/scripts/smoke/s1_vllm_multimodal.py          # unchanged: 0.8B, greedy, direct

The solver-CoT flags exist because CoT mode grades only the text after <answer>
(environment.py) while direct mode grades the whole response; a reply without the
tag is -1, worse than a wrong answer at -0.5, so "does this model actually write
the tag" has to be answerable in five minutes on one GPU instead of forty on a
training job. Check
the 2B with the TRAINING sampling settings, not greedy -- format compliance at
temperature 0 says nothing about compliance at the temperature we train with:

    python azr/scripts/smoke/s1_vllm_multimodal.py \
        --model /data/mreraser/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203 \
        --solver-cot=True --n 8 --temperature 1.0

Defaults mirror this repo's own numbers so a pass here transfers to a run:
max_tokens 512 == data.max_response_length, and finish_reason 'length' is
reported separately because a response truncated before </answer> grades
parse_fail and is otherwise indistinguishable from a model that ignored the
format. temperature/n default to the old greedy single sample so the bare
command above still means exactly what it meant before.
"""

from __future__ import annotations

import argparse
from pathlib import Path

VIDEO_AZR = Path(__file__).resolve().parent.parent.parent
import _bootstrap  # noqa: E402,F401  (inserts azr/ AND the repo root)

MODEL = "/data/lwi2765/ckpts/Qwen3.5-0.8B-Base-chat"


def _bool(text: str) -> bool:
    """--solver-cot=True/False, spelled the way the trainer CLI spells it."""
    if text.lower() not in ("true", "false"):
        raise argparse.ArgumentTypeError("expected True or False")
    return text.lower() == "true"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--solver-cot", type=_bool, default=False,
                   help="request the <think>/<answer> envelope (default False)")
    p.add_argument("--n", type=int, default=1,
                   help="samples per input mode; >1 gives a compliance RATE")
    p.add_argument("--temperature", type=float, default=0.0,
                   help="1.0 matches training rollouts; 0 matches validation")
    p.add_argument("--max-tokens", type=int, default=512,
                   help="matches data.max_response_length")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    from video_azr.environment import MotionEnvironment

    env = MotionEnvironment(
        VIDEO_AZR / "data/motionworld/config.json",
        asset_root=VIDEO_AZR / "data/motionworld/assets",
        out_root="/tmp/videoazr_smoke/render",
        solver_cot=args.solver_cot)
    # one canonical clip (sample_seed_specs was retired with buffer seeding)
    specs = [env.zero_spec()]
    frames = env.render(specs[0], step=0)
    rows = env.build_solver_rows(specs[0], frames, "smoke-1")
    mcq_row = rows[0]
    print(f"rendered {len(frames)} frames; answer={mcq_row['answer_label']} "
          f"letter={mcq_row['answer_letter']} solver_cot={args.solver_cot}")
    # the format block is the last paragraph of the prompt; show it so a run
    # can be told apart from a direct-mode run in the log alone
    print(f"prompt format block: {mcq_row['prompt_text'].rsplit(chr(10)*2, 1)[-1]!r}\n")

    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    processor = AutoProcessor.from_pretrained(args.model)
    llm = LLM(args.model, max_model_len=4096, gpu_memory_utilization=0.85,
              limit_mm_per_prompt={"image": 8, "video": 1})
    sp = SamplingParams(temperature=args.temperature, n=args.n,
                        max_tokens=args.max_tokens)

    def ask(content) -> list:
        # mirror the AgentLoop path: qwen_vl_utils extracts images/videos
        # (with video metadata) from the messages
        from qwen_vl_utils import process_vision_info

        messages = [{"role": "user", "content": content}]
        prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(
            messages, image_patch_size=16, return_video_metadata=True)
        mm = {}
        if images:
            mm["image"] = images
        if videos:
            mm["video"] = videos
        out = llm.generate([{"prompt": prompt, "multi_modal_data": mm}], sp)
        return [(o.text, o.finish_reason) for o in out[0].outputs]

    def report(mode: str, samples: list) -> tuple[int, str]:
        """Print every raw response; return (parse_fail count, joined text).

        One prompt, `--n` samples of it -- NOT one response per frame. All eight
        frames go into the single prompt together; the index below is the sample,
        which is why the same clip can be answered differently on each line.
        """
        fails = 0
        print(f"--- {mode} mode: 1 prompt (all {len(frames)} frames) "
              f"x {len(samples)} samples at temperature {args.temperature} ---")
        for i, (text, finish) in enumerate(samples):
            grade = env.grade_row(mcq_row, text)
            # extracted is what qa.grade actually read: the whole response in
            # direct mode, the text after <answer> in CoT mode
            extracted = env.extract_solver_answer(text, "mcq")
            reason = env.cot_format_reason(mcq_row, text)
            fails += grade == "parse_fail"
            # truncation and "ignored the format" both land on parse_fail, so
            # finish_reason is the only thing that tells them apart
            trunc = "  TRUNCATED(length)" if finish == "length" else ""
            print(f"[{mode}-mode sample {i + 1}/{len(samples)}] "
                  f"grade={grade} format={reason} extracted={extracted!r}{trunc}")
            print(f"         raw={text!r}")
        return fails, "".join(t for t, _ in samples)

    # (a) frames mode
    content_a = [{"type": "image", "image": f"file://{p}"} for p in frames]
    content_a.append({"type": "text", "text": mcq_row["prompt_text"]})
    fails_a, joined_a = report("frames", ask(content_a))

    # (b) video mode
    content_b = [{"type": "video", "video": [f"file://{p}" for p in frames]},
                 {"type": "text", "text": mcq_row["prompt_text"]}]
    fails_b, joined_b = report("video", ask(content_b))

    n = args.n
    print(f"\nparse_fail: frames {fails_a}/{n}, video {fails_b}/{n}")
    assert joined_a.strip() and joined_b.strip(), "empty generation"
    print("S1a PASS: both input modes generate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
