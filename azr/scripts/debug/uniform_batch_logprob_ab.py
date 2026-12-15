#!/usr/bin/env python
"""실험 2 — 실제 Qwen3-VL-2B(+biased LoRA)로 solve 배치의 log-prob A/B/C/D 비교.

joint ARM2 런의 step-1 정책(베이스 + sb_biased_7a5735b0_peft)과 같은 가중치, 같은
solver 입력(고정 프롬프트 + 실제 렌더 프레임 8장을 video 모드로)을 써서, verl 통합
엔진이 old log-prob을 계산할 때 밟는 경로를 그대로 재현하고 네 조건의 log-prob을
비교한다.

    A. 기존 코드        : left_right_2_no_padding -> dp 샤드 -> pickle -> maybe_fix -> micro -> to_padded
    B. 워크어라운드     : A와 같되 driver 변환 직후 solver_replay.install_uniform_batch_workaround()
    C. 가변 길이 대조   : 같은 행들에 응답 길이가 다른 행 몇 개를 섞어 ragged 배치로 만든 뒤 원래 행만 비교
    D. 직접 계산 기준   : nested tensor 없이 행별 (4, L) position_ids를 그대로 쌓아 forward

가중치가 같으므로 A를 old, D를 new로 두면 PPO 첫 update의 solver ratio/clipfrac이 그대로
나온다. --grad 를 주면 old=A / old=B 로 vanilla PPO loss를 만들어 LoRA gradient norm까지
비교한다. --onpolicy 를 주면 실제 롤아웃처럼 응답 글자를 정책에서 샘플링(temperature 1,
A~E로 제한)하고 정답(curriculum의 realized_class) 여부로 advantage 부호(+1/-1)를 정한다.
기본은 글자 A~E 순환 + advantage ±1 교대(합성).

    python azr/scripts/debug/uniform_batch_logprob_ab.py --dry-run --rows 4     # CPU, 모델 없음
    sbatch azr/scripts/debug/uniform_batch_logprob_ab.sbatch                     # GPU 1장
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "azr" / "verl"), str(ROOT / "azr")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from verl.utils import tensordict_utils as tu  # noqa: E402
from verl.utils.tokenizer.chat_template import apply_chat_template  # noqa: E402
from verl.utils.tokenizer.tokenizer import (  # noqa: E402
    build_multimodal_processor_inputs,
    get_processor_token_id,
    hf_processor,
    hf_tokenizer,
    normalize_token_ids,
)
from verl.utils.torch_functional import logprobs_from_logits  # noqa: E402
from verl.workers.utils import padding as P  # noqa: E402

from motionworld import qa  # noqa: E402
from video_azr import generation  # noqa: E402
from video_azr.environment import SFT_SYSTEM_PROMPT, sft_solver_prompt_text  # noqa: E402

MODEL = os.environ.get(
    "MODEL_PATH", "/data/taesoo270/project/MPU/vlm/checkpoints/Qwen3-VL-2B-Instruct")
ADAPTER = os.environ.get(
    "BIASED_ADAPTER",
    "/data/lwi2765/repos/motion-understanding/vlm-harness/checkpoints/shapebias/sb_biased_7a5735b0_peft")
CKPT = ROOT / "azr/checkpoints/arm2p-original"
FRAMES_ROOT = CKPT / "motion_render/step0100/frames"
CURRICULUM = CKPT / "curriculum/step_00100.jsonl"
PROMPT_LEN, RESP_LEN = 4096, 512          # rollout.prompt_length / response_length
LETTERS = "ABCDE"
CLIP, CLIP_C = 0.2, 3.0                   # actor.clip_ratio / clip_ratio_c (verl 기본)


# ----------------------------------------------------------------- 입력 재구성
def frame_rows(n: int) -> list[dict]:
    """step0100 propose 렌더 디렉토리(spec_sha[:16]) -> 프레임 8장 + 정답 클래스/글자."""
    labels = {}
    for line in open(CURRICULUM):
        r = json.loads(line)
        if r["kind"] == "propose" and r.get("realized_class"):
            labels[r["spec_sha"][:16]] = r["realized_class"]
    rows = []
    for d in sorted(d for d in glob.glob(str(FRAMES_ROOT / "*")) if os.path.isdir(d)):
        pngs = sorted(glob.glob(os.path.join(d, "f*.png")))
        sha16 = os.path.basename(d)
        if len(pngs) == 8 and sha16 in labels:
            rows.append({"frames": pngs, "sha16": sha16, "label": labels[sha16],
                         "label_letter": LETTERS[qa.LABELS.index(labels[sha16])]})
        if len(rows) == n:
            break
    assert len(rows) == n, f"프레임+라벨 행 부족: {len(rows)} < {n} ({FRAMES_ROOT})"
    return rows


def load_processor():
    tok = hf_tokenizer(MODEL)
    proc = hf_processor(MODEL, trust_remote_code=False)
    # main_video_azr.py: custom_chat_template = tokenizer.chat_template
    proc.chat_template = tok.chat_template
    return tok, proc


def tokenize_row(tok, proc, frames: list[str], letter: str, extra_resp: list[str] | None = None):
    """agent_loop.py (single_turn + apply_chat_template + _compute_position_ids) 재현."""
    from qwen_vl_utils import process_vision_info

    row = {"images": frames, "prompt_text": sft_solver_prompt_text()}
    msgs = generation.messages_for_solver_row(row, "video", SFT_SYSTEM_PROMPT)
    patch = getattr(getattr(proc, "image_processor", None), "patch_size", 14)
    images, videos = process_vision_info(msgs, image_patch_size=patch, return_video_metadata=True)
    raw = apply_chat_template(proc, msgs, tools=None, add_generation_prompt=True,
                              tokenize=False, enable_thinking=False)
    mi = build_multimodal_processor_inputs(proc, text=[raw], images=images, videos=videos,
                                           audio=None, mm_processor_kwargs={})
    prompt_ids = normalize_token_ids(mi.pop("input_ids"))
    mi.pop("attention_mask", None)
    mm = dict(mi.convert_to_tensors("pt")) if hasattr(mi, "convert_to_tensors") else dict(mi)
    assert len(prompt_ids) <= PROMPT_LEN, len(prompt_ids)

    resp_tokens = [letter] + (extra_resp or []) + ["<|im_end|>"]
    resp_ids = [tok.convert_tokens_to_ids(t) for t in resp_tokens]
    assert all(i is not None and i >= 0 for i in resp_ids), resp_tokens

    pad = tok.pad_token_id
    p = torch.full((1, PROMPT_LEN), pad, dtype=torch.long)
    p[0, PROMPT_LEN - len(prompt_ids):] = torch.tensor(prompt_ids)
    pm = torch.zeros((1, PROMPT_LEN), dtype=torch.long)
    pm[0, PROMPT_LEN - len(prompt_ids):] = 1
    r = torch.full((1, RESP_LEN), pad, dtype=torch.long)
    r[0, :len(resp_ids)] = torch.tensor(resp_ids)
    rm = torch.zeros((1, RESP_LEN), dtype=torch.long)
    rm[0, :len(resp_ids)] = 1
    input_ids = torch.cat([p, r], 1)
    attention_mask = torch.cat([pm, rm], 1)

    kwargs = {"image_grid_thw": mm.get("image_grid_thw"), "video_grid_thw": mm.get("video_grid_thw")}
    if mm.pop("mm_token_type_ids", None) is not None:
        mtt = torch.zeros_like(input_ids)
        img_id = get_processor_token_id(proc, "image")
        vid_id = get_processor_token_id(proc, "video")
        if img_id is not None:
            mtt[0][input_ids[0] == img_id] = 1
        if vid_id is not None:
            mtt[0][input_ids[0] == vid_id] = 2
        kwargs["mm_token_type_ids"] = mtt
    vpos, _ = proc.get_rope_index(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
    vpos = vpos.transpose(0, 1)                                   # (3,1,L) -> (1,3,L)
    valid = attention_mask[0].bool()
    tpos = torch.ones((1, input_ids.shape[1]), dtype=torch.long)
    tpos[0, valid] = torch.arange(int(valid.sum()))
    position_ids = torch.cat((tpos.unsqueeze(0), vpos), dim=1)   # (1,4,L)
    return {
        "input_ids": input_ids, "attention_mask": attention_mask, "response_mask": rm,
        "position_ids": position_ids, "prompt_len": len(prompt_ids), "resp_len": len(resp_ids),
        "resp_ids": resp_ids, "mm": {k: v for k, v in mm.items() if torch.is_tensor(v)},
    }


def set_letter(row: dict, tok, letter: str) -> None:
    """응답 첫 토큰만 바꾼다. 텍스트 토큰이라 position_ids/mm 입력은 그대로다."""
    lid = tok.convert_tokens_to_ids(letter)
    row["input_ids"][0, PROMPT_LEN] = lid
    row["resp_ids"][0] = lid
    row["letter"] = letter


def stack_rows(rows: list[dict]) -> TensorDict:
    return TensorDict({
        "input_ids": torch.cat([r["input_ids"] for r in rows]),
        "attention_mask": torch.cat([r["attention_mask"] for r in rows]),
        "response_mask": torch.cat([r["response_mask"] for r in rows]),
        "position_ids": torch.cat([r["position_ids"] for r in rows]),
    }, batch_size=[len(rows)])


# ------------------------------------------------------------- verl 경로 재현
def worker_micro_batches(data: TensorDict, dp: int, micro: int, dev: str):
    """driver chunk(dp) -> pickle 왕복 -> worker: to(dev), maybe_fix -> chunk(micro)."""
    B = data.batch_size[0]
    shards = tu.chunk_tensordict(data, dp)
    shards = [pickle.loads(pickle.dumps(s.contiguous().consolidate())) for s in shards]
    info = {"after_pickle_ragged_idx": shards[0]["position_ids"]._ragged_idx}
    per = B // dp
    for si, sh in enumerate(shards):
        sh = sh.to(dev)
        tu.maybe_fix_3d_position_ids(sh)
        if si == 0:
            info["after_fix_ragged_idx"] = sh["position_ids"]._ragged_idx
        n = sh.batch_size[0]
        mbs = tu.chunk_tensordict(sh, max(1, n // micro))
        start = si * per
        for mb in mbs:
            bs = mb.batch_size[0]
            yield list(range(start, start + bs)), mb
            start += bs
    yield None, info


def engine_inputs(mb: TensorDict):
    """transformer_impl.prepare_model_inputs NO_PADDING 브랜치 (1166-1201) 재현."""
    ids = mb["input_ids"]
    pid = mb["position_ids"]
    bs = mb.batch_size[0]
    seq_lens = ids.offsets().diff()
    max_len = int(seq_lens.max().item())
    input_ids = torch.nested.to_padded_tensor(ids, padding=0, output_size=(bs, max_len))
    position_ids = torch.nested.to_padded_tensor(pid, padding=0, output_size=(bs, 4, max_len)).transpose(0, 1)
    attention_mask = P.build_attention_mask_from_nested(mb["input_ids"], max_seq_len=max_len)
    return input_ids, attention_mask, position_ids, seq_lens


def direct_inputs(rows: list[dict], idx: list[int], dev: str):
    """조건 D: nested 없이 행별 유효 토큰과 (4, L) position_ids를 그대로 우패딩."""
    valid = [rows[i]["attention_mask"][0].bool() for i in idx]
    lens = torch.tensor([int(v.sum()) for v in valid])
    max_len = int(lens.max())
    bs = len(idx)
    input_ids = torch.zeros((bs, max_len), dtype=torch.long)
    position_ids = torch.zeros((4, bs, max_len), dtype=torch.long)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.int32)
    for j, i in enumerate(idx):
        L = int(lens[j])
        input_ids[j, :L] = rows[i]["input_ids"][0][valid[j]]
        position_ids[:, j, :L] = rows[i]["position_ids"][0][:, valid[j]]
        attention_mask[j, :L] = 1
    return input_ids.to(dev), attention_mask.to(dev), position_ids.to(dev), lens.to(dev)


# ------------------------------------------------------------------- 모델
def load_model(dev: str):
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, ADAPTER, is_trainable=True)
    model.to(dev).eval()          # eval: LoRA dropout(0.05) 끔 — 결정적 비교
    return model


def mm_for(rows: list[dict], idx: list[int], dev: str) -> dict:
    """utils/model.py extract_multi_modal_inputs: 키별 dim 0 concat."""
    out = {}
    for k in rows[idx[0]]["mm"]:
        out[k] = torch.cat([rows[i]["mm"][k] for i in idx], 0).to(dev)
    return out


def forward_logits(model, rows, idx, input_ids, attention_mask, position_ids, dev, sl, grad=False):
    sub = idx[sl]
    mm = mm_for(rows, sub, dev)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx, torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        o = model(input_ids=input_ids[sl], attention_mask=attention_mask[sl],
                  position_ids=position_ids[:, sl], use_cache=False, **mm)
    return o.logits


def response_logprobs(model, rows, idx, input_ids, attention_mask, position_ids, seq_lens,
                      dev, fwd_rows, grad=False):
    """forward -> 엔진과 같은 규칙으로 응답 토큰 log-prob (rows x resp_len) 반환.

    엔진: logits/temperature(1.0) -> nested narrow -> logprobs_from_logits(logits, roll(ids,-1))
          -> no_padding_2_padding: values[p-1 : p+resp_len-1].
    """
    out = []
    for s in range(0, len(idx), fwd_rows):
        sl = slice(s, s + fwd_rows)
        logits = forward_logits(model, rows, idx, input_ids, attention_mask, position_ids, dev, sl, grad)
        for j, i in enumerate(idx[sl]):
            L = int(seq_lens[s + j])
            lg = logits[j, :L]
            labels = torch.roll(input_ids[s + j, :L], shifts=-1, dims=0)
            lp = logprobs_from_logits(lg, labels)               # (L,)
            p, R = rows[i]["prompt_len"], rows[i]["resp_len"]
            out.append(lp[p - 1: p + R - 1])
    return out


def sample_letters(model, tok, rows, dev, fwd_rows, seed=0) -> dict:
    """실제 롤아웃처럼 temperature 1로 첫 응답 토큰을 정책에서 뽑는다 (A~E로 제한).

    조건 D(정상 position_ids)의 첫 응답 위치 logits에서 다섯 글자만 renormalize해
    multinomial 샘플링. 실제 런은 vLLM이 전체 어휘에서 뽑지만 96/100 스텝이
    전부 글자+EOS 2토큰이었으므로 글자 제한은 근사다.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    letter_ids = torch.tensor([tok.convert_tokens_to_ids(c) for c in LETTERS])
    out = {"letters": [], "correct": []}
    for s in range(0, len(rows), fwd_rows):
        idx = list(range(s, min(s + fwd_rows, len(rows))))
        ids, am, pos, lens = direct_inputs(rows, idx, dev)
        logits = forward_logits(model, rows, idx, ids, am, pos, dev, slice(0, len(idx)))
        for j, i in enumerate(idx):
            p = rows[i]["prompt_len"]
            lg = logits[j, p - 1].float().cpu()                  # 첫 응답 토큰 예측 위치
            probs = torch.softmax(lg[letter_ids], -1)
            k = int(torch.multinomial(probs, 1, generator=gen))
            letter = LETTERS[k]
            set_letter(rows[i], tok, letter)
            rows[i]["adv"] = 1.0 if letter == rows[i]["label_letter"] else -1.0
            rows[i]["letter_probs"] = probs.tolist()
            out["letters"].append(letter)
            out["correct"].append(letter == rows[i]["label_letter"])
    out["accuracy"] = float(np.mean(out["correct"]))
    out["letter_hist"] = {c: out["letters"].count(c) for c in LETTERS}
    return out


def ppo_stats(old: torch.Tensor, new: torch.Tensor, adv: torch.Tensor) -> dict:
    """core_algos.compute_policy_loss_vanilla와 같은 식 (token-mean)."""
    nkl = torch.clamp(new - old, min=-20.0, max=20.0)
    ratio = torch.exp(nkl)
    l1 = -adv * ratio
    l2 = -adv * torch.clamp(ratio, 1 - CLIP, 1 + CLIP)
    c1 = torch.maximum(l1, l2)
    l3 = -adv * CLIP_C
    clipfrac = (l2 > l1).float().mean().item()
    clipfrac_lower = ((c1 > l3) & (adv < 0)).float().mean().item()
    zero_grad = (((adv > 0) & ((ratio > 1 + CLIP) | (ratio < 1 - CLIP)))
                 | ((adv < 0) & (ratio > CLIP_C))).float()
    q = torch.quantile(ratio.float(), torch.tensor([0.05, 0.5, 0.95]))
    return {
        "ppo_kl": (-nkl).mean().item(),
        "pg_clipfrac": clipfrac,
        "pg_clipfrac_lower": clipfrac_lower,
        "zero_grad_token_frac": zero_grad.mean().item(),
        "zero_grad_frac_letter": zero_grad[:, 0].mean().item(),
        "zero_grad_frac_eos": zero_grad[:, 1].mean().item(),
        "ratio_p05_p50_p95": [round(x, 4) for x in q.tolist()],
        "ratio_letter_p50": ratio[:, 0].median().item(),
        "ratio_max": ratio.max().item(),
        "mean_new_minus_old": (new - old).mean().item(),
        "mean_new_minus_old_letter": (new - old)[:, 0].mean().item(),
    }


def ppo_loss(old, new, adv):
    nkl = torch.clamp(new - old, min=-20.0, max=20.0)
    ratio = torch.exp(nkl)
    l1 = -adv * ratio
    l2 = -adv * torch.clamp(ratio, 1 - CLIP, 1 + CLIP)
    c1 = torch.maximum(l1, l2)
    c2 = torch.min(-adv * CLIP_C, c1)
    return torch.where(adv < 0, c2, c1).mean()


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=160)
    ap.add_argument("--dp", type=int, default=8, help="joint 런 GPU 수(샤드 수)")
    ap.add_argument("--micro", type=int, default=20, help="log_prob_micro_batch_size_per_gpu")
    ap.add_argument("--fwd-rows", type=int, default=4, help="forward를 나눠 도는 행 수(메모리)")
    ap.add_argument("--extra-var-rows", type=int, default=8, help="조건 C에 섞을 다른 길이 행 수")
    ap.add_argument("--onpolicy", action="store_true", help="응답 글자를 정책에서 샘플링, 정답 여부로 advantage")
    ap.add_argument("--grad", action="store_true")
    ap.add_argument("--grad-rows", type=int, default=40, help="update당 solve 행 수(실제 40S)")
    ap.add_argument("--grad-micro", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="모델 없이 토크나이즈·ragged_idx까지 (CPU)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() and not args.dry_run else "cpu"
    job = os.environ.get("SLURM_JOB_ID", "manual")
    out_dir = Path(args.out or ROOT / "azr/outputs/uniform_batch_ab" / job)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    t0 = time.time()
    summary = {"model": MODEL, "adapter": ADAPTER, "frames_root": str(FRAMES_ROOT),
               "rows": args.rows, "dp": args.dp, "micro": args.micro, "device": dev,
               "onpolicy": args.onpolicy, "torch": torch.__version__, "job": job,
               "argv": sys.argv[1:]}
    if dev == "cuda":
        summary["gpu"] = torch.cuda.get_device_name(0)

    # ---- 1. 실제 solver 입력 재구성
    tok, proc = load_processor()
    meta = frame_rows(args.rows)
    rows = [tokenize_row(tok, proc, m["frames"], LETTERS[i % 5]) for i, m in enumerate(meta)]
    for r, m in zip(rows, meta):
        r.update(sha16=m["sha16"], label=m["label"], label_letter=m["label_letter"],
                 letter=LETTERS[rows.index(r) % 5], adv=1.0 if rows.index(r) % 2 == 0 else -1.0)
    # 조건 C의 여분 행은 길이만 다르면 되므로 앞쪽 행의 프레임을 재사용한다
    # (비교 대상은 원래 행뿐이고, 렌더 디렉토리는 스텝당 161개라 160+8은 부족).
    extra = [tokenize_row(tok, proc, meta[k % args.rows]["frames"], LETTERS[k % 5], extra_resp=["."])
             for k in range(args.extra_var_rows)]
    lens = sorted({int(r["attention_mask"].sum()) for r in rows})
    summary["solve_valid_lengths"] = lens
    summary["solve_prompt_len"] = sorted({r["prompt_len"] for r in rows})
    summary["extra_valid_lengths"] = sorted({int(r["attention_mask"].sum()) for r in extra})
    summary["label_hist"] = {c: sum(1 for r in rows if r["label_letter"] == c) for c in LETTERS}
    print(f"[input] rows={args.rows} valid lengths={lens} prompt_len={summary['solve_prompt_len']} "
          f"extra lengths={summary['extra_valid_lengths']} labels={summary['label_hist']} "
          f"({time.time() - t0:.0f}s)", flush=True)
    summary["uniform"] = len(lens) == 1

    model = None
    if not args.dry_run:
        model = load_model(dev)
        print(f"[model] loaded ({time.time() - t0:.0f}s)", flush=True)
        if args.onpolicy:
            summary["onpolicy_sampling"] = sample_letters(model, tok, rows, dev, args.fwd_rows)
            print(f"[onpolicy] sampled letters {summary['onpolicy_sampling']['letter_hist']} "
                  f"accuracy={summary['onpolicy_sampling']['accuracy']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    summary["solve_resp_ids_row0"] = rows[0]["resp_ids"]
    adv = torch.tensor([r["adv"] for r in rows]).unsqueeze(1).expand(args.rows, rows[0]["resp_len"]).clone()
    summary["advantage_pos_frac"] = float((adv[:, 0] > 0).float().mean())

    # ---- 2. driver 변환 (A: 원본 심볼, B: 워크어라운드가 감싼 ray_trainer 심볼, C: 가변)
    import verl.trainer.ppo.ray_trainer as rt
    from video_azr import verl_patches as solver_replay

    td = stack_rows(rows)
    data_A = P.left_right_2_no_padding(td.clone())
    solver_replay.install_uniform_batch_workaround()
    data_B = rt.left_right_2_no_padding(td.clone())
    td_C = stack_rows(rows + extra)
    data_C = P.left_right_2_no_padding(td_C.clone())
    summary["driver_ragged_idx"] = {k: int(d["position_ids"]._ragged_idx)
                                    for k, d in (("A", data_A), ("B", data_B), ("C", data_C))}
    print(f"[driver] ragged_idx A={summary['driver_ragged_idx']['A']} "
          f"B={summary['driver_ragged_idx']['B']} C={summary['driver_ragged_idx']['C']}", flush=True)

    if args.dry_run:
        # 모델 없이 position_ids 파손 여부만 (CPU에서는 A가 에러로 끝날 수 있다)
        for name, data in (("A", data_A), ("B", data_B)):
            bad = tot = 0
            err = None
            try:
                for idx, mb in worker_micro_batches(data, args.dp if args.rows % args.dp == 0 else 1,
                                                    args.micro, dev):
                    if idx is None:
                        summary[f"{name}_worker"] = mb
                        continue
                    _, _, pos, seq_lens = engine_inputs(mb)
                    for j, i in enumerate(idx):
                        L = int(seq_lens[j])
                        exp = rows[i]["position_ids"][0][:, rows[i]["attention_mask"][0].bool()]
                        got = pos[:, j, :L]
                        tot += 1
                        bad += int(got.shape != exp.shape or not torch.equal(got, exp))
            except RuntimeError as e:
                err = str(e)[:120]
            summary[f"{name}_position_mismatch_rows"] = f"{bad}/{tot}" + (f" (error: {err})" if err else "")
            print(f"[dry-run {name}] position mismatch rows {summary[f'{name}_position_mismatch_rows']}", flush=True)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    # ---- 3. 조건별 log-prob
    dp = args.dp if args.rows % args.dp == 0 else 1
    lp = {}
    pos_store = {}
    mism = {}

    def run_condition(name, data, all_rows, n_compare):
        res = [None] * n_compare
        pos_rows = [None] * n_compare
        bad = 0
        for idx, mb in worker_micro_batches(data, dp if len(all_rows) % dp == 0 else 1, args.micro, dev):
            if idx is None:
                summary[f"{name}_worker"] = {k: int(v) for k, v in mb.items()}
                continue
            ids, am, pos, seq_lens = engine_inputs(mb)
            if pos.shape != (4, len(idx), ids.shape[1]):
                raise RuntimeError(f"{name}: padded position_ids shape {tuple(pos.shape)} unexpected")
            lps = response_logprobs(model, all_rows, idx, ids, am, pos, seq_lens, dev, args.fwd_rows)
            for j, i in enumerate(idx):
                if i >= n_compare:
                    continue
                L = int(seq_lens[j])
                got = pos[:, j, :L].cpu()
                exp = all_rows[i]["position_ids"][0][:, all_rows[i]["attention_mask"][0].bool()]
                bad += int(not torch.equal(got, exp))
                pos_rows[i] = got.to(torch.int32).numpy()
                res[i] = lps[j].detach().float().cpu()
        lp[name] = torch.stack(res)
        pos_store[name] = pos_rows
        mism[name] = bad
        print(f"[{name}] position mismatch rows {bad}/{n_compare}  "
              f"logprob row-sum mean {lp[name].sum(1).mean():.4f} ({time.time() - t0:.0f}s)", flush=True)

    run_condition("A", data_A, rows, args.rows)
    run_condition("B", data_B, rows, args.rows)
    run_condition("C", data_C, rows + extra, args.rows)

    # 조건 D: 직접 계산
    res = []
    for s in range(0, args.rows, args.micro):
        idx = list(range(s, min(s + args.micro, args.rows)))
        ids, am, pos, seq_lens = direct_inputs(rows, idx, dev)
        res.extend(response_logprobs(model, rows, idx, ids, am, pos, seq_lens, dev, args.fwd_rows))
    lp["D"] = torch.stack([r.detach().float().cpu() for r in res])
    print(f"[D] logprob row-sum mean {lp['D'].sum(1).mean():.4f} ({time.time() - t0:.0f}s)", flush=True)

    # ---- 4. 비교
    summary["position_mismatch_rows"] = mism
    diffs = {}
    for k in ("A", "B", "C"):
        d = (lp[k] - lp["D"])
        diffs[k] = {
            "token_max_abs": d.abs().max().item(),
            "token_mean_abs": d.abs().mean().item(),
            "letter_mean_abs": d[:, 0].abs().mean().item(),
            "eos_mean_abs": d[:, 1].abs().mean().item(),
            "rowsum_mean_abs": d.sum(1).abs().mean().item(),
            "rows_abs_gt_1e-2": int((d.abs().max(1).values > 1e-2).sum()),
            "rows_abs_gt_1": int((d.abs().max(1).values > 1.0).sum()),
        }
    summary["logprob_diff_vs_D"] = diffs
    summary["logprob_rowsum_mean"] = {k: v.sum(1).mean().item() for k, v in lp.items()}
    summary["logprob_letter_mean"] = {k: v[:, 0].mean().item() for k, v in lp.items()}
    summary["ppo_first_update"] = {
        "old=A,new=D": ppo_stats(lp["A"], lp["D"], adv),
        "old=B,new=D": ppo_stats(lp["B"], lp["D"], adv),
        "old=C,new=D": ppo_stats(lp["C"], lp["D"], adv),
    }
    print(json.dumps({"diff": diffs, "ppo": summary["ppo_first_update"]}, indent=2), flush=True)

    # ---- 5. gradient norm (선택)
    if args.grad:
        lora = [p for n, p in model.named_parameters() if "lora_" in n]
        for p in lora:
            p.requires_grad_(True)
        try:
            model.base_model.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            model.base_model.model.enable_input_require_grads()
        except Exception as e:  # noqa: BLE001
            print(f"[grad] gradient checkpointing unavailable: {e}", flush=True)
        gres = {}
        idx_all = list(range(min(args.grad_rows, args.rows)))
        n_micro = max(1, len(idx_all) // args.grad_micro)
        for old_name in ("A", "B"):
            model.zero_grad(set_to_none=True)
            for s in range(0, len(idx_all), args.grad_micro):
                idx = idx_all[s: s + args.grad_micro]
                ids, am, pos, seq_lens = direct_inputs(rows, idx, dev)
                new = torch.stack(response_logprobs(model, rows, idx, ids, am, pos, seq_lens, dev,
                                                    args.grad_micro, grad=True))
                old = lp[old_name][idx].to(dev)
                loss = ppo_loss(old, new, adv[idx].to(dev)) / n_micro
                loss.backward()
            gn = torch.sqrt(sum((p.grad.float().norm() ** 2) for p in lora if p.grad is not None)).item()
            gres[f"old={old_name}"] = gn
            print(f"[grad] old={old_name}: LoRA grad norm {gn:.6e}", flush=True)
        gres["ratio_A_over_B"] = gres["old=A"] / max(gres["old=B"], 1e-30)
        summary["solver_grad_norm"] = {
            **gres, "rows": len(idx_all), "micro": args.grad_micro,
            "note": ("advantage " + ("정답 여부 ±1 (on-policy 샘플)" if args.onpolicy else "±1 교대(합성)")
                     + ", vanilla PPO token-mean, LoRA 파라미터 L2 norm")}

    summary["elapsed_s"] = round(time.time() - t0, 1)
    np.savez_compressed(
        out_dir / "arrays.npz",
        **{f"logprob_{k}": v.numpy() for k, v in lp.items()},
        **{f"position_ids_{k}": np.stack(v) for k, v in pos_store.items() if all(x is not None for x in v)},
        position_ids_D=np.stack([r["position_ids"][0][:, r["attention_mask"][0].bool()].to(torch.int32).numpy()
                                 for r in rows]),
        advantage=adv[:, 0].numpy(),
        letters=np.array([r["letter"] for r in rows]),
        label_letters=np.array([r["label_letter"] for r in rows]),
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[done] {out_dir}")


if __name__ == "__main__":
    main()
