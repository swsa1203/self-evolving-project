"""평가셋 예측의 혼동행렬. "무엇을 무엇으로 착각하는가"를 본다.

학습 중 평가(validation.py)는 채점 결과를 correct/wrong/parse_fail 로만 접어 저장한다.
따라서 클래스별 정확도까지는 wandb 에 남지만 "틀렸을 때 무엇이라고 답했는가"는 어디에도
남지 않는다. 그 한 칸을 채우려고 체크포인트를 다시 태우는 스크립트다.

여기서 갈리는 두 가지 오류를 특히 따로 뽑아 준다:
  * 놓침(miss)    -- 정답이 does_not_move 인데 움직인다고 답한 비율.
                     클래스별 정확도로도 구할 수 있다(1 - acc).
  * 헛봄(false alarm) -- 정답이 움직임인데 does_not_move 라고 답한 비율.
                     이건 클래스별 정확도에서 절대 나오지 않는다. does_not_move 정확도가
                     0에 가까울 때, 모델이 "정지라는 선택지를 아예 안 쓰는" 것인지
                     "정지를 남발하면서도 정작 정지 문제만 틀리는" 것인지를 가른다.

vLLM chat API 는 우리가 쓰는 {"type":"video", "video":[경로들]} 형식을 안 받는다(학습은 verl
자체 경로를 타서 무관). 그래서 프로세서로 프롬프트를 직접 만들고 프레임 배열을 넘긴다.

환경변수:
  MODEL_OVERRIDE  병합된 체크포인트 경로 (없으면 학습 전 기반 모델)
  EVAL_SET        평가 spec json (기본: data/motionworld/eval_specs.json)
  N_MCQ           문제당 회전 수 (기본 10 = 학습 중 평가와 같은 400행)
  TAG             출력 앞에 붙일 이름표
"""
import os, sys, re, tempfile, collections
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
ROOT = "/data/lwi2765/repos/motion-understanding/videomaze"
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/azr")
import numpy as np
from PIL import Image
from video_azr.environment import MotionEnvironment
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

BASE = ("/data/mreraser/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/"
        "89644892e4d85e24eaac8bacfd4f463576704203")
MODEL = os.environ.get("MODEL_OVERRIDE") or BASE
TAG = os.environ.get("TAG", "")
N_MCQ = int(os.environ.get("N_MCQ", "10"))
print(f"### {TAG}\n모델: {MODEL}", flush=True)

TEXT2CLS = [("moves to the right", "right"), ("moves to the left", "left"),
            ("moves up", "up"), ("moves down", "down"),
            ("does not move", "does_not_move")]


def options_of(prompt):
    """보기 글자(A~E) -> 클래스. 회전마다 배치가 달라 프롬프트에서 직접 읽는다."""
    out = {}
    for m in re.finditer(r"^([A-E])\.\s+(.+?)\s*$", prompt, re.M):
        s = m.group(2).lower()
        for t, c in TEXT2CLS:
            if t in s:
                out[m.group(1)] = c
                break
    return out


env = MotionEnvironment(config_path=ROOT + "/azr/data/motionworld/config.json",
                        asset_root=ROOT + "/azr/data/motionworld/assets",
                        out_root=tempfile.mkdtemp(), write_video=False)
EVAL = os.environ.get("EVAL_SET") or ROOT + "/azr/data/motionworld/eval_specs.json"
print(f"평가셋: {EVAL}", flush=True)
specs = env.load_eval_specs(EVAL)
rows = []
for i, s in enumerate(specs):
    fr = env.render(s, 0)
    rows.extend(env.build_solver_rows(s, fr, f"e{i}", replay=False, n_mcq=N_MCQ))
print(f"평가 행 {len(rows)}개 (문제 {len(specs)} x {N_MCQ}회전)", flush=True)

proc = AutoProcessor.from_pretrained(BASE, use_fast=True)
# verl 의 model_merger 는 LoRA 를 본체에 합치지 않고 lora_adapter/ 로 따로 저장한다.
# 본체만 태우면 학습 전 모델을 재게 되므로(실제로 한 번 그렇게 재서 학습 전과 소수점까지
# 같은 표가 나왔다) 어댑터가 있으면 반드시 함께 태운다.
ADAPTER = os.path.join(MODEL, "lora_adapter")
USE_LORA = os.path.isdir(ADAPTER)
print(f"LoRA 어댑터: {'적용 ' + ADAPTER if USE_LORA else '없음 (학습 전 모델)'}", flush=True)
llm = LLM(model=MODEL, gpu_memory_utilization=0.80, max_model_len=4608,
          enforce_eager=True, dtype="bfloat16",
          enable_lora=USE_LORA, max_lora_rank=16)
reqs = []
for r in rows:
    vid = np.stack([np.array(Image.open(p).convert("RGB")) for p in r["images"]])
    # 이 vLLM 버전은 (배열, 메타데이터) 튜플을 요구한다. 우리 클립은 0.5초 간격 8장이라
    # 초당 2장이고, do_sample_frames=False 로 두어 프레임을 다시 뽑지 않게 한다.
    meta = {"fps": 2.0, "duration": len(vid) / 2.0, "total_num_frames": len(vid),
            "frames_indices": list(range(len(vid))), "video_backend": "opencv",
            "do_sample_frames": False}
    msgs = [{"role": "user", "content": [{"type": "video"},
                                         {"type": "text", "text": r["prompt_text"]}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    reqs.append({"prompt": text, "multi_modal_data": {"video": (vid, meta)}})
from vllm.lora.request import LoRARequest
lora_req = LoRARequest("ckpt", 1, ADAPTER) if USE_LORA else None
out = llm.generate(reqs, SamplingParams(temperature=0.0, max_tokens=8),
                   lora_request=lora_req)

CLS = ["right", "left", "up", "down", "does_not_move"]
STATIC = "does_not_move"
conf = collections.defaultdict(collections.Counter)
for r, o in zip(rows, out):
    ch = next((c for c in o.outputs[0].text.strip().upper() if c in "ABCDE"), None)
    pred = options_of(r["prompt_text"]).get(ch, "parse_fail") if ch else "parse_fail"
    conf[r["answer_label"]][pred] += 1

print(f"\n=== [{TAG}] 혼동행렬 (행 = 실제 정답, 열 = 모델이 고른 답) ===")
print(f"{'정답 \\ 답':<16}" + "".join(f"{c[:6]:>8}" for c in CLS)
      + f"{'실패':>7}{'정답률':>8}")
for t in CLS:
    row = conf[t]; n = sum(row.values()) or 1
    print(f"{t:<16}" + "".join(f"{row.get(c, 0):>8}" for c in CLS)
          + f"{row.get('parse_fail', 0):>7}{row.get(t, 0) / n:>8.2f}")
tot = collections.Counter()
for t in CLS:
    tot.update(conf[t])
n_all = sum(tot.values()) or 1
print("\n모델이 고른 답의 분포: "
      + "  ".join(f"{c}={tot.get(c, 0)}({tot.get(c, 0) / n_all:.1%})" for c in CLS)
      + f"  실패={tot.get('parse_fail', 0)}")

# 사용자가 물은 두 오류를 명시적으로 뽑는다.
n_static = sum(conf[STATIC].values()) or 1
miss = n_static - conf[STATIC].get(STATIC, 0)
n_move = sum(sum(conf[t].values()) for t in CLS if t != STATIC) or 1
fa = sum(conf[t].get(STATIC, 0) for t in CLS if t != STATIC)
print(f"\n[{TAG}] 정지 관련 두 오류")
print(f"  놓침   정답=정지인데 정지 아니라고: {miss}/{n_static} = {miss / n_static:.1%}")
print(f"  헛봄   정답=움직임인데 정지라고  : {fa}/{n_move} = {fa / n_move:.1%}")
for t in CLS:
    if t == STATIC:
        continue
    n = sum(conf[t].values()) or 1
    print(f"    - {t:<14} 정지라고 답함 {conf[t].get(STATIC, 0):>4}/{n:<4} = "
          f"{conf[t].get(STATIC, 0) / n:.1%}")

# vLLM 은 멀티모달 입력을 쓰면 결과를 다 내고도 워커 스레드가 안 닫혀 프로세스가 종료되지
# 않는다(잡 181980 32분, 181983 51분, 182046 은 2시간 38분을 헛돌았다). 측정은 끝났고
# 남은 건 정리뿐이므로 강제 종료한다. 여러 체크포인트를 순회하는 스크립트에서는 이게
# 없으면 첫 번째에서 영영 막힌다.
#
# 다만 os._exit 만으로는 부족하다. vLLM v1 은 엔진을 별도 프로세스(EngineCore)로 띄우므로
# 부모만 즉사시키면 그 자식이 고아가 되어 GPU 메모리를 그대로 쥔 채 남는다. 잡 182267 이
# 그렇게 죽었다: 학습 전 모델은 정상으로 끝났는데 다음 체크포인트가 "free 5.2/23.65 GiB"
# 로 거부당했다. 같은 잡 안에서 모델을 갈아 끼우려면 나가기 전에 자식을 먼저 거둬야 한다.
# (SLURM 은 잡이 끝날 때 청소하므로 잡 사이에서는 문제가 안 보였다.)
sys.stdout.flush(); sys.stderr.flush()
try:
    import multiprocessing
    for _child in multiprocessing.active_children():
        _child.kill()
        _child.join(timeout=10)
except Exception as e:  # 정리 실패가 측정 결과를 덮게 두지 않는다
    print(f"[warn] 자식 프로세스 정리 실패: {e}", flush=True)
os._exit(0)
