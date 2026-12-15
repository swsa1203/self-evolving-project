> **R0 세대 기록**: 이 모듈은 2026-08-07 `motionworld/r0/`로 옮겨졌다가 2026-09-20에 삭제됐다. 아래는 당시 코드 해설이다.

# `motionworld/model_client.py` — 모델과의 경계

원본: [`motionworld/model_client.py`](../../../motionworld/model_client.py) (349줄)

루프는 **모델 클래스 이름을 모른다.** 두 메서드만 안다:

```python
ask_text(prompt) -> str
ask_video(frames, prompt) -> str
```

네 backend가 이 둘을 구현한다. 그리고 **`local`만 torch를 import하며, 그것도 생성자
안에서 지연**한다 — `spec → 픽셀`은 닫힌 수식이고 GPU에 의존하면 안 되기 때문이다.

---

## 공통 헬퍼

```python
def _as_pil(frame):        # Path / ndarray / PIL → RGB PIL
def _data_url(img):        # PIL → "data:image/png;base64,..."
def _resolve_snapshot(p):  # HF 캐시 루트 → snapshots/<hash>/
```

**`_resolve_snapshot`이 필요한 이유.** 모델 경로가
`/data/.../models--Qwen--Qwen3-VL-8B-Instruct`처럼 **HuggingFace 캐시 레이아웃**이면 실제
가중치는 `snapshots/<hash>/` 아래에 있다. 둘 다 받아준다.

```python
snaps = p / "snapshots"
if snaps.is_dir():
    return sorted(d for d in snaps.iterdir() if d.is_dir())[-1]
return p
```

---

## `StubModel` — 모델 없이 루프 전체를 돌리기

```python
class StubModel:
    def __init__(self, text_response=None, video_response="A", **_):
        self._text = list(text_response) if isinstance(text_response, list) else [text_response]
        ...
    def ask_text(self, prompt, **_):
        out = self._text[self._ti % len(self._text)]; self._ti += 1; return out
```

**리스트를 주면 순환한다.** 이게 테스트에서 중요하다 — 정답·오답·파싱실패 경로를 한
드라이런에서 전부 태울 수 있다.

기본 텍스트 응답은 **유효한 노브 JSON 하나**다. 그래서 인자 없이도 루프가 끝까지 돈다.

**GPU도 가중치도 없이 배관 전체를 검증**하는 것이 존재 이유다. 실제 테스트가
`_varied_stub()`으로 제안 4종 + 파싱실패 1 + 내용기각 1을 섞어 돌린다.

---

## `LocalHFModel` — Qwen3-VL를 프로세스 안에서

```python
def __init__(self, model_path=DEFAULT_LOCAL_MODEL, *, dtype="bfloat16",
             device_map="cuda:0", max_new_tokens=16,
             propose_temperature=1.0, solve_temperature=1.0, top_p=1.0, **_):
    import torch                                          # ← 지연 import
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
```

**지연 import가 설계다.** 이 파일을 import해도 torch가 안 딸려온다. `stub`만 쓰는 테스트가
GPU 없는 환경에서 돈다.

### `_generate` — 실제 호출

```python
text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = self.processor(text=[text], images=images or None, return_tensors="pt")
inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

kwargs = {"max_new_tokens": max_new_tokens or self.max_new_tokens}
if temperature > 0.0:
    kwargs.update(do_sample=True, temperature=temperature, top_p=self.top_p)
else:
    kwargs["do_sample"] = False

with torch.inference_mode():
    out = self.model.generate(**inputs, **kwargs)
trimmed = out[0][inputs["input_ids"].shape[1]:]           # ← 입력 프리픽스 제거
return self.processor.decode(trimmed, skip_special_tokens=True).strip()
```

**`trimmed`가 중요하다.** `generate`는 입력 토큰을 포함한 전체 시퀀스를 돌려준다. 프리픽스를
안 자르면 응답에 **프롬프트 전체가 섞여** 채점이 엉망이 된다.

**`max_new_tokens=16`이 기본인 이유.** solver 응답은 `"D"`나 `"moves right"`처럼 짧다.
넉넉히 잡으면 모델이 설명을 붙이고, 그러면 파싱이 어려워지고 느려진다. proposer는 JSON을
써야 하므로 `ask_text`가 256으로 올린다.

### 온도 — 두 역할 모두 1.0

```python
propose_temperature: float = 1.0
solve_temperature: float = 1.0
```

**초기에는 solver를 greedy(0.0)로 두었고, 그 근거를 이렇게 적어두었다:**

> *"Solving. Greedy by default: we want the model's best answer, not a sample."*

**롤아웃 목적에는 이 논리가 틀렸다.** `r̄`는 **난이도 측정값**이고, 그러려면 모델의
확률분포에서 뽑아야 한다. greedy면 회전판마다 답이 하나로 고정되므로 5개 회전판에서

```
r̄ = (맞은 회전판 수) / 5  ∈  {0, 0.2, 0.4, 0.6, 0.8, 1.0}
```

**실측으로 확인됐다** — 완주한 50스텝 실행의 721개 clip이 **전부 0.2의 배수**였고
**74.8%가 0 또는 1**이었다. `r̄`가 0이나 1이면 proposer 보상이 0이고 GRPO 그룹 대비도 없어
**gradient가 0**이다. 학습에 쓸 수 있는 clip이 25%뿐이었고, **원인은 데이터가 아니라
디코딩 설정**이었다.

AZR의 구분이 맞다 — **학습 롤아웃은 샘플링, 벤치마크 평가는 greedy.** probe는
`temperature=0.0`을 명시적으로 넘겨 greedy를 유지한다.

### seed를 주지 않는다

```python
# Deliberately unseeded. torch.manual_seed is process-global, so making sampling
# reproducible would mean serialising every sampled call behind one lock -- and
# sampled calls are now the bulk of the work, so that would undo the point of
# running a replica per GPU.
```

**`torch.manual_seed`가 프로세스 전역**이라는 것이 문제의 뿌리다. 복제본이 8개인데 각자
seed를 걸면 서로를 덮어쓴다. 락으로 직렬화하면 병렬성이 사라진다.

**선택**: 롤아웃은 본질적으로 확률적 측정이므로 재현성을 포기한다. **재현이 필요한 곳은
전부 영향받지 않는다** — 렌더링과 정답 계산은 결정론이고 probe는 greedy다.

---

## `ReplicaPool` — GPU당 모델 하나

```python
class ReplicaPool:
    def __init__(self, model_path=..., *, n_gpus=None, **kwargs):
        n = min(n_gpus, torch.cuda.device_count()) if n_gpus else torch.cuda.device_count()
        self.replicas = [LocalHFModel(model_path, device_map=f"cuda:{i}", **kwargs)
                         for i in range(n)]
        self._free = queue.Queue()
        for r in self.replicas: self._free.put(r)

    def ask_video(self, frames, prompt, **kw):
        r = self._free.get()          # 빌 때까지 블록
        try:    return r.ask_video(frames, prompt, **kw)
        finally: self._free.put(r)    # 반드시 반환
```

**왜 샤딩이 아니라 복제인가.** 8B 모델은 한 카드(24GB)에 bf16 16.3GB로 들어간다. 샤딩해도
얻는 게 없다. 반면 루프의 비용은 **서로 독립인 비전 호출 수백 번**이다 — 16 clip × 11
롤아웃 = 176회가 아무것도 공유하지 않는다. **통째 복제본이 서로 다른 clip을 푸는 것**이
맞는 모양이다.

**blocking queue를 쓰는 이유.** 스케줄링을 직접 안 짜도 **복제본당 정확히 하나의 호출**만
in-flight가 된다. `finally`가 반환을 보장하므로 예외가 나도 복제본이 새지 않는다.

**GIL에도 불구하고 병렬성이 있는 이유.** `generate`는 시간의 대부분을 CUDA 커널에서 보내며
그동안 GIL을 놓는다. 천장은 파이썬 디코드 루프이지 병렬성 자체가 아니다.

`__len__`이 있어서 `LoopRunner`가 이걸 **worker 수**로 쓴다.

---

## `OpenAICompatibleModel` — 표준 라이브러리만으로

```python
req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, method="POST")
req.add_header("Content-Type", "application/json")
if self.api_key: req.add_header("Authorization", f"Bearer {self.api_key}")
```

**`requests`나 `openai` 패키지를 안 쓰는 이유.** 모델을 서빙하는 방식은 **배포 선택**이지
이 저장소의 의존성이 아니다. `urllib`로 충분하다.

**모든 실패를 `ModelError`로 모은다** — HTTP 오류, 타임아웃, 응답 구조 이상 전부. 호출부가
예외 종류를 구분할 필요가 없고, 루프는 이걸 잡아 **응답 문자열로 기록**한다(실행이 죽지
않는다).

```python
except ModelError as e:
    raw = f"<model error: {e}>"      # 채점에서 parse_fail이 된다
```

영상은 8장을 **base64 data URL**로 content 배열에 넣는다.

환경변수: `MW_API_BASE`, `MW_API_KEY`, `MW_TEXT_MODEL`, `MW_VIDEO_MODEL`. **키는 코드에도
커밋에도 로그에도 남지 않는다.**

---

## `get_model` — 팩토리

```python
BACKENDS = {"stub": StubModel, "local": LocalHFModel,
            "local-pool": ReplicaPool, "openai": OpenAICompatibleModel}

def get_model(name="stub", **kwargs):
    cls = BACKENDS[name]        # 없으면 ValueError with known list
    return cls(**kwargs)
```

루프는 이 함수와 두 `ask_*` 메서드만 의존한다. backend를 추가해도 루프 코드는 안 바뀐다.
