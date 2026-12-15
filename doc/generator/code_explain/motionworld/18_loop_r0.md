> **R0 세대 기록**: 이 모듈은 2026-08-07 `motionworld/r0/`로 옮겨졌다가 2026-09-20에 삭제됐다. 아래는 당시 코드 해설이다.

# `motionworld/loop_r0.py` — 순환의 오케스트레이션

원본: [`motionworld/loop_r0.py`](../../../motionworld/loop_r0.py) (665줄)

**이름은 self-play 루프지만 학습이 없다.** gradient update가 한 줄도 없다. 목적은 두 가지다 —
**순환이 실제로 닫히는지 확인**하고, **R1이 최적화할 수치들의 분포를 미리 보는 것**.

각 단계의 상세는 [`../self_play/`](../self_play/)에 있고, 여기서는 **이 파일이 그 조각들을
어떻게 엮는가**를 본다.

---

## `METRIC_FIELDS` — 계기판의 스키마

36개 컬럼이 모듈 상단에 **튜플로 고정**되어 있다.

```python
METRIC_FIELDS: tuple[str, ...] = (
    "step", "wall_s",
    "proposed", "parse_fail", "content_reject", "accepted", "topped_up", "valid_rate",
    "reject_bound", ..., "knob_entropy_direction", ...,
    "shortcut_baseline_recent", "shortcut_recent_n", ...,
    "probe_mcq_acc", "probe_gap", "probe_lift", ...)
```

**왜 튜플로 고정하나.** CSV 헤더가 실행마다 달라지면 두 실행을 비교할 수 없다. 행을 쓸 때
`{k: row.get(k, "") for k in METRIC_FIELDS}`로 **없는 값은 빈칸**이 된다 — 0이 아니라
**"재지 않음"**이다.

---

## `_entropy` — 다양성 측정

```python
def _entropy(values):
    counts = Counter(values); n = len(values)
    h = -sum((c/n) * math.log2(c/n) for c in counts.values())
    return float(abs(h))          # 한 범주만 있으면 -0.0이 나온다
```

**`abs()`가 붙은 이유가 사소하지만 실제 문제였다.** 한 범주만 있으면 `p=1`, `log2(1)=0`이라
`-1 × 0 = -0.0`이 되고, CSV에 `-0.0`으로 찍힌다. 붕괴 상태를 보여주는 칸에 마이너스 부호가
붙으면 읽는 사람이 멈칫한다.

**무엇을 보나.** 5개 범주면 최대 `log2(5) ≈ 2.32`. **0에 가까우면 제안이 한 종류로
붕괴**했다는 뜻이다.

---

## `zero_spec` / `SEED_BATCH_FACTOR` — 콜드 스타트

```python
SEED_BATCH_FACTOR = 4          # AZR의 Seed Batch Factor

def zero_spec(cfg, render):
    return spec_from_knobs(
        {"direction": "right", "speed_pct": 6.0, "size_px": 20.0,
         "start_xy": [90.0, 224.0], "foreground": "circle",
         "background": "plain", "is_static": False},
        seed=1, cfg=cfg, render=render)
```

**AZR의 `def f(x): return x` + `"Hello World"`에 해당한다.** 버퍼가 완전히 빌 때만 쓰이는
손으로 쓴 유효 clip 하나다.

**필수는 아니다** — 모델은 스키마만 보고도 시작할 수 있다. 다만 차가운 제안자에게 **구체적인
합법 예시 하나**를 주는 것이 step 1의 실패 모드를 하나 없앤다. docstring에 그렇게 적혀 있다.

---

## `LoopRunner.__init__` — 무엇을 들고 있나

```python
self.n_workers = len(model) if hasattr(model, "__len__") else 1
```

**모델이 `__len__`을 가지면 복제본 풀**이고 그 수가 worker 수가 된다. 단일 모델이면 1이라
순차 실행이다. 루프는 backend 클래스를 몰라도 병렬성을 알 수 있다.

```python
self.rollout_temperature = rollout_temperature   # 1.0. probe는 0.0을 명시적으로 넘김
self.shortcut_window = shortcut_window           # 200
self.buffer = Buffer(self.cfg)                   # 빈 채로 시작
```

`Buffer.load`를 부르지 않는다 — 매 실행이 백지에서 시작하고 시딩이 채운다.

---

## `seed_buffer` — 0단계

```python
def seed_buffer(self, target_size=None, max_rounds=20):
    target_size = target_size or self.batch_size * SEED_BATCH_FACTOR    # 64
    self.buffer.add(zero_spec(self.cfg, self.render), None, 0)
    for rnd in range(max_rounds):
        if len(self.buffer) >= target_size: break
        for i, target in enumerate(self._assign_targets(self.batch_size)):
            spec, outcome, _ = self._propose_one("generate", rng, -rnd-1, i, target)
            if outcome != "proposed": continue
            if validate(spec, registry=..., cfg=...): continue
            self.buffer.add(spec, None, 0)          # ← r_bar = None
```

**핵심은 solve를 건너뛴다는 것이다.** propose + validate만 하므로 **비전 호출 0, 렌더링 0**.
짧은 텍스트 생성 수백 번이라 거의 공짜다. 실측 라운드당 9~12개씩 쌓여 6~7라운드에 64개.

**`r_bar=None`으로 넣는다.** 아직 안 풀었으므로 난이도를 모른다. 프롬프트에 `"unknown"`으로
표시된다.

**`step=-rnd-1`**로 음수 step을 쓴다. 시딩 제안의 seed가 본 실행 step과 충돌하지 않게 한다.

**`max_rounds`가 있는 이유.** 제안자가 계속 실패하면 무한 루프가 된다. 목표에 못 미쳐도
20라운드에서 멈추고 있는 만큼으로 시작한다.

---

## `_assign_targets` — 답 클래스 배정

```python
static_every = max(round(1 / max(cfg.static_clip_fraction, 1e-9)), 1)   # 0.10 → 10
for i in range(n):
    if (i + 1) % static_every == 0:
        out.append({"is_static": True})
    else:
        out.append({"direction": DIRECTIONS_4[moving % 4]}); moving += 1
```

**왜 필요했나.** 자유롭게 두었더니 **721개 제안 중 정지 clip 0개**. 다섯 답 중 하나가
데이터에 통째로 없었다.

**`moving` 카운터가 따로 도는 것**에 주목한다. 정지가 끼어들어도 네 방향의 순환이 안 깨진다.

`run_step`에서 스텝마다 배정 순서를 회전시킨다:

```python
shift = step % max(len(targets), 1)
targets = targets[shift:] + targets[:shift]
```

**같은 인덱스가 늘 같은 클래스를 받으면** generate/mutation 모드(`i % 2`)와 결합되어
"오른쪽은 항상 generate" 같은 상관이 생긴다.

---

## `_propose_one` — 제안 하나

```python
refs = self.buffer.sample_refs(P.N_REFS, rng)
prompt = P.propose_prompt(refs, mode if refs else "generate", self.cfg, target)
try:    raw = self.model.ask_text(prompt)
except ModelError as e:  return None, "parse_fail", {"model_error": ...}
try:    knobs = P.parse_proposal(raw)
except ValueError as e:  return None, "parse_fail", {"why": ...}
missing = [k for k in ("size_px", "start_xy") if k not in knobs]
if missing: return None, "parse_fail", {"why": f"missing knobs {missing}"}
try:    spec = spec_from_knobs(knobs, seed=abs(hash((self.seed, step, i))) % (2**31), ...)
except KnobError as e:  return None, "parse_fail", {"why": ...}
return spec, "proposed", {"knobs": knobs}
```

**`mode if refs else "generate"`** — 버퍼가 비면 mutation이 불가능하다(고칠 대상이 없다).

**네 가지 실패가 전부 `parse_fail`로 모인다**: 모델 오류, JSON 파싱 실패, 필수 노브 누락,
구조적 노브 오류. 셋 다 "제안이 형식을 못 지켰다"는 같은 범주이고 보상 −0.5를 받는다.

**seed가 `hash((self.seed, step, i))`인 이유.** 같은 실행 안에서 제안마다 다른 seed가
필요하고(색·에셋이 다르게 뽑히도록), 실행 간에는 재현 가능해야 한다.

---

## `_solve_mcq` / `_solve_open`

```python
def _solve_mcq(self, frames, question):
    for i in range(self.n_rollouts):          # 10
        rot = i % len(question.rotations)     # 5개에 2회씩
        try:
            raw = self.model.ask_video(frames, P.solve_prompt(question, rot),
                                       temperature=self.rollout_temperature)
        except ModelError as e:
            raw = f"<model error: {e}>"       # 실행을 죽이지 않는다
        grades.append(qa.grade(question, raw, rot))
    r_bar = mean(1.0 if g == "correct" else 0.0 for g in grades)
```

**회전판을 균등 배분하는 이유.** `r̄`가 "모델이 B를 좋아함" 같은 **위치 편향을 난이도로
오인**하는 것을 막는다.

**모델 오류를 문자열로 바꾸는 것**이 중요하다. 예외를 그대로 올리면 GPU 하나가 잠깐
실패했다고 50스텝 실행이 죽는다. 채점에서 `parse_fail`이 되어 계기판에 남는다.

`_solve_open`은 `temperature` 인자를 받는다 — 루프는 1.0, probe는 0.0을 넘긴다.

---

## `run_step` — 한 스텝 전체

### 1~2단계: 제안과 검증

```python
for i in range(self.batch_size):
    mode = "generate" if i % 2 == 0 else "mutation"       # 1:1
    spec, outcome, _ = self._propose_one(mode, rng, step, i, targets[i])

for spec in specs:
    rej = validate(spec, registry=self.registry, cfg=self.cfg)
    if rej:
        reject_counts.update(_rejection_counts(rej))
        self._log_reject(step, knobs_from_spec(spec), [...])   # rejected.jsonl
    else:
        accepted.append(spec)
```

**기각된 제안의 노브를 파일로 남긴다.** 수락 0인 스텝은 제안을 적어두지 않으면 진단이
불가능하다. 실제로 이 로그가 프롬프트의 "끝값 40" 문제와 `up` 방향 문제를 특정해 주었다.

### 3단계: 배치 충전

```python
n_fresh = len(accepted)
if len(accepted) < self.batch_size and len(self.buffer):
    pool = [r.spec for r in self.buffer.records]
    pick = rng.choice(len(pool), size=min(shortfall, len(pool)), replace=False)
    accepted += [pool[i] for i in pick]
    topped_up = len(accepted) - n_fresh
```

**왜 필요한가.** 통과분이 8~11/16이면 배치가 의도한 크기의 50~70%로 돈다. GPU 절반이 놀고
통계가 얇아진다.

**낭비가 아닌 이유.** 오래된 clip을 다시 푸는 것은 **그 clip의 `r̄` 재측정**이다. 온도 1.0
샘플링이므로 같은 clip이라도 매번 다른 롤아웃이 나오고, 결과가 버퍼에 갱신된다.

**`valid_rate`는 `n_fresh`로만 계산한다** — top-up이 제안 품질을 가리면 안 된다.

### 4단계: 렌더

```python
with ThreadPoolExecutor(max_workers=8) as pool:
    futures = {pool.submit(render_clip, s, root, spec_sha256(s)[:16],
                           registry=..., cfg=..., write_video=False): s for s in accepted}
```

`write_video=False` — mp4는 사람이 볼 때만. clip id는 spec 해시 앞 16자.

### 5단계: 풀기 (병렬)

```python
def solve_one(spec):
    frames = frames_by_sha[spec_sha256(spec)]
    mcq, opn = qa.build_questions(spec, self.cfg)
    r_bar, grades, _ = self._solve_mcq(frames, mcq)
    open_grade, _ = self._solve_open(frames, opn, temperature=self.rollout_temperature)
    return mcq, r_bar, grades, open_grade

solved = self._map(solve_one, accepted)
```

### 6~8단계: 채점·보상·기록

```python
shortcut_labels, shortcut_confs = classify_position_shortcut(accepted, self.buffer_specs() or None)
for k, (spec, (mcq, r_bar, grades, open_grade)) in enumerate(zip(accepted, solved)):
    for g in grades:
        s = R.score_sample("mcq", g, conf, is_static, self.cfg)
        solver_rewards.append(s.reward); loss_weights.append(s.loss_weight)
    ...
    self.buffer.add(spec, r_bar, step)          # ← 순환이 닫힌다
```

**`classify_position_shortcut`이 버퍼를 참조로 받는다.** 제안 배치는 16개뿐이라 자기
자신으로는 히스토그램을 못 세운다.

**이 호출이 `buffer.add`보다 앞에 있는 것**이 맞다 — 참조는 **과거** 제안이어야 한다.

### 편법 기준선 — 배치가 아니라 창

```python
window = self._recent_specs(self.shortcut_window)      # 최근 200개
if len(window) >= self.MIN_BASELINE_N:                 # 50
    rep = position_shortcut_accuracy(window)
    row["shortcut_baseline_recent"] = ...
    row["shortcut_recent_n"] = len(window)
```

**초기 버전은 이 컬럼이 통째로 비어 있었다.** `len(accepted) >= 50`을 조건으로 걸었는데
`accepted`는 `batch_size`인 16을 넘을 수 없다. **조건이 영원히 거짓**이라 README에서
"the graph to watch"라고 적어둔 그래프가 50스텝 내내 빈칸이었다.

**가드는 옳았고 단위가 틀렸다.** 16개짜리 히스토그램은 아무것도 말해주지 않고, 원래 묻고
싶은 것은 최근 추세다.

---

## `_map` — 순서를 보존하는 병렬 실행

```python
def _map(self, fn, items):
    if self.n_workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    out = [None] * len(items)
    with ThreadPoolExecutor(max_workers=self.n_workers) as pool:
        futures = {pool.submit(fn, x): i for i, x in enumerate(items)}
        for fut, i in futures.items():
            out[i] = fut.result()
    return out
```

**`out[i] = ...`로 인덱스에 되돌리는 것이 핵심이다.** 채점 코드가 `zip(accepted, solved)`를
하므로 **순서가 섞이면 각 clip의 성적이 엉뚱한 spec에 붙는다.** `append`를 쓰면 완료 순서로
쌓여 조용히 틀린다.

worker가 1이면 스레드를 아예 안 만든다 — 스텁 테스트가 빨라진다.

---

## `run_probe` — 동결 세트 평가

```python
n = min(self.probe_subset, len(self._probe))
idx = [(self._probe_cursor + i) % len(self._probe) for i in range(n)]
self._probe_cursor = (self._probe_cursor + n) % len(self._probe)
```

**커서를 돌려 매번 다른 200개**를 본다. 50스텝이면 5회 × 200 = 1,000개로 전체를 한 바퀴.

```python
responses.append(self.model.ask_video(frames, P.solve_prompt(mcq, rot), temperature=0.0))
...
og, _ = self._solve_open(frames, opn, temperature=0.0)
```

**probe만 greedy다.** 평가는 재현 가능해야 한다. 실제로 두 독립 실행의 probe 결과가
소수점까지 같았다.

### 오답 태그 복원

```python
for rot, raw in enumerate(responses):
    if qa.grade(mcq, raw, rot) == "wrong":
        picked = self._picked_label(mcq, raw, rot)
        if picked is not None:
            tag_counts[mcq.option_tags[mcq.options.index(picked)]] += 1
        break                     # 첫 오답 회전판만
```

**틀린 회전판에서 모델이 실제로 고른 라벨을 복원**해 distractor 종류를 센다. `_picked_label`이
`qa`의 내부 매처를 재사용한다.

### 기준선 보류

```python
if len(subset) >= self.MIN_BASELINE_N:
    ...
```

표본이 격자보다 적으면 히스토그램이 산술적 이유로 1.0을 내놓는다. **의미 없는 수치를
계기판에 싣느니 빈칸으로 둔다.**

---

## `run` — 시딩 후 반복

```python
def run(self, steps, seed_first=True):
    if seed_first and not len(self.buffer):
        n = self.seed_buffer()
        print(f"seeded: {n} specs")
    for step in range(1, steps + 1):
        res = self.run_step(step)
        print(f"step {step:3d}  accepted {...}  r_bar {...}  shortcut {...}  {...}s")
    self.buffer.save(self.out_dir / "buffer.json")
```

**버퍼는 실행 끝에 한 번 저장한다.** 매 스텝 저장하면 수백 개 spec을 계속 다시 쓰게 된다.

---

## CLI

```bash
python -m motionworld.r0.loop_r0 --steps 50 --model local-pool --n-gpus 8 \
    --batch-size 16 --n-rollouts 10 --probe probe/probe.json \
    --probe-every 10 --probe-subset 200 --seed 0 --out runs/r0
```

주요 인자: `--rollout-temperature`(기본 1.0), `--no-seed`(시딩 건너뛰기),
`--shortcut-window`(기본 200), `--no-assets`, `--keep-frames`.

`--no-assets`는 에셋 레지스트리 없이 돈다 — plain/texture 배경만 쓰게 된다.
레지스트리 로드가 실패해도 죽지 않고 경고만 낸다.
