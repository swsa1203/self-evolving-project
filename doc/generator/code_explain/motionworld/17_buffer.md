# `motionworld/buffer.py` — 루프의 기억

원본: [`motionworld/buffer.py`](../../../motionworld/buffer.py) (152줄)

버퍼는 **"지금까지 낸 문제와 그게 얼마나 어려웠는지"**를 들고 있다. 이게 있어서 순환이
닫힌다 — 이번 스텝에서 잰 난이도가 다음 스텝 제안의 입력이 된다.

---

## `Record` — 저장 단위

```python
@dataclass
class Record:
    spec_sha: str            # 키
    spec: Spec               # 완전한 영상 명세
    r_bar: float | None      # solver 정답률. 시딩 레코드는 None
    step: int                # 몇 번째 스텝
    knobs: dict              # 7개 노브 요약
```

**`r_bar`가 핵심이다.** 문제의 난이도를 **코드가 측정한 값**이고, proposer에게 돌려주는 유일한
피드백이다.

**`None`이 가능한 이유.** 시딩 단계는 propose+validate만 하고 solve를 건너뛴다. 아직 아무것도
풀지 않았으므로 난이도를 모른다. 프롬프트에 `"unknown"`으로 표시된다 — **측정한 값과 안 잰
값을 섞지 않는다.**

**`spec`과 `knobs`를 둘 다 드는 이유.** `spec`은 다시 렌더하고 다시 풀 때 필요하고(top-up),
`knobs`는 프롬프트에 넣을 압축 표현이다. 매번 `knobs_from_spec`을 부르지 않도록 캐시한다.

**`from_dict`의 하위 호환**: 옛 파일에 `knobs`가 없으면 spec에서 재구성한다.

---

## `Buffer` — 두 개의 딕셔너리

```python
class Buffer:
    MAX_RECORDS = 16384          # AZR의 Max Programs

    def __init__(self, cfg=None):
        self._records: dict[str, Record] = {}          # sha → Record
        self._vectors: dict[str, np.ndarray] = {}      # sha → 정규화 노브 벡터
```

**벡터를 따로 캐시하는 이유.** `nearest_distances()`가 전체 쌍거리 행렬을 만드는데, 매번
`knob_vector`를 다시 계산하면 O(n²)에 변환 비용까지 붙는다. `add` 시점에 한 번 계산해 둔다.

---

## `add` — 중복은 새 항목이 아니라 갱신

```python
def add(self, spec, r_bar, step):
    sha = spec_sha256(spec)
    rec = Record(spec_sha=sha, spec=spec, r_bar=r_bar, step=step,
                 knobs=knobs_from_spec(spec))
    self._records[sha] = rec        # ← 덮어씀
    self._vectors[sha] = knob_vector(spec, self.cfg)
    while len(self._records) > self.MAX_RECORDS:
        oldest = next(iter(self._records))
        del self._records[oldest]; self._vectors.pop(oldest, None)
    return rec
```

**왜 sha를 키로 쓰나.** 같은 spec을 두 번 제안하면 **새 항목이 생기는 게 아니라 최신
측정치로 갱신**된다. 중복이 버퍼를 부풀려 "다양한 문제를 많이 냈다"는 착시를 만드는 것을
막는다. 실제로 이게 의미가 있다 — top-up이 오래된 clip을 다시 풀면 `r̄`가 갱신된다.

**상한 처리.** 파이썬 딕셔너리는 삽입 순서를 보존하므로 `next(iter(...))`가 가장 오래된
키다. 50스텝 실행은 수백 개라 실제로는 안 걸리고 메모리 상한 역할만 한다.

**어떤 spec이 들어오나** (`loop_r0`가 결정):

| | 들어가나 |
|---|---|
| 파싱 실패 | ✗ |
| validator 기각 | ✗ (`rejected.jsonl`에만) |
| 시딩에서 통과 | ✓ (`r_bar=None`) |
| 채점된 것 | ✓ |
| **`r̄`가 0이나 1이라 보상 0인 것** | **✓** |

마지막 줄이 AZR과 일치하는 지점이다. **학습가능성 점수를 못 받아도 검증만 통과하면 쌓인다.**
보상이 0인 것과 참조 가치가 없는 것은 다르다.

---

## `sample_refs` — 균등 무작위

```python
def sample_refs(self, k, rng):
    recs = self.records
    if not recs:
        return []
    idx = rng.choice(len(recs), size=min(k, len(recs)), replace=False)
    return [{"spec_sha": ..., "knobs": ..., "r_bar": ...} for i in idx]
```

**spec 전체가 아니라 `knobs`와 `r_bar`만 돌려준다.** 프롬프트에 전체 spec을 넣으면 모델이
카메라·occluder·스키마 버전 같은 **잠긴 필드를 건드리려 든다.** 제안 언어를 좁게 유지하는
장치다.

**최신이 아니라 균등인 이유.** AZR이 근거를 명시한다 — recency 기반 샘플링을 시도했다가
**붕괴 조짐을 관찰**하고 균등으로 정착했다. 최신만 보면 직전 스텝을 계속 베끼고, 최고점만
보면 한 점으로 수렴한다.

`k`는 호출부에서 `prompts.N_REFS = 6`을 쓴다(AZR과 동일).

빈 버퍼면 빈 리스트다. 그러면 프롬프트가
`"(none yet -- this is the first video being designed.)"`로 바뀌고, mutation 모드는 generate로
강제된다 — 고칠 대상이 없으므로.

---

## 붕괴 감시 — `nearest_distance` / `nearest_distances`

```python
def nearest_distances(self):
    mat = np.stack([self._vectors[s] for s in shas])
    d = np.linalg.norm(mat[:, None, :] - mat[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)          # 자기 자신 제외
    return [float(x) for x in d.min(1)]
```

**각 레코드에서 가장 가까운 다른 레코드까지의 거리**를 준다.

**무엇을 보는가.** 이 분포가 **0으로 수축하면 제안이 서로 겹친다**는 뜻이다. 실제로 이 값이
`0.234 → 0.041`로 떨어진 것이 첫 실행 붕괴의 신호였다 — 제안자가 프롬프트의 좌표 예시를
그대로 베껴 721개 제안이 44개 조합이 되었을 때다.

거리의 정의는 `knobs.knob_vector`에 있다. 연속 노브를 각자의 밴드 폭으로 나누고 범주형은
one-hot으로 펼치므로, **"조금 빠름"과 "다른 도형"이 비슷한 크기로 기여**한다.

`nearest_distance`(단수)는 새 spec 하나를 기존 버퍼와 비교한다. `exclude_self`로 자기
해시를 뺄 수 있다 — 이미 버퍼에 있는 spec의 거리를 물으면 0이 나오는 것을 막는다.

`np.fill_diagonal(d, np.inf)`가 그 역할을 행렬 버전에서 한다.

---

## 영속화 — `save` / `load` / `extend`

```python
def save(self, path):
    payload = {"buffer_version": 1, "records": [r.to_dict() for r in self.records]}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

@classmethod
def load(cls, path, cfg=None):
    for d in raw.get("records", []):
        rec = Record.from_dict(d)
        buf._records[rec.spec_sha] = rec
        buf._vectors[rec.spec_sha] = knob_vector(rec.spec, buf.cfg)   # 캐시 재계산
```

`buffer_version`을 넣어 두어 포맷이 바뀌면 알 수 있게 했다.

**`load`가 벡터 캐시를 재계산한다.** 저장하지 않는 이유는 `knob_vector`가 `Config`(밴드 폭)에
의존하기 때문이다. config가 바뀐 채로 옛 버퍼를 읽으면 저장된 벡터는 **틀린 척도**가 된다.
spec에서 다시 계산하면 항상 현재 config 기준이다.

**`load`는 러너가 호출하지 않는다.** 매 실행이 백지에서 시작하고, 대신 시딩 단계가 버퍼를
채운다. `load`는 사후 분석용이다.

`extend`는 외부에서 만든 레코드를 합친다 — 지금은 테스트에서만 쓴다.
