# `motionworld/config.py` — 튜닝 상수를 코드 밖에 두기

원본: [`motionworld/config.py`](../../../motionworld/config.py) (81줄) · 데이터: `config.json`

---

## 왜 파일로 빼는가

문서가 요구하는 상수 중 여럿은 **사람 눈 캘리브레이션으로 정할 값**이다 — 속력 하한이
5%인지 6%인지는 계산이 아니라 "8프레임만 보고 방향이 읽히는가"를 사람이 판정해서 정한다.

그 판정 결과를 반영하는 일이 **코드 수정**이면, 알고리즘 변경과 임계값 변경이 같은 diff에
섞인다. `config.json`에 두면 캘리브레이션이 **데이터 편집**이 된다.

---

## `Config` — frozen dataclass

```python
@dataclass(frozen=True)
class Config:
    margin_px: int = 30
    speed_pct_min: float = 5.0
    speed_pct_max: float = 9.0
    size_px_min: float = 14.0
    size_px_max: float = 28.0
    static_clip_fraction: float = 0.10
    supersample: int = 2
    contrast_mean_delta_e_min: float = 25.0
    contrast_p5_delta_e_min: float = 12.0
    contrast_annulus_outer_factor: float = 2.0
    mp4_profile: str = "lossless_rgb"
    # --- R0 ---
    static_threshold: float = 1.0
    transition_window: tuple[float, float] = (0.7, 3.2)
    w_qtype: dict[str, float] = field(default_factory=lambda: {"mcq": 1.0, "open": 0.7})
    open_blend: float = 0.0
    batch_size: int = 16
    n_rollouts: int = 10
    palette: dict[str, tuple[int, int, int]] = field(default_factory=dict)
```

**`frozen=True`인 이유.** 로드 후 중간 코드가 임계값을 바꾸면 **같은 실행 안에서 규칙이
달라진다.** 그러면 "이 clip은 왜 기각됐지"를 재현할 수 없다.

**dataclass 기본값이 있는 이유.** `config.json` 없이도 `Config()`가 동작한다. 테스트가
파일에 의존하지 않게 한다. 다만 팔레트는 비어 있으므로 실제 렌더에는 파일이 필요하다.

---

## 각 값이 무엇을 결정하나

| 값 | 쓰이는 곳 |
|---|---|
| `margin_px` 30 | `_check_bounds`의 여백, 프롬프트 계약서의 `C` |
| `speed_pct_min/max` 5~9 | `_check_speed` 밴드, `knob_vector` 정규화 분모, 프롬프트 |
| `size_px_min/max` 14~28 | 프롬프트 범위, `knob_vector` 정규화 |
| `static_clip_fraction` 0.10 | `_assign_targets`의 정지 배정 주기(1/0.10 = 10개마다) |
| `supersample` 2 | 렌더 캔버스 배율(896 → 1792) |
| `contrast_*` 25 / 12 / 2.0 | `_check_contrast`의 두 임계와 환형 바깥 배수 |
| `static_threshold` 1.0 | `direction_label_5`가 정지로 판정하는 변위 |
| `transition_window` [0.7, 3.2] | `check_transitions`의 허용 구간 |
| `w_qtype` mcq 1.0 / open 0.7 | `loss_weight`의 질문 유형 가중치 |
| `open_blend` 0.0 | 서술형을 학습 신호에 섞는 비율(잠김) |
| `batch_size` 16 | 스텝당 제안 수 |
| `n_rollouts` 10 | MCQ 롤아웃 수 |
| `palette` 7색 | primitive 색 선택 |

### 주목할 값 셋

**`transition_window = [0.7, 3.2]`**는 임의가 아니다. 첫 샘플 0.2초와 끝 샘플 3.7초에서
**각각 한 샘플 간격(0.5초) 안쪽**이다. 모델이 못 보는 앞뒤 꼬리에 사건을 숨기는 경로를
막는다.

**`n_rollouts = 10`은 잡음 설정이 아니다.** proposer 보상 `1−r̄`는 `r̄=0`에서 절벽을 갖고,
이항분포로 적분하면 기대보상이 텐트가 된다. **봉우리 위치가 n에 따라 움직인다** —
n=6이면 p≈0.30, n=10이면 p≈0.225, n=12면 p≈0.20. 비용을 아끼려고 n을 낮추면 **루프가 더
쉬운 문제를 좇게 된다.** `config.json` 주석에 이 표가 값 옆에 적혀 있다.

또한 **5의 배수여야 한다** — MCQ 회전판이 5개이고 균등 배분해야 `r̄`가 선택지 위치 편향을
난이도로 오인하지 않는다.

**`palette`에 white가 없다.** 캘리브레이션에서 제거했다 — 사진 배경은 밝은 영역(하늘·벽·
반사)이 많아 흰 물체가 대비 규칙에 **37% 기각**됐다(나머지 색은 0~1%).

---

## `load_config` — JSON에서 읽기

```python
def load_config(path=None):
    raw = json.loads(path.read_text(encoding="utf-8"))
    known = {f.name for f in Config.__dataclass_fields__.values()}
    kwargs = {k: v for k, v in raw.items() if k in known}      # ← 모르는 키는 무시
    ...
```

**모르는 키를 무시하는 것이 의도적이다.** `config.json`에는 사람이 읽을 주석이
`_comment`, `_speed_comment` 같은 키로 들어 있다. JSON에는 주석 문법이 없으므로 이 방식을
쓰고, 로더가 걸러낸다.

**타입 변환 세 곳:**

```python
kwargs["palette"] = {k: tuple(v) for k, v in palette_raw.items() if not k.startswith("_")}
kwargs["transition_window"] = (float(lo), float(hi))     # 리스트 → 튜플
kwargs["w_qtype"] = {k: float(v) for k, v in ... if not k.startswith("_")}
```

JSON에는 튜플이 없으므로 리스트로 오는 것을 튜플로 바꾼다. `frozen` dataclass에 리스트를
넣으면 "얼려 놓고 내용은 바뀌는" 상태가 된다.

**절대 경로를 쓴다.**

```python
_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = _REPO_ROOT / "config.json"
```

현재 작업 디렉터리에 의존하지 않는다. 다만 `motionworld` 패키지 자체는 여전히 저장소
루트에서 import되어야 한다(설치형 패키지가 아니다).

---

## `PROVISIONAL` 표시

`config.json`의 여러 값에 주석으로 `PROVISIONAL`이 붙어 있다. **사람 눈으로 확정하기 전의
잠정값**이라는 뜻이다.

- 속력 하한 5% — "8프레임만 보고 방향 정확도 95% 미만이면 올려라"
- 크기 하한 14px — "14px cutout이 물체로 식별되는가"
- 대비 임계 25 / 12

**계산으로 확실한 것은 "한 걸음 22~40px"까지**이고, 그게 읽히는지는 아직 사람이 판정하지
않았다. 문서에 이걸 명시해 두는 것이 중요하다 — 잠정값을 확정값처럼 인용하면 나중에
근거가 없어진다.
