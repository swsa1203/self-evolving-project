# `motionworld/assets.py` — 실제 사진과 스티커

원본: [`motionworld/assets.py`](../../../motionworld/assets.py) (186줄)

절차 배경만으로는 "사진 위에서도 방향을 읽는가"를 못 잰다. 이 파일이 COCO cutout(전경)과
Places365 사진(배경)을 관리한다.

---

## `AssetRecord` — manifest의 한 줄

```python
@dataclass(frozen=True)
class AssetRecord:
    asset_id: str
    kind: str            # "fg_cutout" | "bg_real"
    path: str
    sha256: str
    mean_rgb: list[int]
    px: list[int]
    source: dict         # dataset, 원본 id, license
    geometry: dict
```

**`mean_rgb`가 중요하다.** 대비 검사가 **cutout의 색을 여기서 읽는다** — 렌더된 픽셀이
아니라. 알파가 128을 넘는 영역의 평균으로 빌드 시점에 계산해 둔다.

**`sha256`은 동결 토큰이다.** `verify_assets.py`가 재검증하고, 전체를 묶은
`aggregate_sha256`이 "이 실행이 어떤 에셋을 썼나"를 한 값으로 답한다.

**`source`에 라이선스가 들어 있다.** COCO cutout은 CC-BY 계열(4,5,7,8)로 필터링했고,
Places365는 **비영리 연구 라이선스**라 문서의 CC0 요구와 어긋난다 — 이 사실을 에셋마다
기록해 두어 공개 배포 시 판단할 근거를 남긴다.

---

## `Registry` — 읽기 전용 조회

```python
class Registry:
    def get(self, asset_id) -> AssetRecord
    def list(self, kind, split) -> list[str]
    def split_of(self, asset_id) -> str
```

**split을 `splits.json`에서 읽기만 한다.** 여기가 미묘한 부분이다.

```python
# 이렇게 하면 안 된다:
#   split = "eval" if hash(asset_id) % 10 < 3 else "train"
```

**split을 재유도하면 에셋 수가 바뀔 때 조용히 재셔플된다.** 그러면 이전에 eval이던 에셋이
train으로 넘어가고, **평가 세트가 학습 데이터로 샌다.** 그 사고는 소리 없이 일어난다.

한 번 계산해 파일에 적고, 이후로는 **읽기만** 한다.

---

## `cutout_anchor_offset` — 알파 무게중심

```python
def cutout_anchor_offset(rgba) -> tuple[float, float]:
    # alpha > 128인 픽셀의 무게중심 - 이미지 중심
```

**왜 필요했나.** 렌더러가 처음에는 스티커를 **bbox 중심**에 놓았다. 그런데 GT 일치 테스트는
`state().center_screen`과 **렌더된 물체의 색 기반 무게중심**을 비교한다.

비대칭 cutout(예: 한쪽으로 치우친 개)은 **무게중심 ≠ bbox 중심**이라 테스트가 실제 에셋에서
실패했다.

수정: 알파 무게중심을 미리 계산해 두고, 렌더 시 그만큼 **역보정**해서 배치한다. 그러면
무게중심이 `state()`가 말하는 위치에 온다.

**변환 순서가 중요하다** — 보정을 먼저 적용하고 그 다음 스티커를 회전시킨다. 반대로 하면
회전이 보정을 어긋나게 만든다.

---

## `load_bg_rgb` — viewport-cover 리사이즈

배경 사진을 월드 캔버스 크기로 맞춘다. **종횡비를 유지하며 덮은 뒤 중앙 크롭**한다
(늘리지 않는다). 늘리면 사진의 통계가 왜곡되어 대비 판정이 실제와 달라진다.

---

## `load_registry` — 진입점

```python
def load_registry(root=None) -> Registry:
    # assets/manifest.json + assets/splits.json을 읽는다
    # 없으면 FileNotFoundError
```

**없을 때 조용히 빈 레지스트리를 주지 않는다.** 그러면 cutout을 요구한 spec이 "에셋이
없어서" 조용히 다른 것으로 대체되거나 이상하게 실패한다.

루프는 이 예외를 잡아 **경고만 내고 계속 간다** — plain/texture 배경만 쓰게 된다.
`--no-assets` 플래그로 명시적으로 끌 수도 있다.

---

## 에셋이 저장소에 포함되어 있다

`assets/`가 git에 추적된다(849개 파일, 약 20MB, `manifest.json`과 `splits.json` 포함).
**클론하면 바로 돈다.**

`scripts/import_assets.py`는 원본 COCO/Places365 아카이브에서 `assets/`를 **재생성**하는
유지보수자용 스크립트다. 그 아카이브는 작성자 디스크에만 있으므로 다른 사람이 실행하면
실패한다. README에 "설치 단계로 실행하지 말 것"이라고 적혀 있다.
