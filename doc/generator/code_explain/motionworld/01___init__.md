# `motionworld/__init__.py` — 패키지 입구

원본: [`motionworld/__init__.py`](../../../motionworld/__init__.py) (13줄)

가장 짧은 파일이고, 하는 일은 둘이다: **불변식을 선언**하고 **버전 상수를 노출**한다.

---

## docstring — 이 패키지의 계약

```python
"""Motion World Generator — deterministic synthetic video for VideoLLM motion diagnosis.

PoC scope is E1 (Open Field) x L0 (direction reading). See
doc/03_mission_direction_poc.md for the governing spec (spec_version 0.3).

The load-bearing invariant: ``state(spec, t)`` is the single closed-form source of
truth for rendering, ground truth, and validation. Nothing may recover ground truth
by inspecting rendered frames.
"""
```

**"load-bearing invariant"라는 표현이 정확하다.** 이 규칙이 무너지면 나머지 설계가 전부
의미를 잃는다:

- 정답이 픽셀에서 나오면 **사진 배경에서는 정답을 만들 수 없다**(닫힌 형태가 없다).
- 렌더러와 정답이 같은 코드를 공유하면 **버그가 양쪽에 똑같이 들어가 서로를 검증하지
  못한다.**
- 가림(occlusion)이 생기면 **보이지 않는 물체의 위치**를 물을 수 없다.

패키지를 여는 사람이 가장 먼저 읽을 자리에 이걸 둔 이유다.

**PoC 범위를 명시하는 것**도 중요하다. `E1 × L0`은 "열린 들판에서 방향 읽기"이고, 미로·
ego-view·카메라 이동·다물체·가림은 **스키마에 잠긴 필드로만** 존재한다.

---

## `SPEC_VERSION`

```python
SPEC_VERSION = "0.3"
__all__ = ["SPEC_VERSION"]
```

**여기 있는 이유.** `spec.py`가 `from . import SPEC_VERSION`으로 가져다 쓴다. 패키지 루트에
두면 순환 import가 안 생기고, 버전을 아는 데 무거운 모듈을 로드하지 않아도 된다.

**`__all__`이 좁은 이유.** `from motionworld import *`가 내부 모듈 이름을 쏟아내면, 그것들이
**의도치 않게 공개 API로 약속**된다. 하나만 노출해 두면 그런 일이 없다.

버전은 `spec_from_dict`가 **가장 먼저 검사**하는 값이다 — 낡은 spec을 절반쯤 읽다가 이상한
곳에서 실패하는 것보다 문 앞에서 막는 편이 낫다.
