# 전체 연결 구조

개별 파일 해설은 [목차](README.md)에서 이어 읽는다. 이 문서는 **조각들이 왜 그렇게
나뉘어 있는가**를 본다.

---

## 1. 이 프로젝트가 만드는 것

입력은 **JSON `Spec` 하나**이고 출력은 넷이다.

1. 모델이 보는 **PNG 8장**(+ 검수용 mp4)
2. **코드로 계산된 정답**과 질문
3. spec이 유효한지에 대한 **typed rejection**
4. self-play 단계의 **모델 점수·편법 통제치·제안 버퍼·계기판**

---

## 2. 지켜야 할 단 하나의 규칙

```
                      Spec
                 ┌─────┼─────┐
                 ▼     ▼     ▼
              state  assets config
                 │
         ┌───────┼────────┐
         ▼       ▼        ▼
      render     QA    validation
      (픽셀)   (정답)   (기각)
```

**`QA`가 `render`의 결과를 읽지 않는다.** 둘은 형제이고 각자 `state(spec,t)`를 읽는다.

**이 분리가 무너지면 무엇이 안 되나:**

- 정답이 픽셀에서 나오면 **사진 배경에서 정답을 만들 수 없다** — 닫힌 형태가 없다.
- 렌더러와 정답이 같은 코드를 공유하면 **버그가 양쪽에 똑같이 들어가** 서로를 검증하지 못한다.
- 가림이 생기면 **보이지 않는 물체의 위치**를 물을 수 없다.

---

## 3. 데이터 계층 — `config.py`, `spec.py`

| | 무엇 | 범위 |
|---|---|---|
| `Config` | 실험 전체가 공유하는 허용 범위·임계값 | 전 실행 공통 |
| `Spec` | clip 하나를 완전히 재현하는 값 | clip 하나 |

**`resolve_spec`이 둘 사이의 관문이다.** 픽셀에 영향을 주는데 생략된 값(카메라 중심, 텍스처
파라미터)을 seed에서 채운다. 렌더러가 **미해결 spec을 거부**하므로, 저장된 spec이 생성기
내부 상태에 따라 달라질 수 없다.

---

## 4. 물리 없는 상태 엔진 — `state.py`

게임 루프도 물리 시뮬레이션도 없다. 원하는 시각의 위치를 **직접 적분**한다.

```
구간 속도들 + t  →  누적 변위
시작점 + 누적 변위 →  월드 위치
월드 위치 − 카메라 원점 → 화면 위치
```

프레임을 누적하지 않으므로 **37번 프레임이 37번의 반올림을 물려받지 않는다.**

**PoC validator는 구간 1개만 허용하지만 상태 엔진은 이미 다구간·회전·성장·움직이는 카메라를
계산한다.** 네 줄 더 쓴 대가로 M2/M3 해금이 "새 수학"이 아니라 **"validator 규칙 완화"**가
된다.

---

## 5. 픽셀 계층 — `geometry.py`, `textures.py`, `assets.py`, `render.py`

`geometry`는 외접 반경(경계 검사용), D4 대칭(정준화용), 해석적 커버리지(그리기)를 맡는다.
`textures`는 seed에서 5종 배경을 만들고, `assets`는 cutout과 사진을 고정 split으로 관리한다.

`render`는 프레임마다:

```
슈퍼샘플 배경(클립당 1회 캐시)
 → state_at_frame으로 물체 위치
 → coverage 또는 cutout alpha 합성
 → viewport crop
 → 정수 box 평균으로 448² 축소
```

**PNG 8장이 1차 산출물**이고 mp4는 보조물이다.

---

## 6. 안전장치 — `validate.py`, `canonicalize.py`

validator는 두 층이다.

- **`PARSE_FAIL`**: 스키마와 PoC 잠금 위반 → proposer 보상 **−0.5**
- **`CONTENT_REJECT`**: 경계·속력·대비·에셋·전환창 위반 → 보상 **0**

경계와 속력은 `state`를 읽고, **대비는 배경 레이어만** 읽는다(물체 색은 spec/manifest에서).

정준화는 픽셀을 사후에 돌리지 않는다. **spec을 D4 변환**하면 렌더러와 정답이 자동으로 같은
새 세계를 본다.

---

## 7. 언어 계층 — `qa.py`

```
net_displacement_sampled     ← 관찰창 [0.2s, 3.7s]만
 → direction_label_5
 → right / left / up / down / does_not_move
 → MCQ(5회전판) + 서술형
```

**관찰창이 전체 클립이 아닌 것**이 중요하다. 왕복을 해금하면 전체 변위와 관찰창 변위의
부호가 갈릴 수 있다.

채점은 **`parse_fail`과 `wrong`을 구분**한다 — 못 읽은 답은 형식 실패이지 움직임에 대한
주장이 아니다.

---

## 8. 편법 통제 — `eval_stub.py`, `rewards.py`

단방향 물체는 경계를 안 넘으려면 **진행 방향의 반대편에서 출발**한다. 그래서 모델이 움직임을
안 보고 한 프레임의 위치만으로 답을 맞힐 수 있다.

`eval_stub`이 2D 위치 히스토그램으로 이 기준선을 **held-out 측정**한다.

```
lift = solver_accuracy − best_single_frame_position_accuracy
```

`rewards`는 위치 신뢰도가 높은 clip의 **loss 기여도**를 `1−신뢰도`로 깎는다. proposer에는
전부 맞히는 문제와 전부 실패하는 문제에 0을 주고 **가끔 풀리는 어려운 문제**에 보상을 준다.

---

## 9. 좁은 제안 언어 — `knobs.py`, `prompts.py`

제안 모델은 전체 Spec을 쓰지 않는다. **7개 노브**만 낸다:

```
direction, speed_pct, size_px, start_xy, foreground, background, is_static
```

나머지(색·에셋 id·텍스처 종류·카메라·구간 배치)는 **seed에서 파생**된다. 이 구조 덕분에
모델이 잠긴 필드를 실수로 건드릴 수 없고, **"노브 + seed → 픽셀"이 여전히 결정론**이다.

---

## 10. 모델 경계 — `model_client.py`

루프는 두 메서드만 안다.

```python
ask_text(prompt)
ask_video(frames, prompt)
```

`stub`(테스트) / `local`(단일 Qwen3-VL) / `local-pool`(GPU별 복제본) / `openai`(HTTP).
**`local`만 torch를 import하며 그것도 지연**한다.

---

## 11. 기억과 반복 — `buffer.py`, `loop_r0.py`

버퍼는 spec의 SHA, 압축 노브, 측정된 `r̄`, step을 담는다. 과거 사례가 다음 프롬프트의
참조가 되고, **정규화 노브 최근접 거리**가 다양성 붕괴를 감시한다.

R0 한 스텝:

```
0. (실행 1회) 시딩: propose+validate만으로 버퍼를 B×4까지
1. 답 클래스 배정 → 제안 B개
2. validate (기각은 rejected.jsonl)
3. 통과분이 B보다 적으면 버퍼에서 채움
4. PNG 8장씩 렌더
5. MCQ n회(회전판 균등) + 서술형 1회, 온도 1.0
6. 채점 → 보상·loss weight
7. 버퍼·metrics.csv 갱신
8. 주기적으로 동결 probe (이때만 greedy)
```

**R0에는 optimizer가 없다.** 이름은 self-play지만 목적은 학습 전에 **배관이 닫히는지** 보고
R1이 최적화할 수치들의 분포를 미리 보는 것이다.

---

## 12. 실행 입구

| | 무엇 |
|---|---|
| `cli.py` | 사람이 spec 하나를 render/preview/validate |
| `eval_stub.py` | 위치 편법 기준선 측정 |
| `loop_r0.py` | proposer–solver 반복 |
| `scripts/make_probe.py` | 동결 probe 세트 생성 |

---

## 13. 디버깅 순서

```
Spec → state → validate → render → QA → model → reward → loop
```

**뒤 단계의 증상을 그 자리에서 고치지 말고** 이 순서로 **최초로 잘못된 표현이 생긴 경계**를
찾는다. 실제로 이 순서가 여러 번 답이었다 — 예를 들어 "학습 신호가 없다"는 증상의 원인은
보상 코드가 아니라 **모델 호출의 디코딩 설정**이었다
([`../self_play/08_run_history.md`](../self_play/08_run_history.md)).
