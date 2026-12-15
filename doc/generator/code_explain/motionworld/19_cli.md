> **R0 세대 기록**: 이 모듈은 2026-08-07 `motionworld/r0/`로 옮겨졌다가 2026-09-20에 삭제됐다. 아래는 당시 코드 해설이다.

# `motionworld/cli.py` — 사람이 spec 하나를 다룰 때

원본: [`motionworld/cli.py`](../../../motionworld/cli.py) (117줄)

루프가 아니라 **사람이 손으로** spec 하나를 보고 싶을 때 쓰는 세 명령이다.

```bash
python -m motionworld.r0.cli render   doc/example_spec.json --out out/
python -m motionworld.r0.cli preview  specs/examples/e1_cutout_down.json --out preview.png
python -m motionworld.r0.cli validate specs/examples/e1_translate_right.json
```

---

## `_load` — 에셋을 언제 요구하나

```python
def _load(path, need_assets):
    spec = resolve_spec(load_spec(path))
    registry = None
    if need_assets:
        try:
            registry = load_registry()
        except FileNotFoundError:
            uses = (spec.background.type == "real_crop"
                    or any(o.appearance.type == "cutout" for o in spec.objects))
            if uses:
                raise
    return spec, registry
```

**에셋이 없어도 필요 없으면 넘어간다.** plain 배경 + primitive spec은 레지스트리 없이
렌더된다. 반면 **실제로 cutout이나 사진을 쓰는 spec이면 예외를 다시 던진다** — 조용히
다른 것으로 대체하지 않는다.

`resolve_spec`을 여기서 부르는 것도 중요하다. 디스크의 spec은 파생값이 비어 있을 수 있고,
렌더러는 미해결 spec을 거부한다.

---

## `cmd_render`

```python
result = render_clip(spec, args.out, clip_id, registry=registry,
                     write_video=not args.no_video)
print(f"frames: {len(result.frame_paths)} -> {result.frame_paths[0].parent}")
```

clip id는 `--id`가 없으면 **파일명 stem**이다. `doc/example_spec.json` →
`out/frames/example_spec/f02.png`.

출력에 프레임 파일명을 전부 찍는다 — `f02, f07, ... f37`이 맞게 나왔는지 눈으로 확인하는
용도다.

---

## `cmd_preview` — 2×4 몽타주

```python
frames = render_frames(spec, registry=registry)
picks = [frames[i] for i in SAMPLE_FRAME_INDICES]
montage = np.concatenate([np.concatenate(picks[0:4], axis=1),
                          np.concatenate(picks[4:8], axis=1)], axis=0)
```

**모델이 보는 것과 정확히 같은 8장**을 한 장으로 붙인다(1792×896). 육안 검수가 목적이다 —
"물체가 여백을 안 넘는가", "방향이 읽히는가", "배경 대비가 충분한가".

**40프레임 전부가 아니라 8장인 것**이 핵심이다. 사람이 애니메이션으로 보면 당연히 방향이
보이지만, 모델은 이 8장만 본다.

---

## `cmd_validate`

```python
rej = validate(spec, registry=registry)
if not rej:
    print("PASS")
else:
    for r in rej:
        print(f"{r.code}/{r.rule}: {r.detail}")
```

기각 사유를 `detail` 딕셔너리째로 찍는다. 프롬프트를 고칠 때 이 출력이 근거가 됐다.

---

## 왜 CLI가 따로 있나

루프는 자동화된 배치 처리이고 사람이 개입할 지점이 없다. 그런데 디버깅은 **spec 하나를
붙들고** 하게 된다:

- "이 spec이 왜 기각되지?" → `validate`
- "이 spec이 실제로 어떻게 보이지?" → `preview`
- "mp4로 보고 싶다" → `render`

README의 디버깅 순서(`Spec → state → validate → render → QA → model → reward → loop`)에서
**앞쪽 네 단계를 사람이 직접 밟는 도구**다.
