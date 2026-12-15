# 평가 하네스 함정

> 적용 범위: `azr/eval/**`와 `azr/scripts/eval/`의 평가·병합·취합 스크립트를 고칠 때.

두 벤치마크는 **이름이 비슷하지만 서로 다른 데이터셋**이다. 숫자를 섞어 쓰면 안 된다.

| 벤치마크 | 데이터 |
|---|---|
| `R2R_video_4way_1500_mid_nas` | 4지선다 mid 세트 |
| `R2R_video_1500_nodelocal` (2026-09-20까지 `_nas`) | 별개의 24,000 클립 (카테고리 4종 × 6,000), 노드 로컬 사본 |

- `_nas` 접미사는 `data_root`만 NAS 사본으로 바꾼 우리 버전. 업스트림 설정의
  `/local_datasets`는 노드-로컬이라 신뢰할 수 없다. 사본 생성과 새 벤치마크 추가는
  `azr/scripts/eval/setup_eval_harness.sh`의 표 한 줄.
- 평가에는 **병합된 HF 디렉토리**가 필요하다. verl 체크포인트는 FSDP 샤드 + LoRA
  어댑터라 `from_pretrained`가 안 된다. `merge_lora_to_hf.sh`가 두 단계(샤드 → HF,
  peft 접기)로 만들고, 마지막에 베이스 스냅샷의 `config.json`으로 덮어써서 평가 환경의
  낡은 transformers가 읽을 수 있게 한다.
- **`RUN_TAG`는 잡마다 달라야 한다.** 하네스는 잡마다 사본을 `.runs/<RUN_TAG>/`에
  만드는데, 같은 모델 이름으로 다른 체크포인트를 동시에 평가하면 모델 YAML을 서로
  덮어써서 마지막 체크포인트가 세 번 평가되고 결과 폴더 이름만 다른 오염이 생긴다.
- `azr/eval/vlm_harness/`는 taesoo270 하네스의 우리 사본이다. 원본(`/data/taesoo270`)은
  읽기 전용이고 거기에 쓰지 않는다.
- vll1은 GPU가 격리되지 않아 동시 잡이 GPU 0-3을 공유한다. 평가는 `GPU_OFFSET=4`.
