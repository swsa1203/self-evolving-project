# 환경 정의를 고칠 때

> 적용 범위: `azr/env/**`, `azr/scripts/ops/setup_conda_envs.sh`, `azr/scripts/env.sh`를 고칠 때.

- `setup_conda_envs.sh`는 환경을 만든 뒤 **이 저장소가 실제로 하는 import를 그대로 해
  보고** 끝난다. 버전만 찍으면 "환경은 만들어졌는데 학습이 안 도는" 상태를 못 잡는다.
  검증 import 목록을 줄이지 말 것.
- **torch의 CUDA 빌드는 환경 파일에 안 남는다.** `conda env export`가 `+cu128` 같은
  로컬 태그를 떨어뜨려 `torch==2.10.0`으로만 적히고, 그대로 깔면 pip가 기본 CUDA 변종을
  가져온다. 스크립트가 만든 직후 올바른 `--index-url`로 다시 깔아 교정하는 단계가 그래서
  있다.
- **verl은 환경 파일에서 뺐다.** 저장소는 `azr/verl/` 벤더 체크아웃을 쓰고 `env.sh`가
  PYTHONPATH 맨 앞에 놓는다. 원래 클러스터 환경에는 다른 체크아웃을 가리키는 editable
  verl이 있어 경로 순서로 우회하고 있으니, `env.sh`의 PYTHONPATH 순서를 바꾸지 말 것.
- 이 클러스터의 평가 환경은 `/data/taesoo270/anaconda3/envs/qwen3vl`을 빌려 쓴다. 다른
  서버에는 없으므로 `--with-eval`로 직접 만든다.
- 생성기(`motionworld/`)만 쓸 거면 torch가 필요 없다. 루트 `README.md`의
  `environment.yml`(`videomaze` 환경)이 그 경로지만 이 클러스터에는 만들어져 있지 않다.
