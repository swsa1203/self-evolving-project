#!/bin/sh
# Regenerate doc/SOURCE_BUNDLE.md -- the whole motionworld/ package as one file,
# so the code can be handed to someone (or to a code reviewer) without cloning the repo.
# Structure and design notes live in doc/generator/CODE_MAP.md; this is the raw source.
set -eu
cd "$(dirname "$0")/.."

MODULES="__init__ config spec geometry state textures assets render canonicalize validate eval_stub cli"
OUT=doc/SOURCE_BUNDLE.md

{
  echo "# 전체 소스 묶음 — motionworld/ (자동 생성)"
  echo
  echo "\`tools/bundle_source.sh\`로 재생성. 구조 설명은 \`doc/generator/CODE_MAP.md\` 참조."
  echo "코어 패키지 전문이며, tests/ scripts/ 는 포함하지 않는다."
  echo
  for f in $MODULES; do
    echo "---"
    echo
    echo "## motionworld/$f.py"
    echo
    echo '```python'
    cat "motionworld/$f.py"
    echo '```'
    echo
  done
} > "$OUT"

echo "wrote $OUT ($(wc -l < "$OUT") lines)"
