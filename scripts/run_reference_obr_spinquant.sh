#!/usr/bin/env bash
set -euo pipefail

REF_COMMIT="${REF_COMMIT:-960913ce40e662f6045edf3c06e77b5d8e597d5f}"
REF_ROOT="${REF_ROOT:-/workspace/misc/obr-ref-${REF_COMMIT:0:7}}"
REF_REPO_URL="${REF_REPO_URL:-https://github.com/csguoh/OBR.git}"

if [ ! -d /workspace/misc/.venv ]; then
  echo "Missing /workspace/misc/.venv; bootstrap the container first." >&2
  exit 1
fi

if [ ! -d "$REF_ROOT/.git" ]; then
  git clone "$REF_REPO_URL" "$REF_ROOT"
fi

cd "$REF_ROOT"
git fetch origin
git checkout "$REF_COMMIT"

cd SpinQuant
. /workspace/misc/.venv/bin/activate
export PYTHONPATH=.

TOKEN="${HF_TOKEN:-${HUGGINGFACE_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}}"

python main.py \
  --access_token "$TOKEN" \
  --cache_dir /workspace/misc/cache/huggingface \
  "$@"
