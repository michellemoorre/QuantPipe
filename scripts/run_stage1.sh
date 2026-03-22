#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"
THESTAGE_PYPI_URL="https://thestage.jfrog.io/artifactory/api/pypi/pypi-thestage-ai-production/simple"

python3 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip
python -m pip install \
  --extra-index-url "${THESTAGE_PYPI_URL}" \
  -r "${ROOT_DIR}/requirements.txt"

python "${ROOT_DIR}/scripts/run_pipeline.py" --config "${ROOT_DIR}/configs/stage1/llama1b_ptq.yaml" "$@"
