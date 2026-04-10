#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python "${ROOT_DIR}/scripts/run_pipeline.py" --config "${ROOT_DIR}/configs/stage1/llama1b_ptq.yaml" "$@"
