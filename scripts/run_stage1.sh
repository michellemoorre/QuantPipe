#!/usr/bin/env bash
set -euo pipefail

python scripts/run_pipeline.py --config configs/stage1/llama1b_ptq.yaml "$@"
