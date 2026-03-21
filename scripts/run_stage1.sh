#!/usr/bin/env bash
set -euo pipefail

uv run python scripts/run_pipeline.py --config configs/stage1/llama1b_ptq.yaml "$@"
