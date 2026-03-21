#!/usr/bin/env bash
set -euo pipefail

python -m pip install -r requirements.txt
python scripts/run_pipeline.py --config configs/stage1/llama1b_ptq.yaml "$@"
