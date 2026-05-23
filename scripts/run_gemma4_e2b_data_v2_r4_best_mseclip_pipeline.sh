#!/usr/bin/env bash
set -euo pipefail

export DATA_ROOT="/workspace/logs/calibration-data/gemma4_e2b_data_v2_r4"
export CONFIG_DIR="${DATA_ROOT}/best_mseclip_configs_r4"
export RUN_NAME_SUFFIX="_data_r4"

exec bash scripts/run_gemma4_e2b_data_v2_best_mseclip_pipeline.sh
