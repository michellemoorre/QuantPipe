#!/usr/bin/env bash
set -euo pipefail

export RUN_NAME="${RUN_NAME:-gemma4_e2b_it_rco_gumbel_train_chat_template_1p0gib_data_r4}"
export RCO_TARGET_TOTAL_BYTES="${RCO_TARGET_TOTAL_BYTES:-1073741824}"

exec bash scripts/run_gemma4_e2b_data_v2_r4_rco_chat_train.sh
