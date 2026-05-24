#!/usr/bin/env bash
set -euo pipefail

# Small falsification run: optimize RCO logits directly on cached dist-proxy
# teacher paths, then materialize and run the normal standard dist-proxy eval.

export RUN_NAME="${RUN_NAME:-gemma4_e2b_it_rco_distproxy_overfit64_1p3gib_data_r4}"
export RCO_TRAIN_OBJECTIVE="${RCO_TRAIN_OBJECTIVE:-dist_proxy}"
export RCO_DIST_PROXY_PROFILE="${RCO_DIST_PROXY_PROFILE:-e2b_rco_train}"
export RCO_DIST_PROXY_VAL_PROFILE="${RCO_DIST_PROXY_VAL_PROFILE:-e2b_rco_heldout}"
export RCO_DIST_PROXY_TRAIN_PROMPTS="${RCO_DIST_PROXY_TRAIN_PROMPTS:-512}"
export RCO_DIST_PROXY_VAL_PROMPTS="${RCO_DIST_PROXY_VAL_PROMPTS:-256}"
export RCO_STEPS="${RCO_STEPS:-400}"
export RCO_LR="${RCO_LR:-0.02}"
export RCO_TAU_INIT="${RCO_TAU_INIT:-0.7}"
export RCO_TAU_MIN="${RCO_TAU_MIN:-0.05}"
export RCO_BATCHES_PER_STEP="${RCO_BATCHES_PER_STEP:-2}"
export RCO_VAL_INTERVAL="${RCO_VAL_INTERVAL:-25}"
export RCO_VAL_MAX_BATCHES="${RCO_VAL_MAX_BATCHES:-64}"
export RCO_DIST_PROXY_INTERVAL="${RCO_DIST_PROXY_INTERVAL:-100}"
export RCO_LOG_INTERVAL="${RCO_LOG_INTERVAL:-10}"
export RCO_SAVE_INTERVAL="${RCO_SAVE_INTERVAL:-50}"

exec bash scripts/run_gemma4_e2b_data_v2_r4_rco_gumbel_train.sh
