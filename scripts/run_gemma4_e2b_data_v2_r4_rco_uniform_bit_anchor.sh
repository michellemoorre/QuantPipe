#!/usr/bin/env bash
set -euo pipefail

BIT="${1:?Usage: bash scripts/run_gemma4_e2b_data_v2_r4_rco_uniform_bit_anchor.sh <2|4>}"
if [ "${BIT}" != "2" ] && [ "${BIT}" != "4" ]; then
  echo "BIT must be 2 or 4, got ${BIT}" >&2
  exit 2
fi

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
DEFAULT_RUNS_ROOT="${WORKSPACE_ROOT}/logs"
if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
fi
export TORSIONQUANT_RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"

DATA_ROOT="${DATA_ROOT:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_data_v2_r4}"
CONFIG_DIR="${CONFIG_DIR:-${DATA_ROOT}/rco_uniform_bit_anchor_configs/w${BIT}}"
RUN_SUFFIX="${RUN_SUFFIX:-_data_r4_rco_w${BIT}_samepipe}"

mkdir -p "${CONFIG_DIR}"

VARIANTS=gptq_qep_a05 \
INCLUDE_PLE_ONLY=false \
INCLUDE_UNSLOTH_TINY=false \
INCLUDE_LM_EVAL=false \
SAVE_PAYLOAD=true \
W_BITS="${BIT}" \
W_GROUPSIZE=16 \
GPTQ_K_PARAM_QUANT=true \
GPTQ_K_PARAM_SIDE_BITS=4 \
GPTQ_K_SUPERBLOCK_SIZE=256 \
GPTQ_MSE=true \
GPTQ_OBR_QUANT_CORRECTION=false \
CALIB_N_SAMPLES=512 \
EVAL_PROFILE=e2b_standard \
PLE_OBJECTIVE_PROFILE=e2b_smoke \
RUN_NAME_SUFFIX="${RUN_SUFFIX}" \
bash scripts/run_gemma4_e2b_data_v2_final_compare.sh "${CONFIG_DIR}"

CONFIG_PATH="$(sed -n '1p' "${CONFIG_DIR}/run_order.txt")"
if [ -z "${CONFIG_PATH}" ] || [ ! -f "${CONFIG_PATH}" ]; then
  echo "Expected exactly one generated config in ${CONFIG_DIR}/run_order.txt" >&2
  exit 1
fi

python - "${CONFIG_PATH}" <<'PY'
from __future__ import annotations

import sys
from pathlib import Path

import yaml

path = Path(sys.argv[1])
cfg = yaml.safe_load(path.read_text(encoding="utf-8"))

materialize = cfg.setdefault("materialize", {})
save_cfg = materialize.setdefault("save_model_state", {})
save_cfg.pop("save_model_state", None)
save_cfg["save_packed_checkpoint"] = True
save_cfg["packed_checkpoint_format"] = "gguf"
save_cfg["exclude_tied_lm_head"] = False
save_cfg["exclude_dense_state_keys"] = ["lm_head.weight"]
save_cfg["exclude_dense_state_prefixes"] = [
    "model.audio_tower.",
    "model.vision_tower.",
    "model.embed_audio.",
    "model.embed_vision.",
]

path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
PY

if ! grep -q "qep:" "${CONFIG_PATH}"; then
  echo "Generated config does not enable QEP: ${CONFIG_PATH}" >&2
  exit 1
fi
if ! grep -q "mse: true" "${CONFIG_PATH}"; then
  echo "Generated config does not enable GPTQ mseclip: ${CONFIG_PATH}" >&2
  exit 1
fi
if ! grep -q "n_bit: ${BIT}" "${CONFIG_PATH}"; then
  echo "Generated config does not use expected W${BIT}: ${CONFIG_PATH}" >&2
  exit 1
fi
if ! grep -q "block_size: 16" "${CONFIG_PATH}"; then
  echo "Generated config does not use groupsize 16: ${CONFIG_PATH}" >&2
  exit 1
fi
if ! grep -q "gptq_scale_quantization: true" "${CONFIG_PATH}"; then
  echo "Generated config does not enable GPTQ k-param quantization: ${CONFIG_PATH}" >&2
  exit 1
fi
if ! grep -q "side_q_bits: 4" "${CONFIG_PATH}"; then
  echo "Generated config does not use side_q_bits=4: ${CONFIG_PATH}" >&2
  exit 1
fi
if ! grep -q "exclude_dense_state_prefixes:" "${CONFIG_PATH}"; then
  echo "Generated config is not release/text-core materialized: ${CONFIG_PATH}" >&2
  exit 1
fi

echo "Running RCO uniform W${BIT} anchor with fixed current pipeline:"
echo "  ${CONFIG_PATH}"
exec bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force
