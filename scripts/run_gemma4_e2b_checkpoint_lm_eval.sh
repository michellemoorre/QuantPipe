#!/usr/bin/env bash
set -euo pipefail

CHECKPOINT_PATH="${1:?usage: $0 <checkpoint_path> <run_name> [pipeline args...]}"
RUN_NAME="${2:?usage: $0 <checkpoint_path> <run_name> [pipeline args...]}"
shift 2

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
MISC_ROOT="${MISC_ROOT:-${WORKSPACE_ROOT}/misc}"
WORKSPACE_ENV_PATH="${WORKSPACE_ENV_PATH:-${MISC_ROOT}/.local/.env}"
WORKSPACE_VENV="${WORKSPACE_VENV:-${MISC_ROOT}/.venv}"
DEFAULT_RUNS_ROOT="${WORKSPACE_ROOT}/logs"
if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
fi

if [ -f /etc/profile.d/torsionquant_workspace.sh ]; then
  # shellcheck disable=SC1091
  . /etc/profile.d/torsionquant_workspace.sh
elif [ -f "${WORKSPACE_ENV_PATH}" ]; then
  set -a
  # shellcheck disable=SC1090
  source "${WORKSPACE_ENV_PATH}"
  set +a
fi

export TORSIONQUANT_RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"
export WORKSPACE_VENV="${WORKSPACE_VENV}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${MISC_ROOT}/cache/uv}"

PYTHON="${WORKSPACE_VENV}/bin/python"
CONFIG_DIR="${CONFIG_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_ultimate_v0/eval_configs/checkpoint_lm_eval}"
SUMMARY_DIR="${SUMMARY_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_ultimate_v0/checkpoint_lm_eval}"
TEMPLATE_CONFIG="${TEMPLATE_CONFIG:-configs/gemma4_e2b/it_bf16_ifeval_mmlu_pro_thinking_lm_eval_full.yaml}"
CONFIG_PATH="${CONFIG_DIR}/${RUN_NAME}.yaml"
MANIFEST="${CONFIG_DIR}/${RUN_NAME}.manifest.json"

mkdir -p "${CONFIG_DIR}" "${SUMMARY_DIR}"

"${PYTHON}" - "${CHECKPOINT_PATH}" "${RUN_NAME}" "${TEMPLATE_CONFIG}" "${CONFIG_PATH}" "${MANIFEST}" <<'PY'
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

checkpoint_path = sys.argv[1]
run_name = sys.argv[2]
template_path = Path(sys.argv[3])
config_path = Path(sys.argv[4])
manifest_path = Path(sys.argv[5])

template = yaml.safe_load(template_path.read_text())
cfg = {
    "run": {"name": run_name, "seed": int(template.get("run", {}).get("seed", 42))},
    "pipeline": [
        {"step": "load", "name": "load_model", "use": "gemma4_e2b_it_bf16_checkpoint"},
        *[
            step
            for step in template["pipeline"]
            if isinstance(step, dict) and step.get("step") == "eval"
        ],
    ],
    "load": {
        "gemma4_e2b_it_bf16_checkpoint": {
            "kind": "hf_causal_lm",
            "hf_id": "google/gemma-4-E2B-it",
            "dtype": "bfloat16",
            "device": "cuda",
            "processor": "auto",
            "checkpoint": {
                "path": checkpoint_path,
                "strict": False,
            },
        }
    },
    "eval": template["eval"],
    "metadata": {
        "checkpoint_source": checkpoint_path,
        "benchmark_protocol": "ifeval_mmlu_pro_thinking_lm_eval_full",
    },
}
config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
manifest = [
    {
        "config_path": str(config_path),
        "run_name": run_name,
        "calibration_view_variant": "checkpoint",
        "calibration_view_policy": "checkpoint",
        "hessian_aggregation": "",
    }
]
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(config_path)
PY

bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" "$@"

"${PYTHON}" scripts/summarize_calibration_benchmarks.py \
  --manifest "${MANIFEST}" \
  --runs-root "${TORSIONQUANT_RUNS_ROOT}" \
  --output-dir "${SUMMARY_DIR}" \
  --markdown-name "${RUN_NAME}.md" \
  --csv-name "${RUN_NAME}.csv"

sed -n '1,120p' "${SUMMARY_DIR}/${RUN_NAME}.md"
