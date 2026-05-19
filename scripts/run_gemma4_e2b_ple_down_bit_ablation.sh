#!/usr/bin/env bash
set -euo pipefail

VARIANT_SPEC="${1:-U_random256_5120}"
if [ "$#" -gt 0 ]; then
  shift
fi
PIPELINE_ARGS=("$@")

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
MISC_ROOT="${MISC_ROOT:-${WORKSPACE_ROOT}/misc}"
DEFAULT_RUNS_ROOT="${WORKSPACE_ROOT}/logs"
if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
fi

export TORSIONQUANT_RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"
export HF_ID="${HF_ID:-google/gemma-4-E2B-it}"
export GGUF_REPO="${GGUF_REPO:-unsloth/gemma-4-E2B-it-GGUF}"
export GGUF_REVISION="${GGUF_REVISION:-90f9618340396838ee7ff5b0ba2da27da62953d3}"
export SCHEDULE_POLICY="${SCHEDULE_POLICY:-q5_to_q4_keep_q6}"
export SCHEDULE_GROUP_SIZE="${SCHEDULE_GROUP_SIZE:-64}"
export EVAL_PROFILE="${EVAL_PROFILE:-light}"
export HESSIAN_AGGREGATION="${HESSIAN_AGGREGATION:-token}"
export PRUNE_SCORE="${PRUNE_SCORE:-schur}"

bash scripts/run_gemma4_e2b_prepare_unsloth.sh

SCHEDULE_DIR="${MISC_ROOT}/gemma4_gguf_hf/${GGUF_REPO//\//__}/${GGUF_REVISION}/schedules"
UD_SCHEDULE="${SCHEDULE_DIR}/gemma-4-E2B-it-UD-Q4_K_XL_${SCHEDULE_POLICY}_gs${SCHEDULE_GROUP_SIZE}.schedule.json"
if [ ! -f "${UD_SCHEDULE}" ]; then
  echo "Missing expected UD-Q4 schedule: ${UD_SCHEDULE}"
  exit 1
fi

ABLATION_ROOT="${ABLATION_ROOT:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_ultimate_v0/ple_down_bit_ablation}"
SCHEDULE_OUT_DIR="${ABLATION_ROOT}/schedules"
mkdir -p "${SCHEDULE_OUT_DIR}"

make_schedule() {
  local tag="$1"
  local ple_bit="$2"
  local down_bit="$3"
  local output="${SCHEDULE_OUT_DIR}/gemma-4-E2B-it-UD-Q4_K_XL_${tag}.schedule.json"
  "${WORKSPACE_VENV:-${MISC_ROOT}/.venv}/bin/python" - "${UD_SCHEDULE}" "${output}" "${tag}" "${ple_bit}" "${down_bit}" <<'PY'
import json
import sys
from pathlib import Path

source = Path(sys.argv[1])
target = Path(sys.argv[2])
tag = str(sys.argv[3])
ple_bit = None if sys.argv[4] == "-" else int(sys.argv[4])
down_bit = None if sys.argv[5] == "-" else int(sys.argv[5])

data = json.loads(source.read_text(encoding="utf-8"))
modules = data.get("modules")
if not isinstance(modules, dict):
    raise SystemExit(f"schedule has no modules map: {source}")

changed = []

def set_bit(name: str, bit: int) -> None:
    item = modules.get(name)
    if not isinstance(item, dict):
        raise SystemExit(f"missing schedule module: {name}")
    item["n_bit"] = int(bit)
    item["policy"] = f"{item.get('policy', 'schedule')}+{tag}"
    changed.append(name)

if ple_bit is not None:
    set_bit("model.language_model.embed_tokens_per_layer", ple_bit)

if down_bit is not None:
    for name, item in modules.items():
        if name.endswith(".mlp.down_proj"):
            if not isinstance(item, dict):
                raise SystemExit(f"invalid schedule entry: {name}")
            item["n_bit"] = int(down_bit)
            item["policy"] = f"{item.get('policy', 'schedule')}+{tag}"
            changed.append(name)

data["schedule_name"] = f"{data.get('schedule_name', source.stem)}_{tag}"
data["policy"] = f"{data.get('policy', 'schedule')}+{tag}"
data["ablation_overrides"] = {
    "tag": tag,
    "ple_embed_tokens_per_layer_bit": ple_bit,
    "down_proj_bit": down_bit,
    "changed_count": len(changed),
    "changed_preview": sorted(changed)[:20],
}
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
print(target)
print(json.dumps(data["ablation_overrides"], indent=2), file=sys.stderr)
PY
}

run_case() {
  local tag="$1"
  local target_profile="$2"
  local schedule_path="$3"
  local quant_note="$4"

  VIEW_DIR="${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_ultimate_v0/views" \
  CONFIG_DIR="${ABLATION_ROOT}/eval_configs/${tag}_${PRUNE_SCORE}_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}" \
  SUMMARY_DIR="${ABLATION_ROOT}/summaries/${tag}_${PRUNE_SCORE}_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}" \
  BASE_CONFIG="${BASE_CONFIG:-configs/gemma4_e2b/it_bf16_eoq_fullproj_symw4_checkpoint_dist_proxy_light.yaml}" \
  RUN_PREFIX="gemma4_e2b_it_bf16_${tag}" \
  OBR_KEY_PREFIX="${tag}_obr_e2b_ud_q4_k_xl" \
  QUANT_KEY_PREFIX="${tag}_gptq_after_obr_e2b_ud_q4_k_xl" \
  EVAL_PROFILE="${EVAL_PROFILE}" \
  HESSIAN_AGGREGATION="${HESSIAN_AGGREGATION}" \
  PRUNE_SCORE="${PRUNE_SCORE}" \
  OBR_TARGET_PROFILE="${target_profile}" \
  OBR_BACKEND_NAME="${OBR_BACKEND_NAME:-pcg_hvp}" \
  OBR_W_SYMMETRIC=true \
  OBR_QEP_ALPHA="${OBR_QEP_ALPHA:-0.5}" \
  WEIGHT_SCHEDULE_JSON="${schedule_path}" \
  WEIGHT_SCHEDULE_TAG="${tag}_sym" \
  FORCE_WEIGHT_SCHEDULE_SYMMETRIC=1 \
  SUMMARY_TITLE="Gemma4 E2B PLE/down bit ablation ${tag} ${PRUNE_SCORE} ${HESSIAN_AGGREGATION} ${EVAL_PROFILE}" \
  HESSIAN_NOTE="OBR/GPTQ Hessian aggregation is ${HESSIAN_AGGREGATION}; OBR pruning score is ${PRUNE_SCORE}." \
  QUANT_NOTE="${quant_note}" \
  bash scripts/run_gemma4_full_obr_schur_q5_to_q4_proxy.sh "${VARIANT_SPEC}" "${PIPELINE_ARGS[@]}"
}

PLE_W3_SCHEDULE="$(make_schedule plew3 3 -)"
PLE_W3_DOWN_W4_SCHEDULE="$(make_schedule plew3_downw4 3 4)"
PLE_W3_DOWN_W3_SCHEDULE="$(make_schedule plew3_downw3 3 3)"

run_case \
  "plew3_fullproj" \
  "all_layer_proj_except_embed_ple" \
  "${PLE_W3_SCHEDULE}" \
  "E2B full-projection PCG-OBR+QEP 4:8 with symmetric Unsloth-derived schedule; only embed_tokens_per_layer is forced to W3."

run_case \
  "plew3_nodown_downw4" \
  "all_layer_proj_except_down_embed_ple" \
  "${PLE_W3_DOWN_W4_SCHEDULE}" \
  "E2B PCG-OBR+QEP 4:8 excludes mlp.down_proj; embed_tokens_per_layer is W3 and all mlp.down_proj modules are dense W4 in the post-OBR GPTQ/QEP step."

run_case \
  "plew3_nodown_downw3" \
  "all_layer_proj_except_down_embed_ple" \
  "${PLE_W3_DOWN_W3_SCHEDULE}" \
  "E2B PCG-OBR+QEP 4:8 excludes mlp.down_proj; embed_tokens_per_layer is W3 and all mlp.down_proj modules are dense W3 in the post-OBR GPTQ/QEP step."
