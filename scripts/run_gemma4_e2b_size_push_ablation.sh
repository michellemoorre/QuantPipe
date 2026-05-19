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

ABLATION_ROOT="${ABLATION_ROOT:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_ultimate_v0/size_push_ablation}"
SCHEDULE_OUT_DIR="${ABLATION_ROOT}/schedules"
mkdir -p "${SCHEDULE_OUT_DIR}"

make_schedule() {
  local tag="$1"
  local ple_bit="$2"
  local token_bit="$3"
  local down_bit="$4"
  local sparse_bit="$5"
  local output="${SCHEDULE_OUT_DIR}/gemma-4-E2B-it-UD-Q4_K_XL_${tag}.schedule.json"
  "${WORKSPACE_VENV:-${MISC_ROOT}/.venv}/bin/python" - \
    "${UD_SCHEDULE}" "${output}" "${tag}" "${ple_bit}" "${token_bit}" "${down_bit}" "${sparse_bit}" <<'PY'
import json
import sys
from pathlib import Path

source = Path(sys.argv[1])
target = Path(sys.argv[2])
tag = str(sys.argv[3])
ple_bit = None if sys.argv[4] == "-" else int(sys.argv[4])
token_bit = None if sys.argv[5] == "-" else int(sys.argv[5])
down_bit = None if sys.argv[6] == "-" else int(sys.argv[6])
sparse_bit = None if sys.argv[7] == "-" else int(sys.argv[7])

data = json.loads(source.read_text(encoding="utf-8"))
modules = data.get("modules")
if not isinstance(modules, dict):
    raise SystemExit(f"schedule has no modules map: {source}")

changed: list[str] = []

def set_bit(name: str, bit: int) -> None:
    item = modules.get(name)
    if not isinstance(item, dict):
        raise SystemExit(f"missing schedule module: {name}")
    item["n_bit"] = int(bit)
    item["policy"] = f"{item.get('policy', 'schedule')}+{tag}"
    changed.append(name)

if ple_bit is not None:
    set_bit("model.language_model.embed_tokens_per_layer", ple_bit)
if token_bit is not None:
    set_bit("model.language_model.embed_tokens", token_bit)

sparse_suffixes = (
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".mlp.gate_proj",
    ".mlp.up_proj",
)
for name, item in modules.items():
    if not isinstance(item, dict):
        continue
    if down_bit is not None and name.endswith(".mlp.down_proj"):
        item["n_bit"] = int(down_bit)
        item["policy"] = f"{item.get('policy', 'schedule')}+{tag}"
        changed.append(name)
    if sparse_bit is not None and name.endswith(sparse_suffixes):
        item["n_bit"] = int(sparse_bit)
        item["policy"] = f"{item.get('policy', 'schedule')}+{tag}"
        changed.append(name)

data["schedule_name"] = f"{data.get('schedule_name', source.stem)}_{tag}"
data["policy"] = f"{data.get('policy', 'schedule')}+{tag}"
data["ablation_overrides"] = {
    "tag": tag,
    "ple_embed_tokens_per_layer_bit": ple_bit,
    "token_embed_bit": token_bit,
    "down_proj_bit": down_bit,
    "sparse_projection_bit": sparse_bit,
    "changed_count": len(changed),
    "changed_preview": sorted(changed)[:30],
}
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
print(target)
print(json.dumps(data["ablation_overrides"], indent=2), file=sys.stderr)
PY
}

run_case() {
  local tag="$1"
  local schedule_path="$2"
  local quant_note="$3"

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
  OBR_TARGET_PROFILE="all_layer_proj_except_down_embed_ple" \
  OBR_BACKEND_NAME="${OBR_BACKEND_NAME:-pcg_hvp}" \
  OBR_W_SYMMETRIC=true \
  OBR_QEP_ALPHA="${OBR_QEP_ALPHA:-0.5}" \
  WEIGHT_SCHEDULE_JSON="${schedule_path}" \
  WEIGHT_SCHEDULE_TAG="${tag}_sym" \
  FORCE_WEIGHT_SCHEDULE_SYMMETRIC=1 \
  SUMMARY_TITLE="Gemma4 E2B size-push ablation ${tag} ${PRUNE_SCORE} ${HESSIAN_AGGREGATION} ${EVAL_PROFILE}" \
  HESSIAN_NOTE="OBR/GPTQ Hessian aggregation is ${HESSIAN_AGGREGATION}; OBR pruning score is ${PRUNE_SCORE}. mlp.down_proj is excluded from OBR and quantized densely." \
  QUANT_NOTE="${quant_note}" \
  bash scripts/run_gemma4_full_obr_schur_q5_to_q4_proxy.sh "${VARIANT_SPEC}" "${PIPELINE_ARGS[@]}"
}

PLE2_TOK4_DOWN4="$(make_schedule plew2_tokw4_downw4 2 4 4 -)"
PLE2_TOK3_DOWN4="$(make_schedule plew2_tokw3_downw4 2 3 4 -)"
PLE2_TOK2_DOWN4="$(make_schedule plew2_tokw2_downw4 2 2 4 -)"
PLE2_TOK2_DOWN4_SPARSE3="$(make_schedule plew2_tokw2_downw4_sparsew3 2 2 4 3)"
PLE2_TOK2_DOWN3_SPARSE3="$(make_schedule plew2_tokw2_downw3_sparsew3 2 2 3 3)"

run_case \
  "plew2_tokw4_downw4" \
  "${PLE2_TOK4_DOWN4}" \
  "E2B size push: embed_tokens_per_layer W2, token embedding W4, dense mlp.down_proj W4; all other selected projections keep the symmetric Unsloth-derived schedule."

run_case \
  "plew2_tokw3_downw4" \
  "${PLE2_TOK3_DOWN4}" \
  "E2B size push: embed_tokens_per_layer W2, token embedding W3, dense mlp.down_proj W4; all other selected projections keep the symmetric Unsloth-derived schedule."

run_case \
  "plew2_tokw2_downw4" \
  "${PLE2_TOK2_DOWN4}" \
  "E2B size push: embed_tokens_per_layer W2, token embedding W2, dense mlp.down_proj W4; all other selected projections keep the symmetric Unsloth-derived schedule."

run_case \
  "plew2_tokw2_downw4_sparsew3" \
  "${PLE2_TOK2_DOWN4_SPARSE3}" \
  "E2B aggressive size push: embed_tokens_per_layer W2, token embedding W2, dense mlp.down_proj W4, and OBR-selected q/k/v/o/up/gate sparse projection modules forced to W3."

run_case \
  "plew2_tokw2_downw3_sparsew3" \
  "${PLE2_TOK2_DOWN3_SPARSE3}" \
  "E2B most aggressive size push: embed_tokens_per_layer W2, token embedding W2, dense mlp.down_proj W3, and OBR-selected q/k/v/o/up/gate sparse projection modules forced to W3."
