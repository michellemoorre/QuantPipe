#!/usr/bin/env bash
set -euo pipefail

GGUF_FILE="${GGUF_FILE:-gemma-4-E2B-it-UD-Q2_K_XL.gguf}"
GGUF_REPO="${GGUF_REPO:-unsloth/gemma-4-E2B-it-GGUF}"
GGUF_REVISION="${GGUF_REVISION:-main}"
HF_ID="${HF_ID:-google/gemma-4-E2B-it}"
CONVERT_DTYPE="${CONVERT_DTYPE:-bfloat16}"
FORCE="${FORCE:-true}"

base_name="${GGUF_FILE%.gguf}"
run_tag="${RUN_TAG:-${base_name}}"
run_tag="${run_tag,,}"
run_tag="${run_tag//-/_}"

workspace_root="${WORKSPACE_ROOT:-/workspace}"
misc_root="${MISC_ROOT:-${workspace_root}/misc}"
checkpoint_root="${CHECKPOINT_ROOT:-${misc_root}/gemma4_gguf_hf}"
checkpoint_dir="${checkpoint_root}/${GGUF_REPO//\//__}/${GGUF_REVISION}"
checkpoint_path="${checkpoint_dir}/${base_name}.${CONVERT_DTYPE}.pt"

run_name="gemma4_e2b_it_gguf_${run_tag}_dist_proxy_light"
load_name="gemma4_e2b_it_gguf_${run_tag}_hf"
config_dir="${CONFIG_DIR:-${workspace_root}/logs/generated/gemma4_e2b_unsloth_k_dist_proxy}"
config_path="${config_dir}/${run_name}.yaml"

export GGUF_FILE
export GGUF_REPO
export GGUF_REVISION
export HF_ID
export GGUF_FILES="${GGUF_FILE}"
export CONVERT_DTYPE

bash scripts/run_gemma4_e2b_prepare_unsloth.sh

mkdir -p "${config_dir}"
cat > "${config_path}" <<YAML
run:
  name: ${run_name}
  seed: 42

pipeline:
  - step: load
    name: load_model
    use: ${load_name}
  - step: eval
    name: eval_dist_proxy
    use: dist_proxy_light

load:
  ${load_name}:
    kind: hf_causal_lm
    hf_id: ${HF_ID}
    dtype: bfloat16
    device: cuda
    processor: auto
    checkpoint:
      path: ${checkpoint_path}
      key: state_dict
      strict: false

eval:
  dist_proxy_light:
    method: distribution_proxy
    profile: light
    teacher:
      hf_id: ${HF_ID}
      dtype: bfloat16
      device: cuda
YAML

echo "config:     ${config_path}"
echo "checkpoint: ${checkpoint_path}"

if [ "${FORCE}" = "true" ]; then
  bash scripts/run_thestage_pipeline.sh "${config_path}" --force
else
  bash scripts/run_thestage_pipeline.sh "${config_path}"
fi
