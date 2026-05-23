#!/usr/bin/env bash
set -euo pipefail

RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-/workspace/logs}"
export TORSIONQUANT_RUNS_ROOT="${RUNS_ROOT}"

SOURCE_RUN="${SOURCE_RUN:-gemma4_e2b_it_k3_release_bf16_only_klft_data_r4_s4096_release_lr1e5_dp1k_max3k}"
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:-${RUNS_ROOT}/${SOURCE_RUN}/steps/save_release_text_core/hybrid_checkpoint/hybrid_checkpoint.gguf}"

EVAL_RUN="${EVAL_RUN:-gemma4_e2b_it_k3_release_bf16_klft_ifeval_full_data_r4}"
CONFIG_DIR="${RUNS_ROOT}/eval-configs/gemma4_e2b_data_v2_r4"
CONFIG_PATH="${CONFIG_DIR}/${EVAL_RUN}.yaml"

mkdir -p "${CONFIG_DIR}"

cat > "${CONFIG_PATH}" <<YAML
run:
  name: ${EVAL_RUN}
  seed: 42

pipeline:
  - step: load
    name: load_klft_release_checkpoint
    use: gemma4_e2b_klft_release_checkpoint
  - step: eval
    name: eval_ifeval
    use: lm_eval_ifeval

load:
  gemma4_e2b_klft_release_checkpoint:
    kind: hf_causal_lm
    hf_id: google/gemma-4-E2B-it
    dtype: bfloat16
    device: cuda
    processor: auto
    checkpoint:
      path: ${SOURCE_CHECKPOINT}
      strict: true

eval:
  lm_eval_ifeval:
    method: lm_eval
    tasks:
      - ifeval
    batch_size: auto
    max_batch_size: 16
    add_bos_token: true
    apply_chat_template: true
    fewshot_as_multiturn: true
    enable_thinking: false
    gen_kwargs:
      until:
        - "<end_of_turn>"
        - "<turn|>"
        - "<eos>"
      max_gen_toks: 768
      do_sample: false
YAML

echo "KLFT release checkpoint:"
echo "  ${SOURCE_CHECKPOINT}"
echo "IFEval config:"
echo "  ${CONFIG_PATH}"
echo "Run name:"
echo "  ${EVAL_RUN}"

exec bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force
