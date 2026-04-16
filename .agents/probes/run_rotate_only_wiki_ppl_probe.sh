#!/usr/bin/env bash
set -euo pipefail

if [ -f /etc/profile.d/torsionquant_workspace.sh ]; then
  # shellcheck disable=SC1091
  . /etc/profile.d/torsionquant_workspace.sh
elif [ -f /workspace/misc/.local/.env ]; then
  set -a
  # shellcheck disable=SC1091
  source /workspace/misc/.local/.env
  set +a
fi

export TORSIONQUANT_RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-/workspace/logs}"
export WORKSPACE_VENV="${WORKSPACE_VENV:-/workspace/misc/.venv}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/workspace/misc/cache/uv}"
export HF_HOME="${HF_HOME:-/workspace/misc/cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-/workspace/misc/cache/huggingface/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/workspace/misc/cache/huggingface/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/workspace/misc/cache/huggingface/transformers}"

cat > /tmp/llama3_2_1b_rotate_only_wiki_ppl.yaml <<'EOF'
run:
  name: probe_llama3_2_1b_rotate_only_wiki_ppl
  seed: 42

pipeline:
  - step: load
    name: load_model
    config:
      kind: hf_causal_lm
      hf_id: meta-llama/Llama-3.2-1B
      dtype: bfloat16
      device: cuda
  - step: transform
    name: rotate_model
    config:
      method: rotate
      fuse_norms: true
      residual_mode: weights
      online_hadamard: true
      apply_r4: true
      rotations:
        r1:
          mode: hadamard
        r2:
          enabled: true
          mode: hadamard
  - step: eval
    name: eval_ppl
    config:
      method: perplexity
      protocol: blockwise
      data:
        dataset: wikitext2-raw
        split: test
        seq_len: 2048
      metrics:
        perplexity: {}
EOF

"${WORKSPACE_VENV}/bin/python" scripts/run_pipeline.py --config /tmp/llama3_2_1b_rotate_only_wiki_ppl.yaml --force
