#!/usr/bin/env bash
set -euo pipefail

CID="${CID:-container-b6wtjcnwt4fci83n}"
FILES_ADD="$(find configs/MLX.Sparse -type f -name '*.yaml' | sort | paste -sd, -)"

CONFIGS=(
  configs/MLX.Sparse/llama3_1_8b/fp16.yaml
  configs/MLX.Sparse/llama3_1_8b/dense_w2.yaml
  configs/MLX.Sparse/llama3_1_8b/dense_w4.yaml
  configs/MLX.Sparse/llama3_1_8b/magnitude_1_4_w4.yaml
  configs/MLX.Sparse/llama3_1_8b/magnitude_2_4_w4.yaml
  configs/MLX.Sparse/llama3_1_8b/sparsegpt_1_4_w4.yaml
  configs/MLX.Sparse/llama3_1_8b/sparsegpt_2_4_w4.yaml
  configs/MLX.Sparse/llama3_1_8b/spinquant_sparsegpt_1_4_w4.yaml
  configs/MLX.Sparse/llama3_1_8b/spinquant_sparsegpt_2_4_w4.yaml

  configs/MLX.Sparse/llama3_2_3b/fp16.yaml
  configs/MLX.Sparse/llama3_2_3b/dense_w2.yaml
  configs/MLX.Sparse/llama3_2_3b/dense_w4.yaml
  configs/MLX.Sparse/llama3_2_3b/magnitude_1_4_w4.yaml
  configs/MLX.Sparse/llama3_2_3b/magnitude_2_4_w4.yaml
  configs/MLX.Sparse/llama3_2_3b/sparsegpt_1_4_w4.yaml
  configs/MLX.Sparse/llama3_2_3b/sparsegpt_2_4_w4.yaml
  configs/MLX.Sparse/llama3_2_3b/spinquant_sparsegpt_1_4_w4.yaml
  configs/MLX.Sparse/llama3_2_3b/spinquant_sparsegpt_2_4_w4.yaml

  configs/MLX.Sparse/llama3_2_1b/fp16.yaml
  configs/MLX.Sparse/llama3_2_1b/dense_w2.yaml
  configs/MLX.Sparse/llama3_2_1b/dense_w4.yaml
  configs/MLX.Sparse/llama3_2_1b/magnitude_1_4_w4.yaml
  configs/MLX.Sparse/llama3_2_1b/magnitude_2_4_w4.yaml
  configs/MLX.Sparse/llama3_2_1b/sparsegpt_1_4_w4.yaml
  configs/MLX.Sparse/llama3_2_1b/sparsegpt_2_4_w4.yaml
  configs/MLX.Sparse/llama3_2_1b/spinquant_sparsegpt_1_4_w4.yaml
  configs/MLX.Sparse/llama3_2_1b/spinquant_sparsegpt_2_4_w4.yaml
)

for cfg in "${CONFIGS[@]}"; do
  model="$(basename "$(dirname "$cfg")")"
  name="$(basename "$cfg" .yaml)"
  title="Nightly ${model} ${name}"
  thestage project run \
    -cid "$CID" \
    -nl \
    -fa "$FILES_ADD" \
    -t "$title" \
    "bash scripts/run_thestage_pipeline.sh $cfg --force"
done
