# 3B / 8B Study Matrix

This directory split is the new study surface under `MLX.Sparse`.

- Full ablation chassis: `configs/MLX.Sparse/studies/llama3_2_3b`
- Bigger-model validation shortlist: `configs/MLX.Sparse/studies/llama3_1_8b/shortlist`
- Historical flat configs stay in `configs/canonical`, `configs/smoke`, and `configs/MLX.Sparse/<model>/*.yaml`

Every study config in this tree now runs:

- `ppl` on `wikitext2-raw`
- `lm_eval` zero-shot on `hellaswag`
- `lm_eval` zero-shot on `mmlu`

## Why 3B and 8B

`Llama-3.2-3B` is the main study model because the effects are more visible than on `1B` and the repo already has live configs around it.

There is no prewired `7B` target in the current repo. The closest already-supported larger target is `Meta-Llama-3.1-8B`, so the validation set uses `8B` rather than inventing a new model family in the same cleanup pass.

If an exact `7B` target is needed later, that should be a separate model-onboarding pass.

## Main 3B Matrix

### A. Dense baseline

- `main/fp16.yaml`

### B. Quant-only

- `main/quant/rtn_w2.yaml`
- `main/quant/rtn_w4.yaml`
- `main/quant/quarot_w2.yaml`
- `main/quant/quarot_w4.yaml`

Notes:

- Separate `AWQ` / `GPTQ` backends are not wired in the current pipeline.
- A distinct fixed-weight `SpinQuant` quant-only path is not duplicated here; in the current repo the fixed Hadamard rotate primitive is the same shape as the `QuaRot`-style path, while the distinct `SpinQuant` path is the trainable one used in `SpinSparse` / `SpinJoint`.

### C. Sparse-only

- `main/sparse/magnitude_1_4.yaml`
- `main/sparse/magnitude_2_4.yaml`
- `main/sparse/wanda_1_4.yaml`
- `main/sparse/wanda_2_4.yaml`
- `main/sparse/spinsparse_1_4.yaml`
- `main/sparse/spinsparse_2_4.yaml`

### D. Composite / Joint Recipes

- Plain composition:
  - `main/composite/magnitude_1_4_w4.yaml`
  - `main/composite/magnitude_2_4_w4.yaml`
- SparseGPT:
  - `main/composite/sparsegpt_1_4.yaml`
  - `main/composite/sparsegpt_2_4.yaml`
- Calibration composition:
  - `main/composite/wanda_1_4_w4.yaml`
  - `main/composite/wanda_2_4_w4.yaml`
- SpinJoint:
  - `main/composite/spinjoint_1_4_w4.yaml`
  - `main/composite/spinjoint_2_4_w4.yaml`

## SparseGPT / OBR Status

`SparseGPT` is modeled in the study tree as a composite pruning baseline, but not as `SparseGPT + PTQ`.

In the current repository implementation:

- `sparsify.method: sparsegpt` is a pruning step
- the underlying Qlip.Algorithms implementation jointly computes a pruning mask and an OBS-style reconstructed `updated_weight`
- the new study tree therefore keeps it under `main/composite/*`
- there are no new `step: obr` study configs in this tree

The only configs that currently exercise the repository's `OBR` path remain the legacy `SpinQuant + SparseGPT + PTQ + OBR` recipes in the flat `MLX.Sparse` model folders:

- `configs/MLX.Sparse/llama3_2_3b/spinquant_sparsegpt_1_4_w4.yaml`
- `configs/MLX.Sparse/llama3_2_3b/spinquant_sparsegpt_2_4_w4.yaml`
- `configs/MLX.Sparse/llama3_1_8b/spinquant_sparsegpt_1_4_w4.yaml`
- `configs/MLX.Sparse/llama3_1_8b/spinquant_sparsegpt_2_4_w4.yaml`

The same `1B` legacy configs still exist as reference regressions, but they are not part of the main `3B / 8B` sweep.

## Spin Ablation

Goal: check whether rotation actually helps, and where it starts hurting pruning.

Use these comparisons on `3B`:

- Rotation exactness:
  - `main/fp16.yaml`
  - `ablations/spin/quarot_fp16.yaml`
- Sparse-only pruning harm:
  - `main/sparse/magnitude_1_4.yaml`
  - `ablations/spin/quarot_magnitude_1_4.yaml`
  - `main/sparse/magnitude_2_4.yaml`
  - `ablations/spin/quarot_magnitude_2_4.yaml`
- Quantized pruning harm:
  - `main/composite/magnitude_1_4_w4.yaml`
  - `ablations/spin/quarot_magnitude_1_4_w4.yaml`
  - `main/composite/magnitude_2_4_w4.yaml`
  - `ablations/spin/quarot_magnitude_2_4_w4.yaml`
- Trainable spin recovery:
  - `main/sparse/spinsparse_2_4.yaml`
  - `main/composite/spinjoint_2_4_w4.yaml`

Recommended readout order:

1. `fp16` vs `quarot_fp16`
2. `magnitude` vs `quarot+magnitude`
3. `magnitude+w4` vs `quarot+magnitude+w4`
4. `quarot+magnitude+w4` vs `spinjoint_2_4_w4`

## Order Ablation

Goal: measure whether composition order is part of the result, not just implementation noise.

Primary `3B` order checks:

- Magnitude composition:
  - `main/composite/magnitude_2_4_w4.yaml`
  - `ablations/order/magnitude_2_4_quantize_then_sparsify_w4.yaml`
- Wanda composition:
  - `main/composite/wanda_2_4_w4.yaml`
  - `ablations/order/wanda_2_4_quantize_then_sparsify_w4.yaml`
- SpinJoint composition:
  - `main/composite/spinjoint_2_4_w4.yaml`
  - `ablations/order/spinjoint_2_4_rotate_sparsify_quantize_optimize_w4.yaml`

Use `2:4` first. If the order effect is real there, extend the same pattern to `1:4`.

These order-ablation runs are intentionally research-oriented. The historical pipeline design notes treat `quantize -> sparsify` as a fragile path that may need explicit compatibility checks, so these configs should be treated as lower-confidence than the baseline `sparsify -> quantize` runs.

## 8B Shortlist

The `8B` shortlist is intentionally smaller. It is there to validate that the `3B` findings are not just a small-model artifact.

- `shortlist/fp16.yaml`
- `shortlist/quant/rtn_w2.yaml`
- `shortlist/quant/rtn_w4.yaml`
- `shortlist/quant/quarot_w2.yaml`
- `shortlist/quant/quarot_w4.yaml`
- `shortlist/composite/magnitude_2_4_w4.yaml`
- `shortlist/composite/sparsegpt_2_4.yaml`
- `shortlist/composite/wanda_2_4_w4.yaml`
- `shortlist/composite/spinjoint_2_4_w4.yaml`

## Run List

This is the concrete first-pass run list.

### P0: 3B main matrix

- `configs/MLX.Sparse/studies/llama3_2_3b/main/fp16.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/main/quant/rtn_w2.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/main/quant/rtn_w4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/main/quant/quarot_w2.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/main/quant/quarot_w4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/main/sparse/magnitude_1_4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/main/sparse/magnitude_2_4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/main/sparse/wanda_1_4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/main/sparse/wanda_2_4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/main/sparse/spinsparse_1_4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/main/sparse/spinsparse_2_4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/main/composite/magnitude_1_4_w4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/main/composite/magnitude_2_4_w4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/main/composite/sparsegpt_1_4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/main/composite/sparsegpt_2_4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/main/composite/wanda_1_4_w4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/main/composite/wanda_2_4_w4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/main/composite/spinjoint_1_4_w4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/main/composite/spinjoint_2_4_w4.yaml`

### P0.5: 3B ablations

- `configs/MLX.Sparse/studies/llama3_2_3b/ablations/spin/quarot_fp16.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/ablations/spin/quarot_magnitude_1_4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/ablations/spin/quarot_magnitude_2_4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/ablations/spin/quarot_magnitude_1_4_w4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/ablations/spin/quarot_magnitude_2_4_w4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/ablations/order/magnitude_2_4_quantize_then_sparsify_w4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/ablations/order/wanda_2_4_quantize_then_sparsify_w4.yaml`
- `configs/MLX.Sparse/studies/llama3_2_3b/ablations/order/spinjoint_2_4_rotate_sparsify_quantize_optimize_w4.yaml`

### P1: 8B shortlist

- `configs/MLX.Sparse/studies/llama3_1_8b/shortlist/fp16.yaml`
- `configs/MLX.Sparse/studies/llama3_1_8b/shortlist/quant/rtn_w2.yaml`
- `configs/MLX.Sparse/studies/llama3_1_8b/shortlist/quant/rtn_w4.yaml`
- `configs/MLX.Sparse/studies/llama3_1_8b/shortlist/quant/quarot_w2.yaml`
- `configs/MLX.Sparse/studies/llama3_1_8b/shortlist/quant/quarot_w4.yaml`
- `configs/MLX.Sparse/studies/llama3_1_8b/shortlist/composite/magnitude_2_4_w4.yaml`
- `configs/MLX.Sparse/studies/llama3_1_8b/shortlist/composite/sparsegpt_2_4.yaml`
- `configs/MLX.Sparse/studies/llama3_1_8b/shortlist/composite/wanda_2_4_w4.yaml`
- `configs/MLX.Sparse/studies/llama3_1_8b/shortlist/composite/spinjoint_2_4_w4.yaml`

### Legacy MLX.Sparse SpinQuant reruns

These should be rerun explicitly because they are the current `MLX.Sparse` configs that already contain `SpinQuant`, and the `3B / 8B` ones are still directly relevant:

- `configs/MLX.Sparse/llama3_2_3b/spinquant_sparsegpt_1_4_w4.yaml`
- `configs/MLX.Sparse/llama3_2_3b/spinquant_sparsegpt_2_4_w4.yaml`
- `configs/MLX.Sparse/llama3_1_8b/spinquant_sparsegpt_1_4_w4.yaml`
- `configs/MLX.Sparse/llama3_1_8b/spinquant_sparsegpt_2_4_w4.yaml`

Optional legacy regression checks only:

- `configs/MLX.Sparse/llama3_2_1b/spinquant_sparsegpt_1_4_w4.yaml`
- `configs/MLX.Sparse/llama3_2_1b/spinquant_sparsegpt_2_4_w4.yaml`

## What Is Still Missing

- Dedicated `AWQ` backend
- Dedicated `GPTQ` backend
- An exact `7B` model target with tested rotate / sparsify / optimize support
- A new study-native `OBR` tree; today `OBR` still lives only in the legacy flat `MLX.Sparse` SpinQuant configs
