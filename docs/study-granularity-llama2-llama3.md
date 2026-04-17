# Per-Channel vs Block-64 Study

This study isolates the effect of weight quantization granularity:

- `per-channel`
- `block-64` with `axis: 0`

The goal is to answer one concrete question:

> Are the current OBR / Wanda / QuaRot / SpinQuant results dominated by grouped quantization semantics rather than by the pruning or rotation recipe itself?

## Models

This study uses:

- `Llama-2-7B`
- `Llama-2-13B`
- `Meta-Llama-3.1-8B`

`Llama-3.1-8B` is used as the repo-native `3-8B` target because it is already onboarded in the current tree. This avoids mixing the granularity ablation with a new model-onboarding pass.

## P0 Baselines

Each model gets the same core matrix.

### Dense

- `fp16`

### Quant-only

- `RTN W4 per-channel`
- `RTN W4 block-64`
- `QuaRot W4 per-channel`
- `QuaRot W4 block-64`

### Composite

- `Wanda 2:4 + W4 per-channel`
- `Wanda 2:4 + W4 block-64`
- `Wanda 4:8 + W4 per-channel`
- `Wanda 4:8 + W4 block-64`
- `QuaRot + Wanda 2:4 + OBR black-box + W4 per-channel`
- `QuaRot + Wanda 2:4 + OBR black-box + W4 block-64`
- `QuaRot + Wanda 4:8 + OBR black-box + W4 per-channel`
- `QuaRot + Wanda 4:8 + OBR black-box + W4 block-64`

### Trainable Spin

- `SpinQuant train W4A8 per-channel`
- `SpinQuant train W4A8 block-64`

This gives `15` runs per model and `45` runs total.

For all `Wanda`-based configs in this study, calibration is kept at `128 x 2048` with `sequential` execution so the granularity comparison is not confounded by the weaker parallel variant.

## Why These Baselines

This is the minimum set that separates the likely failure modes.

- `RTN W4` tells us whether grouped quantization alone is moving the result.
- `QuaRot W4` tells us whether the quantizer-granularity interaction already appears on fixed rotated weights.
- `Wanda {2:4, 4:8} + W4` tells us whether the effect shows up in the simplest prune+quant composition before OBR.
- `QuaRot + Wanda + OBR + W4` is the direct black-box baseline we care about, with quantization semantics taken entirely from the `quantize` step.
- `SpinQuant train W4A8` tells us whether trainable rotation also depends strongly on granularity.

## Deferred P1 Runs

These are useful, but not necessary for the first pass:

- `QuaRot + Wanda + W4` without OBR
- `SparseGPT` variants
- `SpinJoint`

Those are best added only after we know whether `per-channel` alone already fixes the obvious regressions.

## Directory Layout

The configs live under:

- `configs/MLX.Sparse/studies/granularity/llama2_7b`
- `configs/MLX.Sparse/studies/granularity/llama2_13b`
- `configs/MLX.Sparse/studies/granularity/llama3_1_8b`

Each model uses the same split:

- `fp16.yaml`
- `quant/`
- `composite/`
- `spinquant/`

## Run List

Per model:

- `fp16.yaml`
- `quant/rtn_w4_per_channel.yaml`
- `quant/rtn_w4_block64.yaml`
- `quant/quarot_w4_per_channel.yaml`
- `quant/quarot_w4_block64.yaml`
- `composite/wanda_2_4_w4_per_channel.yaml`
- `composite/wanda_2_4_w4_block64.yaml`
- `composite/wanda_4_8_w4_per_channel.yaml`
- `composite/wanda_4_8_w4_block64.yaml`
- `composite/quarot_wanda_2_4_obr_w4_per_channel.yaml`
- `composite/quarot_wanda_2_4_obr_w4_block64.yaml`
- `composite/quarot_wanda_4_8_obr_w4_per_channel.yaml`
- `composite/quarot_wanda_4_8_obr_w4_block64.yaml`
- `spinquant/spinquant_train_w4a8_per_channel.yaml`
- `spinquant/spinquant_train_w4a8_block64.yaml`

All study configs in this tree run:

- `ppl` on `wikitext2-raw`
- `lm_eval` zero-shot on `hellaswag`
- `lm_eval` zero-shot on `mmlu`
