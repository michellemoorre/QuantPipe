# Gemma 4 E2B experiments

Additive config surface for `google/gemma-4-E2B-it`.

Current defaults:
- HF target: `google/gemma-4-E2B-it`.
- Unsloth GGUF source: `unsloth/gemma-4-E2B-it-GGUF`.
- Pinned GGUF revision for the first pass:
  `90f9618340396838ee7ff5b0ba2da27da62953d3`.
- First Unsloth variants: `UD-Q4_K_XL` and `Q4_K_M`.
- Compression proxy schedule: extract the GGUF allocation from conversion
  metadata, then use the current production-style policy `Q5 -> W4`,
  `Q6 -> W6`, asymmetric block-64.

Prepare the GGUF-as-HF checkpoints and schedule JSONs in the container:

```bash
thestage project run -cid container-6o4xg35mre6guuy1 -t "Gemma 4 E2B prepare Unsloth GGUF" \
  "bash scripts/run_gemma4_e2b_prepare_unsloth.sh"
```

Run the first GPTQ/OBR proxy matrix on the current ultimate calibration view:

```bash
thestage project run -cid container-6o4xg35mre6guuy1 -t "Gemma 4 E2B schedule GPTQ OBR proxy" \
  "bash scripts/run_gemma4_e2b_schedule_proxy_matrix.sh U_random256_5120 --force"
```

Notes:
- `row_views` calibration files store text, so the E2B tokenizer is applied at
  runtime by the load/quantize pipeline. A dedicated E2B view directory can be
  built later if tokenizer drift becomes visible in snapshots.
- The GGUF-as-HF checkpoint is a dequantized evaluation proxy. It validates the
  Unsloth checkpoint under the repo's HF/lm_eval path, not llama.cpp packed
  runtime performance.
