# Gemma 4 E4B experiments

Initial config surface for Gemma 4 E4B compression work.

Current assumptions:
- `google/gemma-4-E4B-it` is the instruction-tuned checkpoint to validate first.
- `google/gemma-4-E4B` is the base checkpoint for plain LM baselines.
- Gemma `-it` configs use `processor: auto` so chat-template formatting can route through `AutoProcessor` when needed.
- For `-it` smoke runs, use chat-template-aware KL and `lm_eval` before treating perplexity as a quality signal.
- For Gemma-style hybrid/local attention, use `sliding_window` perplexity rather than the older blockwise Llama-style configs.
- PLE-like modules must be excluded from quantization and sparsity. Gemma configs use `*per_layer*`-style wildcard exclusions plus protected-module guards so a run fails if the PLE patterns do not match the loaded model. Avoid broad `*ple*`: it also matches unrelated names like `subsample`.
- Native HF/QLIP W4 and Unsloth GGUF quants are separate baselines. Do not report them as the same quantizer.
- `it_bf16_awq_ud_q4_k_xl_schedule_dist_proxy_ultrafast.yaml` uses QLIP AWQ with the Unsloth `UD-Q4_K_XL` W4/W5/W6 weight schedule. It is not a GGUF-format reproduction; it is an AWQ mixed-bit baseline with matching layer bit allocation.
- `it_bf16_awq_ud_q4_k_xl_text_mlx_calib_materialized_dist_proxy_ultrafast.yaml` is the current closest Unsloth-reproduction smoke: text-only QLIP AWQ, Unsloth `UD-Q4_K_XL` text weight schedule, `mlx-community/mlx_lm_calibration_v5` calibration, dense AWQ materialization, and ultrafast distribution proxy.
- `it_bf16_awq_ud_q4_k_xl_text_mlx_calib_asym_materialized_dist_proxy_ultrafast.yaml` repeats that smoke with asymmetric QLIP weight quantization (`weights.symmetric=false`) as a closer affine approximation to GGUF K-quant behavior.
- Matching `*_dist_proxy_fast.yaml` variants exist for sym/asym text-only AWQ when ultrafast top-1 or KL signals need a less noisy prompt set without running full downstream benchmarks.
- `it_bf16_awq_ud_q4_k_xl_text_mlx_calib_full_asym_materialized_dist_proxy_fast.yaml` is the first larger-calibration asymmetric AWQ probe: all available MLX calibration chunks, `n_grid=20`, and `max_cached_batches=4`.
- `it_bf16_awq_ud_q4_k_xl_text_mlx_calib_full_asym_gguf_gs_materialized_dist_proxy_fast.yaml` keeps the same asymmetric AWQ probe but uses GGUF-like scale group sizes: W4/W5 block32 and W6 block16.
- `it_bf16_llama_k_ud_q4_k_xl_text_no_imatrix_gguf_gs_dist_proxy_fast.yaml` uses a materialized HF-native K-like quantizer with the same text-only `UD-Q4_K_XL` schedule and GGUF-like group sizes, but no calibration imatrix.
- `it_bf16_llama_k_ud_q4_k_xl_text_mlx_imatrix_gguf_gs_dist_proxy_fast.yaml` repeats that K-like quantizer with MLX calibration v5 imatrix weighting.
- `it_bf16_llama_k_ud_q4_k_xl_text_mlx_imatrix_exact_alloc_per_group_dist_proxy_fast.yaml` keeps the exact `UD-Q4_K_XL` W4/W5/W6 text allocation and MLX imatrix, but disables K-quant scale/min superblocks for a cleaner per-group W4-style proxy.
- `it_bf16_gptq_ud_q4_k_xl_text_mlx_calib8_dist_proxy_fast.yaml` starts the OBR-standalone merge path: it uses the same text-only `UD-Q4_K_XL` W4/W5/W6 allocation, but applies a materialized layerwise GPTQ correction from the standalone OBR backend. Token embeddings use RTN fallback because they have no Linear input Hessian. The GPTQ runner captures decoder-layer inputs once and then replays one layer at a time, matching the `obr_standalone` execution shape.
- `it_bf16_gptq_llama_k_rtn_ud_q4_k_xl_text_bartowski_v5_full5120_dist_proxy_fast.yaml` keeps the GPTQ Hessian correction path, then materializes the corrected weights through the llama-k RTN quant/dequant backend. It is a quality probe for "GPTQ correction + K-like RTN math", not a true GPTQ inner-loop K-quant implementation.
- GPTQ configs can enable the first QEP bridge with `gptq.qep.alpha > 0`. This copies one FP reference decoder layer at a time, collects current-vs-reference input drift per GPTQ group, and adds a dense QEP correction before the usual GPTQ quantization. This is not full OBR: pruning masks and `obr_alpha` are intentionally not part of this path yet.
- GPTQ configs can enable activation-order column sorting with `gptq.act_order: true`. The implementation sorts columns by descending Hessian diagonal inside each Linear GPTQ solve, quantizes in that order, then restores the materialized weight to the original column order.
- Matching `*_dist_proxy_standard.yaml` variants exist for the current compact quality set: BF16, Unsloth UD-Q4_K_XL, Unsloth Q4_K_M, llama-k imatrix, plain GPTQ, GPTQ+llama-k RTN, GPTQ+QEP, and GPTQ+QEP+llama-k RTN.
- `it_bf16_awq_llama_k_ud_q4_k_xl_text_mlx_imatrix_exact_alloc_gguf_gs_dist_proxy_fast.yaml` first collects AWQ input scales, then applies llama-k to `W * s` and materializes `Q_K(W * s) / s`; token embeddings are still llama-k only because they have no Linear input activation.
- `it_bf16_awq_llama_k_ud_q4_k_xl_text_no_imatrix_exact_alloc_gguf_gs_dist_proxy_fast.yaml` repeats the AWQ-preconditioned llama-k probe with `imatrix.enabled=false`, so qkx3 does not receive activation-square importance weights.
- Distribution proxy configs use fixed prompt sets in `/workspace/misc/gemma4_dist_proxy`. Run them through `scripts/run_gemma4_dist_proxy.sh`; it builds the prompt files once and then reuses them. Profiles are `ultrafast`, `fast`, `standard`, and `light`; `light` uses the standard prompt set/path length/top-k but skips candidate greedy-path/LCP metrics.

Open item:
- For Unsloth reproduction, keep `include_module_patterns: ["model.language_model.*"]` so vision/audio towers are not quantized by the text GGUF path.
- GGUF eval needs an exact `GGUF_REVISION` because Unsloth has been updating Gemma 4 chat-template assets.

Suggested validation order:
1. `configs/gemma4_e4b/it_bf16_inspect_modules.yaml`
2. `configs/gemma4_e4b/it_bf16_kl_smoke.yaml`
3. `configs/gemma4_e4b/it_bf16_qlip_w4_kl_smoke.yaml`
4. `configs/gemma4_e4b/it_bf16_lm_eval_smoke.yaml`
5. `configs/gemma4_e4b/base_bf16_wiki_ppl.yaml`
6. `configs/gemma4_e4b/it_bf16_sparsegpt_2_4_qlip_w4_kl_smoke.yaml`

To evaluate a community GGUF quant under the same HF/lm_eval protocol, first
dequantize it into a torch checkpoint and then run the generated pipeline config:

```bash
thestage project run -cid <container_id> -t "Gemma 4 E4B IT GGUF as HF lm_eval" \
  "GGUF_REVISION=<hf_commit> GGUF_FILE=gemma-4-E4B-it-UD-Q4_K_XL.gguf bash scripts/run_gemma4_gguf_hf_lm_eval.sh"
```

Run through TheStage, for example:

```bash
thestage project run -cid <container_id> -t "Gemma 4 E4B IT bf16 smoke" "bash scripts/run_thestage_pipeline.sh configs/gemma4_e4b/it_bf16_lm_eval_smoke.yaml --force"
```

Distribution proxy example:

```bash
thestage project run -cid <container_id> -t "Gemma 4 E4B IT BF16 dist proxy fast" \
  "bash scripts/run_gemma4_dist_proxy.sh configs/gemma4_e4b/it_bf16_dist_proxy_fast.yaml --force"
```

Ultrafast distribution proxy example:

```bash
thestage project run -cid <container_id> -t "Gemma 4 E4B IT UD-Q4 dist proxy ultrafast" \
  "bash scripts/run_gemma4_dist_proxy.sh configs/gemma4_e4b/it_gguf_ud_q4_k_xl_dist_proxy_ultrafast.yaml --force"
```

GGUF runtime baseline example:

```bash
thestage project run -cid <container_id> -t "Gemma 4 E4B IT GGUF UD-Q4 smoke" \
  "GGUF_REVISION=<hf_commit> GGUF_FILE=gemma-4-E4B-it-UD-Q4_K_XL.gguf LLAMA_CPP_BUILD_DIR=/workspace/misc/llama.cpp/build-cuda bash scripts/run_gemma4_gguf_eval.sh"
```

GGUF WikiText diagnostic example:

```bash
thestage project run -cid <container_id> -t "Gemma 4 E4B IT GGUF UD-Q4 WikiText PPL diag" \
  "GGUF_REVISION=<hf_commit> GGUF_FILE=gemma-4-E4B-it-UD-Q4_K_XL.gguf WIKITEXT_FILE=/workspace/misc/datasets/wikitext2_raw_test.txt LLAMA_PPL_CHUNKS=64 LLAMA_PPL_STRIDE=512 bash scripts/run_gemma4_gguf_eval.sh"
```

Community notes to keep visible in reports:
- Unsloth recommends KL divergence for quantization error; PPL can miss answer flips.
- The llama.cpp E4B base issue reported a steep PPL cliff at Q4/Q3, unlike E2B.
- The MLX community discussion linked garbage outputs to quantized PLE layers.
