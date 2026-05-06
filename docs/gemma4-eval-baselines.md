# Gemma 4 E4B Eval Baselines

This note is the canonical place for Gemma 4 E4B eval protocol decisions,
community baseline context, collected results, and artifact locations.

## Current Position

We evaluate `google/gemma-4-E4B-it` as an instruction-tuned model, not as a
base LM. All `-it` quality rows should use the model chat template. Thinking
mode is task-dependent: instruction-following checks such as IFEval should use
`enable_thinking=false`, while reasoning-style checks such as Minerva MATH-500
can use `enable_thinking=true`. Raw prompt PPL is not comparable to
chat-formatted bench rows and should only be used when the protocol is
explicitly documented.

Current quality ordering from collected rows:

| Candidate | Current read |
|---|---|
| Native BF16 HF | Full-precision reference. KL sanity is effectively zero against itself. |
| `UD-Q4_K_XL` GGUF-as-HF | Best current quant baseline by KL; full IFEval/MMLU-Pro is closest to BF16 overall. |
| `Q4_K_M` GGUF-as-HF | Slightly worse by KL; full MMLU-Pro is close, but full IFEval loses more than `UD-Q4_K_XL`. |

Do not compare native QLIP W4 and Unsloth GGUF Q4 as if they are the same
quantizer. Report model id, checkpoint source, quant file/config, revision,
runtime path, and prompt formatting for every row.

## Protocol Invariants

- Target IT model: `google/gemma-4-E4B-it`
- Base model for plain LM diagnostics only: `google/gemma-4-E4B`
- Runtime baseline container: `main-4-17` / `container-6o4xg35mre6guuy1`
- GGUF repo/revision: `unsloth/gemma-4-E4B-it-GGUF` at `653803f092503c04a65164346f3208a36e707693`
- Chat formatting: `apply_chat_template=true` for `lm_eval`; dataset-level `format: chat_template` for PPL/KL
- Thinking: `enable_thinking=false` for instruction-following rows; `enable_thinking=true` for reasoning rows when documented in the config
- GGUF-as-HF conversion: dequantize GGUF tensors to BF16 torch checkpoint, then run the same HF forward path as native checkpoints
- PLE policy: do not quantize or prune PLE-like modules; current protected patterns are `*per_layer*`, `*layer_embed*`, and `*embedding_per_layer*`

Avoid broad `*ple*` patterns because they can match unrelated names such as
`subsample`. Runs where protected PLE patterns do not match should fail or be
discarded.

## Community Signals

- Unsloth's Gemma 4 guide describes E4B as dense + PLE with 128K context and recommends disabling thinking for llama-server with `--chat-template-kwargs '{"enable_thinking":false}'`.
- Hugging Face's Gemma 4 blog recommends using the built-in chat template to avoid subtle prompt-formatting mistakes.
- Unsloth's Dynamic 2.0 GGUF notes recommend KL divergence for quantization error because PPL can hide answer flips.
- llama.cpp issue `#22407` reports E4B base PPL degrading sharply at Q4/Q3, while E2B degrades much more gradually.
- The MLX community Gemma 4 4-bit discussion linked bad generations to quantized PLE layers; treat PLE exclusion as mandatory until an ablation proves otherwise.

References:

- <https://unsloth.ai/docs/models/gemma-4>
- <https://unsloth.ai/docs/basics/unsloth-dynamic-2.0-ggufs>
- <https://github.com/ggml-org/llama.cpp/issues/22407>
- <https://huggingface.co/blog/gemma4>
- <https://huggingface.co/mlx-community/gemma-4-e2b-4bit/discussions/1>
- <https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF>

## Existing In-Repo Context

The older confirmed baselines are Llama-focused and should only be used as
sanity anchors for the pipeline, not as Gemma evidence:

| Family | Best relevant row | Signal |
|---|---|---|
| Llama-2-7B quant-only | RTN W4 block64 PPL `5.751` vs fp16 `5.496` | Block64 W4 can stay close to dense. |
| Llama-2-7B sparse+quant | Wanda 4:8 + W4 block64 PPL `8.416` | Strongest confirmed 4:8 + W4 row. |
| Llama-3.2-3B quant-only | Dense W4 PPL `8.2896` vs fp16 `7.7678` | Dense W4 remained healthy. |
| Llama-3.2-3B sparse+quant | SparseGPT 2:4 + W4 PPL `17.9869` | Usable pruning reference, but much weaker than dense W4. |
| Llama-2-7B OBR checkpoint eval | `w4a16kv16` 4:8 reference configs | Checkpoint-only reference, not a Gemma path. |

## Implemented Gemma Eval Paths

| Path | Status | Notes |
|---|---|---|
| Native BF16 HF `lm_eval` | Collected | Full-precision downstream task reference. |
| Native BF16 HF PPL/KL | Collected | PPL is chat-template WikiText2 diagnostic; KL is BF16-vs-BF16 sanity. |
| Distribution proxy | Configured | Fixed prompt-set BF16-vs-candidate proxy for fast quant/prune sweeps. |
| GGUF `UD-Q4_K_XL` as HF checkpoint | Collected | Converted from GGUF to BF16 torch state dict, evaluated through HF. |
| GGUF `Q4_K_M` as HF checkpoint | Collected | Same conversion/eval protocol as `UD-Q4_K_XL`. |
| Native QLIP W4 with PLE guard | Configured smoke | Needs full downstream/KL row after dense and GGUF baselines are stable. |
| Native QLIP AWQ with `UD-Q4_K_XL` weight schedule | Materialized ultrafast smoke collected | QLIP AWQ W4/W5/W6 by Unsloth layer allocation; not GGUF quant math. |
| Native QLIP AWQ text-only with `UD-Q4_K_XL` schedule + MLX calibration | Materialized ultrafast and fast proxy collected | Closest current Unsloth-reproduction path; excludes vision/audio towers and uses `mlx-community/mlx_lm_calibration_v5`. |
| SparseGPT 2:4 + QLIP W4 | Configured smoke | Run only after dense W4 is sane. |
| llama.cpp runtime GGUF | Diagnostic path only | Useful for runtime checks, but not the equalized HF eval protocol. |

## GGUF Conversion Notes

Conversion script:

- `scripts/convert_gemma4_gguf_to_hf_checkpoint.py`

Observed conversion for both collected GGUF files:

- 666 text tensors loaded into the HF model.
- 54 GGUF materialized shared-KV tensors skipped because HF Gemma4 reuses KV tensors for the final shared layers.
- `rope_freqs.weight` skipped because HF reconstructs rotary buffers from config.
- Converted checkpoints are stored under `/workspace/misc/gemma4_gguf_hf/unsloth__gemma-4-E4B-it-GGUF/653803f092503c04a65164346f3208a36e707693/`.

This path is not a llama.cpp runtime measurement. It intentionally runs
dequantized GGUF weights through the HF Gemma4 forward implementation so that
chat formatting, PLE behavior, and loglikelihood scoring match the native HF
baseline.

## Downstream Task Results

Protocol:

- Task set: `hellaswag`, `arc_easy`, `arc_challenge`, `piqa`, `winogrande`, `boolq`
- Few-shot: 0-shot
- Limit: none
- `apply_chat_template: true`
- `fewshot_as_multiturn: false`
- `enable_thinking: false`
- `batch_size: auto`
- `max_batch_size: 16`
- `add_bos_token: true`

| Model | Task ID | HellaSwag acc_norm | ARC-E acc_norm | ARC-C acc_norm | PIQA acc_norm | WinoGrande acc | BoolQ acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native BF16 HF | `task-7lshlze62afe1tmv` | 0.3491 | 0.3413 | 0.2440 | 0.5778 | 0.4886 | 0.6927 |
| `UD-Q4_K_XL` GGUF-as-HF | `task-wn8qo7g8izzg75mh` | 0.3440 | 0.3295 | 0.2406 | 0.5789 | 0.4893 | 0.6584 |
| `Q4_K_M` GGUF-as-HF | `task-cal3m9vrlgmowb13` | 0.3463 | 0.3300 | 0.2423 | 0.5724 | 0.4767 | 0.6820 |

Readout:

- Both GGUF rows are close to BF16 on this six-task 0-shot slice.
- `UD-Q4_K_XL` is better on PIQA and WinoGrande, worse on BoolQ.
- `Q4_K_M` has the best BoolQ among the collected rows, but worse WinoGrande and PIQA.
- These downstream rows are the current primary baseline for external comparison.

Artifacts:

- `/workspace/logs/gemma4_e4b_it_bf16_hf_lm_eval_full_0shot`
- `/workspace/logs/gemma4_e4b_it_gguf_ud_q4_k_xl_hf_lm_eval_full_0shot`
- `/workspace/logs/gemma4_e4b_it_gguf_q4_k_m_hf_lm_eval_full_0shot`

## Obsolete Instruction And Reasoning Limit32 Results

These rows are kept for provenance only. They were collected before the
Gemma4 chat-template fixes:

- stop strings were not explicitly set for generative tasks,
- `fewshot_as_multiturn=false` packed few-shot examples into one user turn,
- MATH-500 and MMLU-Pro shared one eval step with `enable_thinking=true`.

Use the fixed table below for current checkpoint comparisons.

Protocol:

- Shared model path: HF Gemma4 forward, including GGUF-as-HF converted checkpoints
- Limit: 32 examples per task
- `add_bos_token: true`
- `apply_chat_template: true`
- `fewshot_as_multiturn: false`
- `log_samples: true`
- IFEval step: `tasks=[ifeval]`, `enable_thinking=false`
- Reasoning step: `tasks=[minerva_math500, leaderboard_mmlu_pro]`, `enable_thinking=true`
- MATH-500 task: `minerva_math500`, task-default few-shot/COT and `math_verify`
- MMLU-Pro task: `leaderboard_mmlu_pro`, task-default 5-shot multiple choice

| Model | Task ID | IFEval prompt strict | IFEval inst strict | MATH exact | MATH verify | MMLU-Pro acc |
|---|---:|---:|---:|---:|---:|---:|
| Native BF16 HF | `task-e4jbgwabq8i30gtf` | 0.1250 | 0.2500 | 0.4688 | 0.5312 | 0.3125 |
| `UD-Q4_K_XL` GGUF-as-HF | `task-e45t64myo55nj0bw` | 0.1250 | 0.2500 | 0.4062 | 0.4375 | 0.3125 |
| `Q4_K_M` GGUF-as-HF | `task-60j75hz24b3t4jno` | 0.1250 | 0.2500 | 0.4062 | 0.4375 | 0.3438 |

Artifacts:

- `/workspace/logs/gemma4_e4b_it_bf16_instruction_reasoning_lm_eval_limit32`
- `/workspace/logs/gemma4_e4b_it_gguf_ud_q4_k_xl_instruction_reasoning_lm_eval_limit32`
- `/workspace/logs/gemma4_e4b_it_gguf_q4_k_m_instruction_reasoning_lm_eval_limit32`

## Fixed Instruction And Reasoning Limit32 Results

Protocol:

- Shared model path: HF Gemma4 forward, including GGUF-as-HF converted checkpoints
- Limit: 32 examples per task
- `add_bos_token: true`
- `apply_chat_template: true`
- `fewshot_as_multiturn: true`
- `log_samples: true`
- IFEval step: `tasks=[ifeval]`, `enable_thinking=false`, `until=["<end_of_turn>", "<turn|>", "<eos>"]`, `max_gen_toks=768`
- MATH-500 step: `tasks=[minerva_math500]`, `enable_thinking=true`, `until=["<end_of_turn>", "<turn|>", "<eos>"]`, `max_gen_toks=2048`
- MMLU-Pro step: `tasks=[leaderboard_mmlu_pro]`, `enable_thinking=false`
- MATH-500 task: `minerva_math500`, task-default few-shot/COT and `math_verify`
- MMLU-Pro task: `leaderboard_mmlu_pro`, task-default 5-shot multiple choice

| Model | Task ID | IFEval prompt strict | IFEval inst strict | MATH exact | MATH verify | MMLU-Pro acc |
|---|---:|---:|---:|---:|---:|---:|
| Native BF16 HF | `task-ph5o9dkdmsyxp2en` | 0.8750 | 0.9167 | 0.1875 | 0.5938 | 0.5625 |
| `UD-Q4_K_XL` GGUF-as-HF | `task-z6cvxw6gd1mpvb31` | 0.8750 | 0.8958 | 0.1250 | 0.6562 | 0.5000 |
| `Q4_K_M` GGUF-as-HF | `task-tm4a75wmlegjswwg` | 0.8125 | 0.8542 | 0.1562 | 0.7188 | 0.5312 |

Readout:

- IFEval is now in a sane range. `UD-Q4_K_XL` matches BF16 at prompt strict and
  loses one instruction-level example; `Q4_K_M` loses two prompt-level examples.
- MATH-500 and MMLU-Pro are noisy at `limit=32`. The GGUF rows are not worse on
  MATH verify here, while MMLU-Pro shows small losses versus BF16.
- This is the current comparable smoke slice for GGUF conversion degradation
  under the same HF runtime. Use `limit=64+` or full before ranking close rows.

Artifacts:

- `/workspace/logs/gemma4_e4b_it_bf16_instruction_reasoning_lm_eval_limit32_fixed`
- `/workspace/logs/gemma4_e4b_it_gguf_ud_q4_k_xl_instruction_reasoning_lm_eval_limit32_fixed`
- `/workspace/logs/gemma4_e4b_it_gguf_q4_k_m_instruction_reasoning_lm_eval_limit32_fixed`

## Fixed IFEval And MMLU-Pro Full Results

Protocol:

- Shared model path: HF Gemma4 forward, including GGUF-as-HF converted checkpoints
- Limit: none
- Task set: `ifeval`, `leaderboard_mmlu_pro`
- `add_bos_token: true`
- `apply_chat_template: true`
- `fewshot_as_multiturn: true`
- `log_samples: false`
- IFEval step: `enable_thinking=false`, `until=["<end_of_turn>", "<turn|>", "<eos>"]`, `max_gen_toks=768`
- MMLU-Pro step: `enable_thinking=false`
- MMLU-Pro task: `leaderboard_mmlu_pro`, task-default 5-shot multiple choice

| Model | Task ID | IFEval prompt strict | IFEval inst strict | IFEval prompt loose | IFEval inst loose | MMLU-Pro acc | MMLU-Pro stderr |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native BF16 HF | `task-5htzbxs0qbpl70bi` | 0.8207 | 0.8693 | 0.8429 | 0.8885 | 0.4396 | 0.0045 |
| `UD-Q4_K_XL` GGUF-as-HF | `task-c9yinhi3zpcfgq0j` | 0.8189 | 0.8657 | 0.8466 | 0.8909 | 0.4312 | 0.0045 |
| `Q4_K_M` GGUF-as-HF | `task-zq7a5krwb9xwadas` | 0.7911 | 0.8489 | 0.8133 | 0.8693 | 0.4300 | 0.0045 |

Readout:

- This is the current preferred no-limit chat-eval row for checkpoint
  comparisons, until full MATH-500 is collected.
- Full MMLU-Pro confirms that the `limit=32` rows were noisy: BF16 moves from
  `0.5625` at `limit=32` to `0.4396` on the full task.
- `UD-Q4_K_XL` is nearly tied with BF16 on IFEval strict metrics and loses
  `0.0084` MMLU-Pro accuracy.
- `Q4_K_M` is close to `UD-Q4_K_XL` on MMLU-Pro, but loses more on IFEval:
  about `0.030` prompt strict and `0.020` instruction strict versus BF16.
- The MMLU-Pro number here is the lm-eval multiple-choice protocol, not the
  public generative CoT/extraction protocol reported on model cards.

Artifacts:

- `/workspace/logs/gemma4_e4b_it_bf16_ifeval_mmlu_pro_lm_eval_full_fixed`
- `/workspace/logs/gemma4_e4b_it_gguf_ud_q4_k_xl_ifeval_mmlu_pro_lm_eval_full_fixed`
- `/workspace/logs/gemma4_e4b_it_gguf_q4_k_m_ifeval_mmlu_pro_lm_eval_full_fixed`

## PPL/KL Results

PPL protocol:

- Dataset: `wikitext2-raw:test`
- Formatting: chat template applied before tokenization
- Protocol: `sliding_window`
- `max_length: 2048`
- `stride: 512`
- Token stream: 591 sliding windows

KL protocol:

- Teacher: native BF16 `google/gemma-4-E4B-it`
- Candidate: same candidate as row
- Dataset: `wikitext2-raw:test`
- Formatting: chat template applied before tokenization
- Sampling: `joined_random_windows`
- Samples: 128
- Sequence length: 512
- Token positions: 65,408
- Task ID: `task-6upwz2h6c39en453`

| Model | Config | PPL | KL mean | KL p95 | KL max |
|---|---|---:|---:|---:|---:|
| Native BF16 HF | `configs/gemma4_e4b/it_bf16_ppl_kl_chat.yaml` | 73.5019 | -3.20e-10 | 5.70e-08 | 3.86e-07 |
| `UD-Q4_K_XL` GGUF-as-HF | `configs/gemma4_e4b/it_gguf_ud_q4_k_xl_ppl_kl_chat.yaml` | 71.6248 | 0.1548 | 0.6350 | 17.0183 |
| `Q4_K_M` GGUF-as-HF | `configs/gemma4_e4b/it_gguf_q4_k_m_ppl_kl_chat.yaml` | 79.4193 | 0.2058 | 0.8819 | 16.2613 |

Readout:

- BF16-vs-BF16 KL is effectively zero, so the KL pipeline sanity check passed.
- KL ranks `UD-Q4_K_XL` better than `Q4_K_M` on this held-out sample.
- PPL should not be used alone for ranking `-it` quants: `UD-Q4_K_XL` has lower diagnostic PPL than BF16, which is not evidence that it is better than BF16.
- Keep PPL as a regression/debug metric and use downstream tasks plus KL for quality decisions.

Artifacts:

- `/workspace/logs/gemma4_e4b_it_bf16_hf_ppl_kl_chat`
- `/workspace/logs/gemma4_e4b_it_gguf_ud_q4_k_xl_hf_ppl_kl_chat`
- `/workspace/logs/gemma4_e4b_it_gguf_q4_k_m_hf_ppl_kl_chat`

## Native AWQ Materialization Smoke

Config:

- `configs/gemma4_e4b/it_bf16_awq_ud_q4_k_xl_schedule_materialized_dist_proxy_ultrafast.yaml`

Task:

- `task-y418to93eli5g5f3`

Protocol:

- Candidate: native QLIP AWQ on `google/gemma-4-E4B-it`
- Weight schedule: Unsloth `UD-Q4_K_XL` W4/W5/W6 allocation
- PLE guard: `*per_layer*`, `*layer_embed*`, `*embedding_per_layer*`
- Calibration: WikiText2 train, 8 random chat-template rows, seq_len 256
- Materialization: dense effective HF weights from live AWQ runtime, using `W_eff = W_runtime / input_scale` for modules with active AWQ input scaling
- Eval: distribution proxy ultrafast, 16 prompts, no LCP

Result:

| Metric | Value |
|---|---:|
| KL mean | 0.0928 |
| KL p95 | 0.4628 |
| EAR mean | 0.9171 |
| Top-1 agreement | 0.9340 |
| Confident flip rate | 0.0035 |
| BF16-path NLL gap | 0.0571 |

AWQ runtime diagnostics:

| Diagnostic | Value |
|---|---:|
| Candidate modules with AWQ runtime state | 507 |
| Modules with input adapters | 507 |
| Modules with input equalization scale | 258 |
| Modules with weight equalization scale | 507 |
| Modules materialized to dense effective weights | 507 |
| Input scale shape mismatches | 0 |
| Zero input scales | 0 |

Suffix counts included text, vision, and audio Linear-like modules. Text-only
calibration therefore leaves many multimodal modules without input activation
scales; this is acceptable for current text-only eval smoke, but multimodal
quality needs either multimodal calibration or explicit tower exclusion.

Artifact:

- `/workspace/logs/gemma4_e4b_it_bf16_awq_ud_q4_k_xl_schedule_materialized_dist_proxy_ultrafast`

## Unsloth Reproduction Path

Current config:

- `configs/gemma4_e4b/it_bf16_awq_ud_q4_k_xl_text_mlx_calib_materialized_dist_proxy_ultrafast.yaml`
- `configs/gemma4_e4b/it_bf16_awq_ud_q4_k_xl_text_mlx_calib_asym_materialized_dist_proxy_ultrafast.yaml`

Task:

- `task-e29rv8pns42y3f31`
- asymmetric variant: `task-54auo2pa1hl78tng`

Protocol:

- Candidate: native QLIP AWQ on `google/gemma-4-E4B-it`
- Module scope: text-only, `include_module_patterns: ["model.language_model.*"]`
- Excluded/protected: PLE-style `*per_layer*`, `*layer_embed*`, `*embedding_per_layer*`
- Calibration: `mlx-community/mlx_lm_calibration_v5` via alias `mlx_lm_calibration_v5`, `joined_chunks`, 32 chunks, seq_len 512, plain text
- Weight schedule: Unsloth `UD-Q4_K_XL` text W4/W5/W6 allocation
- Materialization: dense effective HF weights from live AWQ runtime
- Eval: distribution proxy ultrafast

Result:

| Model | KL mean | KL p95 | EAR mean | Top-1 agree | Confident flip rate | BF16-path NLL gap |
|---|---:|---:|---:|---:|---:|---:|
| Unsloth `UD-Q4_K_XL` GGUF-as-HF | 0.0235 | 0.1372 | 0.9566 | 0.9549 | 0.0000 | 0.0247 |
| AWQ text MLX symmetric | 0.1063 | 0.5326 | 0.9123 | 0.9410 | 0.0035 | 0.0706 |
| AWQ text MLX asymmetric | 0.0783 | 0.4759 | 0.9255 | 0.8958 | 0.0069 | 0.0619 |

Asymmetric readout versus symmetric:

- KL mean improves by `0.0280` absolute, about `26%` relative.
- KL p95 improves by `0.0568` absolute, about `11%` relative.
- EAR improves by `0.0132`.
- Top-1 agreement regresses by `0.0451`; confident flips double from `0.0035` to `0.0069`.

Asymmetric gap versus Unsloth `UD-Q4_K_XL`:

- KL mean is still `+0.0547` absolute, about `3.3x` the GGUF KL.
- KL p95 is still `+0.3387` absolute, about `3.5x` the GGUF p95.
- EAR is `-0.0311`.
- Top-1 agreement is `-0.0590`.

AWQ runtime diagnostics:

| Diagnostic | Value |
|---|---:|
| Candidate modules with AWQ runtime state | 258 |
| Modules with input adapters | 258 |
| Modules with input equalization scale | 258 |
| Modules with weight equalization scale | 258 |
| Modules materialized to dense effective weights | 258 |
| Input scale shape mismatches | 0 |
| Zero input scales | 0 |

Module groups:

| Group | Modules |
|---|---:|
| W4 | 171 |
| W5 | 20 |
| W6 | 67 |

Suffix counts are now text-decoder only: `q_proj`, `k_proj`, `v_proj`,
`o_proj`, `gate_proj`, `up_proj`, and `down_proj`. Vision/audio towers are no
longer selected by the text GGUF reproduction config.

Artifact:

- `/workspace/logs/gemma4_e4b_it_bf16_awq_ud_q4_k_xl_text_mlx_calib_materialized_dist_proxy_ultrafast`
- `/workspace/logs/gemma4_e4b_it_bf16_awq_ud_q4_k_xl_text_mlx_calib_asym_materialized_dist_proxy_ultrafast`

Fast follow-up configs:

- `configs/gemma4_e4b/it_bf16_awq_ud_q4_k_xl_text_mlx_calib_materialized_dist_proxy_fast.yaml`
- `configs/gemma4_e4b/it_bf16_awq_ud_q4_k_xl_text_mlx_calib_asym_materialized_dist_proxy_fast.yaml`
- `configs/gemma4_e4b/it_bf16_awq_ud_q4_k_xl_text_mlx_calib_full_asym_materialized_dist_proxy_fast.yaml`
- `configs/gemma4_e4b/it_bf16_awq_ud_q4_k_xl_text_mlx_calib_full_asym_gguf_gs_materialized_dist_proxy_fast.yaml`
- `configs/gemma4_e4b/it_bf16_llama_k_ud_q4_k_xl_text_no_imatrix_gguf_gs_dist_proxy_fast.yaml`
- `configs/gemma4_e4b/it_bf16_llama_k_ud_q4_k_xl_text_mlx_imatrix_gguf_gs_dist_proxy_fast.yaml`
- `configs/gemma4_e4b/it_gguf_ud_q4_k_xl_dist_proxy_fast.yaml`
- `configs/gemma4_e4b/it_gguf_q4_k_m_dist_proxy_fast.yaml`

Fast follow-up tasks:

- GGUF `UD-Q4_K_XL`: `task-s1w31my9d7yyimw5`
- AWQ text MLX symmetric: `task-49w2o9gdnniixk6m`
- AWQ text MLX asymmetric: `task-80dc7cqv60pe9z1i`
- AWQ text MLX asymmetric full calibration: `task-wcv0om376lgc7u7q`
- AWQ text MLX asymmetric full calibration with GGUF-like group sizes:
  `task-0oeb5yhs8u6icfs6`
- Llama-K text no imatrix with GGUF-like group sizes: `task-5g74xuf51rd2pgjk`
- Llama-K text MLX imatrix with GGUF-like group sizes: `task-bj1tsrfzrokioxyt`
- GGUF `Q4_K_M`: `task-22gw9ab0g3pahy1j`

Fast follow-up artifacts:

- `/workspace/logs/gemma4_e4b_it_gguf_ud_q4_k_xl_dist_proxy_fast`
- `/workspace/logs/gemma4_e4b_it_bf16_awq_ud_q4_k_xl_text_mlx_calib_materialized_dist_proxy_fast`
- `/workspace/logs/gemma4_e4b_it_bf16_awq_ud_q4_k_xl_text_mlx_calib_asym_materialized_dist_proxy_fast`
- `/workspace/logs/gemma4_e4b_it_bf16_awq_ud_q4_k_xl_text_mlx_calib_full_asym_materialized_dist_proxy_fast`
- `/workspace/logs/gemma4_e4b_it_bf16_awq_ud_q4_k_xl_text_mlx_calib_full_asym_gguf_gs_materialized_dist_proxy_fast`
- `/workspace/logs/gemma4_e4b_it_bf16_llama_k_ud_q4_k_xl_text_no_imatrix_gguf_gs_dist_proxy_fast`
- `/workspace/logs/gemma4_e4b_it_bf16_llama_k_ud_q4_k_xl_text_mlx_imatrix_gguf_gs_dist_proxy_fast`
- `/workspace/logs/gemma4_e4b_it_gguf_q4_k_m_dist_proxy_fast`

Fast follow-up protocol:

- Eval: distribution proxy fast
- Prompts: 64 total: ifeval/synthetic/mcq 16 each, code/general 8 each
- Slices: code, general, ifeval, mcq, synthetic
- LCP: enabled

Fast follow-up result:

| Model | KL mean | KL p95 | EAR mean | Top-1 agree | Confident flip rate | BF16-path NLL gap | LCP mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unsloth `UD-Q4_K_XL` GGUF-as-HF | 0.0299 | 0.1494 | 0.9461 | 0.9413 | 0.0010 | 0.0353 | 11.8594 |
| Unsloth `Q4_K_M` GGUF-as-HF | 0.0424 | 0.1940 | 0.9350 | 0.9242 | 0.0070 | 0.0533 | 8.3906 |
| AWQ text MLX symmetric | 0.1283 | 0.5997 | 0.8937 | 0.8934 | 0.0221 | 0.1088 | 8.2188 |
| AWQ text MLX asymmetric | 0.0904 | 0.4043 | 0.9112 | 0.8941 | 0.0164 | 0.0892 | 9.1250 |
| AWQ text MLX asymmetric full calibration | 0.0882 | 0.3882 | 0.9121 | 0.8994 | 0.0154 | 0.0877 | 8.9375 |
| AWQ text MLX asymmetric full calibration + GGUF-like group sizes | 0.0609 | 0.2896 | 0.9234 | 0.9175 | 0.0131 | 0.0549 | 10.0156 |
| Llama-K text no imatrix + GGUF-like group sizes | 0.0432 | 0.2022 | 0.9382 | 0.9346 | 0.0057 | 0.0353 | 11.0156 |
| Llama-K text MLX imatrix + GGUF-like group sizes | 0.0348 | 0.1652 | 0.9416 | 0.9333 | 0.0027 | 0.0437 | 8.8281 |

Consolidated reproduction steps:

| Step | Config / task | Scope | Calibration | Quant settings | Proxy | KL mean | KL p95 | Top-1 | Readout |
|---|---|---|---|---|---|---:|---:|---:|---|
| Target reference | `it_gguf_ud_q4_k_xl_dist_proxy_fast.yaml` / `task-s1w31my9d7yyimw5` | Unsloth GGUF-as-HF | Unsloth checkpoint | GGUF `UD-Q4_K_XL`; text tensors loaded as dequantized BF16 | fast | 0.0299 | 0.1494 | 0.9413 | Current target row for proxy matching. |
| Smaller GGUF reference | `it_gguf_q4_k_m_dist_proxy_fast.yaml` / `task-22gw9ab0g3pahy1j` | Unsloth GGUF-as-HF | Unsloth checkpoint | GGUF `Q4_K_M`; text tensors loaded as dequantized BF16 | fast | 0.0424 | 0.1940 | 0.9242 | Useful lower-size reference; worse than `UD-Q4_K_XL` by KL/top-1/LCP on this proxy. |
| Initial AWQ schedule smoke | `it_bf16_awq_ud_q4_k_xl_schedule_materialized_dist_proxy_ultrafast.yaml` / `task-y418to93eli5g5f3` | Text + vision/audio selected | WikiText2 train, 8 rows, seq_len 256 | Symmetric QLIP AWQ, W4/W5/W6 schedule, block64 | ultrafast | 0.0928 | 0.4628 | 0.9340 | Historical smoke; multimodal modules were selected from text-only calibration. |
| Text-only + MLX calibration | `it_bf16_awq_ud_q4_k_xl_text_mlx_calib_materialized_dist_proxy_fast.yaml` / `task-49w2o9gdnniixk6m` | Text decoder only | MLX calibration v5, 32 chunks, seq_len 512 | Symmetric QLIP AWQ, W4/W5/W6 schedule, block64 | fast | 0.1283 | 0.5997 | 0.8934 | Replaced WikiText2/scope with the Unsloth-style text calibration path; symmetric was weak on fast proxy. |
| Asymmetric weights | `it_bf16_awq_ud_q4_k_xl_text_mlx_calib_asym_materialized_dist_proxy_fast.yaml` / `task-80dc7cqv60pe9z1i` | Text decoder only | MLX calibration v5, 32 chunks, seq_len 512 | Asymmetric QLIP AWQ, W4/W5/W6 schedule, block64 | fast | 0.0904 | 0.4043 | 0.8941 | Big improvement over symmetric; affine quantization is closer to K-quant behavior. |
| Full available MLX calibration | `it_bf16_awq_ud_q4_k_xl_text_mlx_calib_full_asym_materialized_dist_proxy_fast.yaml` / `task-wcv0om376lgc7u7q` | Text decoder only | MLX calibration v5, all 222 available chunks, seq_len 512 | Asymmetric QLIP AWQ, W4/W5/W6 schedule, block64, `n_grid=20`, cache4 | fast | 0.0882 | 0.3882 | 0.8994 | Larger calibration helped only slightly; calibration volume is not the main remaining gap. |
| GGUF-like scale group sizes | `it_bf16_awq_ud_q4_k_xl_text_mlx_calib_full_asym_gguf_gs_materialized_dist_proxy_fast.yaml` / `task-0oeb5yhs8u6icfs6` | Text decoder only | MLX calibration v5, all 222 available chunks, seq_len 512 | Asymmetric QLIP AWQ, W4/W5 block32, W6 block16 | fast | 0.0609 | 0.2896 | 0.9175 | Largest improvement so far; group size closed roughly half the KL gap to GGUF. |
| Llama-K no imatrix | `it_bf16_llama_k_ud_q4_k_xl_text_no_imatrix_gguf_gs_dist_proxy_fast.yaml` / `task-5g74xuf51rd2pgjk` | Text decoder only | None | Materialized HF-native K-like qkx3 affine quantizer, W4/W5 block32, W6 block16, scale/min quantized per 256 superblock | fast | 0.0432 | 0.2022 | 0.9346 | K-like quant math is a much larger win than AWQ equalization in this proxy. |
| Llama-K MLX imatrix | `it_bf16_llama_k_ud_q4_k_xl_text_mlx_imatrix_gguf_gs_dist_proxy_fast.yaml` / `task-bj1tsrfzrokioxyt` | Text decoder only | MLX calibration v5, all 222 available chunks, seq_len 512 | Same K-like quantizer, with per-input activation-square imatrix and llama-style `importance * sqrt(sigma2 + w^2)` weighting | fast | 0.0348 | 0.1652 | 0.9333 | Imatrix closes most of the remaining KL/p95 gap to GGUF, but LCP and BF16-path NLL regress. |
| Discarded no-op row | first `calib512` config / `task-r1j88iofc9xm8uwx` | Text decoder only | Requested 512 chunks, dataset had 222 | AWQ never switched into quantized phase | fast | 0.0000 | 0.0000 | 1.0000 | Invalid BF16-like row; fixed by using actual loaded batch count for calibration iterations. |

`Q4_K_M` readout versus `UD-Q4_K_XL`:

- KL mean is worse by `+0.0125` absolute, about `1.42x` the `UD-Q4_K_XL` KL.
- KL p95 is worse by `+0.0446` absolute, about `1.30x`.
- EAR is `-0.0111`; top-1 agreement is `-0.0171`.
- Confident flip rate is `+0.0060`; BF16-path NLL gap is `+0.0180`.
- LCP is `-3.4688` tokens, so the smaller K_M checkpoint is materially worse on
  greedy-path agreement in this prompt set.

Fast asymmetric readout versus symmetric:

- KL mean improves by `0.0379` absolute, about `30%` relative.
- KL p95 improves by `0.1954` absolute, about `33%` relative.
- EAR improves by `0.0175`.
- Top-1 agreement is effectively tied, with asymmetric ahead by `0.0007`.
- Confident flip rate improves by `0.0057`.
- BF16-path NLL gap improves by `0.0196`.
- LCP improves by `0.9063` tokens.

Fast asymmetric gap versus Unsloth `UD-Q4_K_XL`:

- KL mean is still `+0.0604` absolute, about `3.0x` the GGUF KL.
- KL p95 is still `+0.2549` absolute, about `2.7x` the GGUF p95.
- EAR is `-0.0349`.
- Top-1 agreement is `-0.0473`.
- Confident flip rate is `+0.0154`.
- BF16-path NLL gap is `+0.0539`.
- LCP is `-2.7344` tokens.

Full-calibration asymmetric readout versus the 32-chunk asymmetric row:

- Calibration increased from 32 requested chunks to all 222 available chunks
  from `mlx-community/mlx_lm_calibration_v5`.
- AWQ grid search increased from `n_grid=10`, `max_cached_batches=1` to
  `n_grid=20`, `max_cached_batches=4`.
- KL mean improves only by `0.0022` absolute, about `2.4%` relative.
- KL p95 improves by `0.0161` absolute, about `4.0%` relative.
- Top-1 agreement improves by `0.0054`; confident flip rate improves by
  `0.0010`.
- LCP regresses by `0.1875`, which is small relative to prompt-set noise.

Full-calibration asymmetric gap versus Unsloth `UD-Q4_K_XL`:

- KL mean is still `+0.0582` absolute, about `2.9x` the GGUF KL.
- KL p95 is still `+0.2389` absolute, about `2.6x` the GGUF p95.
- EAR is `-0.0340`.
- Top-1 agreement is `-0.0419`.
- Confident flip rate is `+0.0144`.
- BF16-path NLL gap is `+0.0524`.
- LCP is `-2.9219` tokens.

GGUF-like group-size readout versus full-calibration block64:

- Current block64 QLIP AWQ used `block_size=64` for W4, W5, and W6 groups.
- The GGUF-like group-size ablation uses W4/W5 block32 and W6 block16. This
  matches the K-quant scale sub-block sizes, not the full GGUF K-quant lattice.
- KL mean improves by `0.0272` absolute, about `31%` relative.
- KL p95 improves by `0.0986` absolute, about `25%` relative.
- EAR improves by `0.0113`.
- Top-1 agreement improves by `0.0181`.
- Confident flip rate improves by `0.0023`.
- BF16-path NLL gap improves by `0.0328`.
- LCP improves by `1.0781` tokens.

GGUF-like group-size gap versus Unsloth `UD-Q4_K_XL`:

- KL mean is now `+0.0310` absolute, about `2.0x` the GGUF KL.
- KL p95 is now `+0.1403` absolute, about `1.9x` the GGUF p95.
- EAR is `-0.0227`.
- Top-1 agreement is `-0.0238`.
- Confident flip rate is `+0.0121`.
- BF16-path NLL gap is `+0.0196`.
- LCP is `-1.8438` tokens.

Llama-K no-imatrix readout versus AWQ GGUF-like group sizes:

- This replaces QLIP AWQ fake-quant math with a materialized HF-native
  K-like quantizer: qkx3-style affine block fitting, W4/W5 block32, W6
  block16, and 6-bit scale/min quantization inside 256-weight superblocks.
- KL mean improves by `0.0177` absolute versus the best AWQ row, about `29%`
  relative.
- KL p95 improves by `0.0874` absolute, about `30%` relative.
- Top-1 agreement improves by `0.0171`; confident flip rate improves by
  `0.0074`.
- BF16-path NLL gap matches the GGUF reference row at `0.0353`, while LCP is
  still `0.8438` tokens below GGUF.

Llama-K imatrix readout versus no-imatrix:

- Imatrix collection uses the same MLX calibration v5 data as the AWQ full
  calibration runs, all 222 available chunks at seq_len 512.
- The imatrix path weights qkx3 fitting by per-input activation square means
  and llama-style `sqrt(sigma2 + w^2)` magnitude shaping.
- KL mean improves by `0.0084` absolute, about `19%` relative.
- KL p95 improves by `0.0370` absolute, about `18%` relative.
- EAR improves by `0.0034`; confident flip rate improves by `0.0030`.
- Top-1 agreement is effectively flat but slightly lower (`-0.0013`).
- BF16-path NLL gap regresses by `0.0084`; LCP regresses by `2.1875` tokens.

Llama-K imatrix gap versus Unsloth `UD-Q4_K_XL`:

- KL mean is now only `+0.0049` absolute, about `1.16x` the GGUF KL.
- KL p95 is now `+0.0158` absolute, about `1.11x` the GGUF p95.
- EAR is `-0.0045`.
- Top-1 agreement is `-0.0080`.
- Confident flip rate is `+0.0017`.
- BF16-path NLL gap is `+0.0084`.
- LCP is `-3.0313` tokens, so the greedy-path metric does not agree with KL
  on this ablation.

Discarded row:

- `task-r1j88iofc9xm8uwx` used the first `calib512` config before the
  calibration-iteration fix. The dataset produced only 222 chunks while QLIP
  AWQ expected 512 iterations, so AWQ did not switch into quantization phase
  and the resulting KL was BF16-like zero. Do not use this row.

The fast prompt set removes the main ambiguity from the ultrafast result:
asymmetric QLIP AWQ is the better QLIP approximation to the Unsloth schedule,
but K-like quant math is the larger lever. Larger AWQ calibration gives only a
small additional improvement, GGUF-like group sizes give a large improvement,
and replacing QLIP block fake-quant math with K-like qkx3 fitting closes most
of the KL gap. Imatrix then closes most of the remaining KL/p95 gap, but does
not improve every proxy metric.

This is still not a bit-exact GGUF reproduction. The Llama-K path materializes
dequantized dense HF weights and does not write GGUF packed tensors. It also
keeps the quality-oriented asymmetric W4/W5/W6 schedule rather than forcing
exact GGUF Q6 signed math everywhere.

## Useful Configs

Collected-result configs:

- `configs/gemma4_e4b/it_bf16_ppl_kl_chat.yaml`
- `configs/gemma4_e4b/it_gguf_ud_q4_k_xl_ppl_kl_chat.yaml`
- `configs/gemma4_e4b/it_gguf_q4_k_m_ppl_kl_chat.yaml`
- `configs/gemma4_e4b/it_bf16_instruction_reasoning_lm_eval_limit32.yaml`
- `configs/gemma4_e4b/it_gguf_ud_q4_k_xl_instruction_reasoning_lm_eval_limit32.yaml`
- `configs/gemma4_e4b/it_gguf_q4_k_m_instruction_reasoning_lm_eval_limit32.yaml`
- `configs/gemma4_e4b/it_bf16_instruction_reasoning_lm_eval_limit32_fixed.yaml`
- `configs/gemma4_e4b/it_gguf_ud_q4_k_xl_instruction_reasoning_lm_eval_limit32_fixed.yaml`
- `configs/gemma4_e4b/it_gguf_q4_k_m_instruction_reasoning_lm_eval_limit32_fixed.yaml`
- `configs/gemma4_e4b/it_bf16_ifeval_mmlu_pro_lm_eval_full_fixed.yaml`
- `configs/gemma4_e4b/it_gguf_ud_q4_k_xl_ifeval_mmlu_pro_lm_eval_full_fixed.yaml`
- `configs/gemma4_e4b/it_gguf_q4_k_m_ifeval_mmlu_pro_lm_eval_full_fixed.yaml`
- `configs/gemma4_e4b/it_bf16_dist_proxy_fast.yaml`
- `configs/gemma4_e4b/it_bf16_dist_proxy_standard.yaml`
- `configs/gemma4_e4b/it_bf16_dist_proxy_ultrafast.yaml`
- `configs/gemma4_e4b/it_gguf_ud_q4_k_xl_dist_proxy_fast.yaml`
- `configs/gemma4_e4b/it_gguf_ud_q4_k_xl_dist_proxy_standard.yaml`
- `configs/gemma4_e4b/it_gguf_ud_q4_k_xl_dist_proxy_ultrafast.yaml`
- `configs/gemma4_e4b/it_gguf_q4_k_m_dist_proxy_fast.yaml`
- `configs/gemma4_e4b/it_gguf_q4_k_m_dist_proxy_standard.yaml`
- `configs/gemma4_e4b/it_gguf_q4_k_m_dist_proxy_ultrafast.yaml`
- `configs/gemma4_e4b/it_bf16_llama_k_ud_q4_k_xl_text_no_imatrix_gguf_gs_dist_proxy_fast.yaml`
- `configs/gemma4_e4b/it_bf16_llama_k_ud_q4_k_xl_text_mlx_imatrix_gguf_gs_dist_proxy_fast.yaml`

Smoke and next-run configs:

- `configs/gemma4_e4b/it_bf16_inspect_modules.yaml`
- `configs/gemma4_e4b/it_bf16_kl_smoke.yaml`
- `configs/gemma4_e4b/it_bf16_qlip_w4_kl_smoke.yaml`
- `configs/gemma4_e4b/it_bf16_awq_ud_q4_k_xl_schedule_dist_proxy_ultrafast.yaml`
- `configs/gemma4_e4b/it_bf16_awq_ud_q4_k_xl_schedule_materialized_dist_proxy_ultrafast.yaml`
- `configs/gemma4_e4b/it_bf16_awq_ud_q4_k_xl_text_mlx_calib_full_asym_materialized_dist_proxy_fast.yaml`
- `configs/gemma4_e4b/it_bf16_awq_ud_q4_k_xl_text_mlx_calib_full_asym_gguf_gs_materialized_dist_proxy_fast.yaml`
- `configs/gemma4_e4b/it_bf16_awq_ud_q4_k_xl_text_mlx_calib_materialized_dist_proxy_fast.yaml`
- `configs/gemma4_e4b/it_bf16_awq_ud_q4_k_xl_text_mlx_calib_materialized_dist_proxy_ultrafast.yaml`
- `configs/gemma4_e4b/it_bf16_awq_ud_q4_k_xl_text_mlx_calib_asym_materialized_dist_proxy_fast.yaml`
- `configs/gemma4_e4b/it_bf16_awq_ud_q4_k_xl_text_mlx_calib_asym_materialized_dist_proxy_ultrafast.yaml`
- `configs/gemma4_e4b/it_bf16_lm_eval_smoke.yaml`
- `configs/gemma4_e4b/it_bf16_rtn_w4_lm_eval_smoke.yaml`
- `configs/gemma4_e4b/it_bf16_sparsegpt_2_4_qlip_w4_kl_smoke.yaml`
- `configs/gemma4_e4b/base_bf16_wiki_ppl.yaml`

GGUF runner scripts:

- `scripts/run_gemma4_gguf_hf_lm_eval.sh`
- `scripts/run_gemma4_gguf_eval.sh`

## Next Baselines To Collect

1. Native QLIP W4 dense with PLE guard: full six-task `lm_eval` plus the same KL protocol.
2. Native RTN/QLIP W4 smoke promoted to full row if module protection is confirmed.
3. SparseGPT 2:4 + QLIP W4 only after dense W4 quality is sane.
4. Optional llama.cpp runtime diagnostics once HF-equalized quality rows are stable.

## Reporting Rules

- Always include chat-template settings for `-it` rows.
- Always include external revision for GGUF rows.
- Split thinking by task: IFEval with `enable_thinking=false`; reasoning rows
  with `enable_thinking=true` only when documented in the config.
- Treat PPL on `-it` as diagnostic unless the prompt template and protocol are documented.
- Use KL on held-out data separate from quantization/pruning calibration.
- Do not report GGUF Q4 and native QLIP W4 as the same quantization baseline.
- Discard rows where PLE matching/protection did not happen.
