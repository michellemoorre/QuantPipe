# Gemma 4 E4B Eval Baseline Notes

## Current Eval Position

Use two baseline tracks:

- Native HF/QLIP: research path for BF16 teacher, W4 weights with activations/KV left unquantized, KL divergence, and downstream task checks.
- GGUF/llama.cpp: community runtime path for Unsloth GGUF files such as `Q4_K_M` and `UD-Q4_K_XL`.

Do not compare native QLIP W4 and GGUF Q4 as if they are the same quantizer. Report model id, runtime, quant file/config, revision, and chat-template settings for every row.

## Community Signals

- Unsloth's Gemma 4 guide describes E4B as dense + PLE with 128K context, recommends default generation settings `temperature=1.0`, `top_p=0.95`, `top_k=64`, and disables thinking in llama-server via `--chat-template-kwargs '{"enable_thinking":false}'`.
- Hugging Face's Gemma 4 blog says the built-in chat template should be used to avoid subtle prompt-formatting mistakes.
- Unsloth's Dynamic 2.0 GGUF notes argue that KL divergence should be a primary quantization-error metric because PPL can hide answer flips.
- llama.cpp issue `#22407` reports E4B base PPL degrading sharply at Q4/Q3, while E2B degrades much more gradually.
- The MLX community discussion for Gemma 4 4-bit models linked garbage output to quantizing PLE layers; treat PLE exclusion as mandatory until a controlled ablation proves otherwise.

References:
- <https://unsloth.ai/docs/models/gemma-4>
- <https://unsloth.ai/docs/basics/unsloth-dynamic-2.0-ggufs>
- <https://github.com/ggml-org/llama.cpp/issues/22407>
- <https://huggingface.co/blog/gemma4>
- <https://huggingface.co/mlx-community/gemma-4-e2b-4bit/discussions/1>
- <https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF>

## In-Repo Baseline Context

Existing confirmed baselines are Llama-focused, not Gemma:

| Family | Best relevant row | Signal |
|---|---|---|
| Llama-2-7B quant-only | RTN W4 block64 PPL `5.751` vs fp16 `5.496` | Block64 W4 can stay close to dense. |
| Llama-2-7B sparse+quant | Wanda 4:8 + W4 block64 PPL `8.416` | Strongest confirmed 4:8 + W4 row. |
| Llama-3.2-3B quant-only | Dense W4 PPL `8.2896` vs fp16 `7.7678` | Dense W4 remained healthy. |
| Llama-3.2-3B sparse+quant | SparseGPT 2:4 + W4 PPL `17.9869` | Usable pruning reference, but much weaker than dense W4. |
| Llama-2-7B OBR checkpoint eval | `w4a16kv16` 4:8 reference configs | Checkpoint-only reference, not a Gemma path. |

## First Gemma Rows To Collect

1. `it_bf16_inspect_modules`: verify exact PLE module names/classes.
2. `it_bf16_kl_smoke`: BF16 teacher-vs-BF16 candidate sanity; KL should be near zero.
3. `it_bf16_qlip_w4_kl_smoke`: native W4 with PLE guard.
4. `it_bf16_lm_eval_smoke`: downstream task smoke.
5. GGUF `Q4_K_M`, `UD-Q4_K_XL` converted to HF checkpoints through
   `scripts/convert_gemma4_gguf_to_hf_checkpoint.py`, then evaluated with the
   same `lm_eval` HF path as native checkpoints.
6. GGUF runtime-only diagnostics through `scripts/run_gemma4_gguf_eval.sh`.
7. `it_bf16_sparsegpt_2_4_qlip_w4_kl_smoke` only after dense W4 is sane.

## Collected GGUF-As-HF Rows

GGUF files were dequantized to BF16 torch checkpoints and evaluated through the
same in-process HF `lm_eval` path as native checkpoints. This keeps chat-template
formatting, Gemma4 PLE forward, and loglikelihood scoring in one protocol. The
native BF16 row below uses the same task set and formatting settings.

Common settings:

- HF id: `google/gemma-4-E4B-it`
- GGUF repo/revision: `unsloth/gemma-4-E4B-it-GGUF` at `653803f092503c04a65164346f3208a36e707693`
- Eval: 0-shot, `apply_chat_template: true`, `enable_thinking: false`, `batch_size: auto`, `max_batch_size: 16`, no limit
- Conversion: 666 text tensors loaded; 54 GGUF materialized shared-KV tensors skipped because HF Gemma4 reuses KV for the final shared layers; `rope_freqs.weight` skipped because HF reconstructs rotary buffers from config

| Converted GGUF | Task ID | HellaSwag acc_norm | ARC-E acc_norm | ARC-C acc_norm | PIQA acc_norm | WinoGrande acc | BoolQ acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native BF16 HF | `task-7lshlze62afe1tmv` | 0.3491 | 0.3413 | 0.2440 | 0.5778 | 0.4886 | 0.6927 |
| `UD-Q4_K_XL` | `task-wn8qo7g8izzg75mh` | 0.3440 | 0.3295 | 0.2406 | 0.5789 | 0.4893 | 0.6584 |
| `Q4_K_M` | `task-cal3m9vrlgmowb13` | 0.3463 | 0.3300 | 0.2423 | 0.5724 | 0.4767 | 0.6820 |

Artifact roots:

- `/workspace/logs/gemma4_e4b_it_gguf_ud_q4_k_xl_hf_lm_eval_full_0shot`
- `/workspace/logs/gemma4_e4b_it_gguf_q4_k_m_hf_lm_eval_full_0shot`
- `/workspace/logs/gemma4_e4b_it_bf16_hf_lm_eval_full_0shot`
- `/workspace/misc/gemma4_gguf_hf/unsloth__gemma-4-E4B-it-GGUF/653803f092503c04a65164346f3208a36e707693/`

## Collected PPL/KL Rows

These rows use the same HF forward path as the converted-GGUF `lm_eval` rows.
PPL is full WikiText2-raw test with `sliding_window` `max_length=2048`,
`stride=512`, and chat-template formatting applied before tokenization. KL is
BF16 teacher vs candidate on 128 random joined windows of length 512 from the
same chat-template-formatted WikiText2-raw test stream.

Common settings:

- HF id: `google/gemma-4-E4B-it`
- Chat template: `content_format: multimodal_text`, `enable_thinking: false`, `add_generation_prompt: false`
- PPL token stream: 591 sliding windows
- KL token positions: 65,408
- Task ID: `task-6upwz2h6c39en453`

| Model | Config | PPL | KL mean | KL p95 | KL max |
|---|---|---:|---:|---:|---:|
| Native BF16 HF | `configs/gemma4_e4b/it_bf16_ppl_kl_chat.yaml` | 73.5019 | -3.20e-10 | 5.70e-08 | 3.86e-07 |
| `UD-Q4_K_XL` GGUF-as-HF | `configs/gemma4_e4b/it_gguf_ud_q4_k_xl_ppl_kl_chat.yaml` | 71.6248 | 0.1548 | 0.6350 | 17.0183 |
| `Q4_K_M` GGUF-as-HF | `configs/gemma4_e4b/it_gguf_q4_k_m_ppl_kl_chat.yaml` | 79.4193 | 0.2058 | 0.8819 | 16.2613 |

Artifact roots:

- `/workspace/logs/gemma4_e4b_it_bf16_hf_ppl_kl_chat`
- `/workspace/logs/gemma4_e4b_it_gguf_ud_q4_k_xl_hf_ppl_kl_chat`
- `/workspace/logs/gemma4_e4b_it_gguf_q4_k_m_hf_ppl_kl_chat`

## Reporting Rules

- KL rows must use a held-out dataset separate from quantization/pruning calibration.
- PPL on `-it` is diagnostic-only unless the inputs are chat-template formatted and the protocol is explicitly documented.
- `lm_eval` rows for `-it` should set `apply_chat_template: true`; if the installed harness does not support it, upgrade the harness instead of silently running base-style prompts.
- Include `enable_thinking=false` for chat-template runs unless the experiment is explicitly about thinking behavior.
- Fail or discard runs where PLE matching did not happen; update patterns from `inspect_modules/modules.json` first. Use precise patterns such as `*per_layer*`; avoid broad `*ple*` because it can match unrelated names like `subsample`.
- Pin external GGUF revisions because Unsloth updates Gemma 4 chat-template files.
