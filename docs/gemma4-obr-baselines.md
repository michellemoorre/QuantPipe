# Gemma4 E4B OBR Baselines

This note tracks the compact baseline set for the Gemma4 E4B IT compression
experiments. All rows below use the standard distribution proxy unless noted.

## Current Readout

The wide attention run is OBR + QEP followed by GPTQ + QEP:

- OBR step: `obr_alpha=0.5`, `qep_alpha=0.5`, 4:8, W4, group size 64.
- OBR target: all `self_attn.o_proj` layers plus q4-safe `self_attn.q_proj`
  layers; q5-sensitive `q_proj` layers `[1, 8, 19, 22, 23]` stay out of OBR.
- GPTQ step: remaining modules use GPTQ + QEP `alpha=0.5`, same q5->q4,
  keep-q6, group-size-64 allocation.

## Standard Proxy Baselines

| Run | Task / config | OBR modules | GPTQ modules | KL mean | KL p95 | EAR | Top-1 | Flip | NLL gap | LCP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 teacher self-check | `gemma4_e4b_it_bf16_dist_proxy_standard` | 0 | 0 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 50.45 |
| GGUF `UD-Q4_K_XL` target | `it_gguf_ud_q4_k_xl_dist_proxy_standard.yaml` | 0 | 0 | 0.0322 | 0.1555 | 0.9440 | 0.9392 | 0.0038 | 0.0331 | 15.41 |
| GGUF `Q4_K_M` reference | `it_gguf_q4_k_m_dist_proxy_standard.yaml` | 0 | 0 | 0.0430 | 0.2026 | 0.9356 | 0.9273 | 0.0079 | 0.0463 | 12.30 |
| GPTQ + QEP q5->q4 gs64 | `it_bf16_gptq_qep_ud_q4_k_xl_q5_to_q4_text_bartowski_v5_calib141x5120_gs64_dist_proxy_standard.yaml` | 0 | 260 | 0.0519 | 0.2527 | 0.9293 | 0.9216 | 0.0083 | 0.0534 | 12.32 |
| OBR L0-3 attention + GPTQ/QEP | `it_bf16_obr_qep_q4_attention_l0_3_gptq_qep_q5_to_q4_gs64_dist_proxy_standard.yaml` | 7 | 253 | 0.0527 | 0.2494 | 0.9287 | 0.9211 | 0.0100 | 0.0555 | 11.83 |
| OBR q-safe attention wide + GPTQ/QEP | `task-h96afpkxcj0l51wu` / checkpoint config | 79 | 181 | 0.1685 | 0.7800 | 0.8750 | 0.8687 | 0.0385 | 0.1642 | 8.43 |

## Full Downstream Baselines

These rows use the fixed full `ifeval` + `leaderboard_mmlu_pro` protocol from
`docs/gemma4-eval-baselines.md`.

| Run | Task | IFEval prompt strict | IFEval inst strict | IFEval prompt loose | IFEval inst loose | MMLU-Pro acc |
|---|---|---:|---:|---:|---:|---:|
| BF16 | `task-5htzbxs0qbpl70bi` | 0.8207 | 0.8693 | 0.8429 | 0.8885 | 0.4396 |
| GGUF `UD-Q4_K_XL` | `task-c9yinhi3zpcfgq0j` | 0.8189 | 0.8657 | 0.8466 | 0.8909 | 0.4312 |
| GGUF `Q4_K_M` | `task-zq7a5krwb9xwadas` | 0.7911 | 0.8489 | 0.8133 | 0.8693 | 0.4300 |
| OBR q-safe attention wide + GPTQ/QEP | `task-h4bviokjw6h3kovs` | 0.8059 | 0.8645 | 0.8299 | 0.8825 | 0.4107 |

The proxy regression is much larger than the downstream IFEval regression. The
wide OBR checkpoint is below `UD-Q4_K_XL` by 1.30 prompt-strict points and only
0.12 inst-strict points on IFEval, while it is above `Q4_K_M` on all IFEval
columns. The sharper downstream hit is MMLU-Pro: `0.4107`, which is 2.05 points
below `UD-Q4_K_XL`, 1.93 points below `Q4_K_M`, and 2.89 points below BF16.

## OBR Scope

The small L0-3 attention probe was nearly neutral versus the GPTQ + QEP gs64
baseline. The wide run is not a small perturbation: it replaces 79 GPTQ modules
with OBR modules. That is about 30% of the 260 GPTQ modules in the baseline.

The wide run changes:

- all 42 `self_attn.o_proj` modules;
- 37 `self_attn.q_proj` modules;
- excluded q5-sensitive `q_proj`: layers `1, 8, 19, 22, 23`.

This suggests the regression is not just a single bad domain in the proxy. KL
increases across code, general, IFEval, MCQ, and synthetic slices.

## GPTQ Calibration Size

The GPTQ configs request `n_samples=141` and `seq_len=5120`, which would be
`721,920` calibration tokens if all samples were available. With the current
Bartowski v5 plain-text dump and `sample_mode=joined_chunks`, the loader yields
only 82 full chunks:

- actual samples: `82`;
- actual tokens: `82 * 5120 = 419,840`;
- requested tokens: `141 * 5120 = 721,920`;
- shortfall: `59` chunks, or `302,080` tokens;
- actual/requested coverage: about `58.2%`.

This matters for naming and reproducibility: `calib141x5120` is the requested
shape, but the effective GPTQ Hessian calibration is `82x5120`.

It is probably not the main explanation for the wide OBR failure. The GPTQ + QEP
gs64 baseline and both OBR hybrid runs use the same effective 82 chunks. The
small OBR L0-3 run stays close to GPTQ, while the wide OBR attention run
collapses. That points first to OBR scope or OBR update semantics on attention
layers, not simply GPTQ calibration volume.

## Checkpoints And Bench Tasks

Current wide OBR checkpoint:

`/workspace/logs/gemma4_e4b_it_bf16_obr_qep_q4_attention_qsafe_gptq_qep_q5_to_q4_gs64_checkpoint_dist_proxy_standard/steps/save_checkpoint/model_state_dict.pt`

Checkpoint size: `17G`.

Downstream bench config:

`configs/gemma4_e4b/it_bf16_obr_qep_q4_attention_qsafe_checkpoint_ifeval_mmlu_pro_lm_eval_full_fixed.yaml`
