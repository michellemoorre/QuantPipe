# OBR Standalone

This directory is the current standalone package scaffold for the OBR model
compression path. It is intentionally small and still lives inside the parent
OBR repository while the math and runtime pieces are being migrated out of
SpinQuant.

The near-term goal is a releaseable Python package shape without introducing
`pyproject.toml`, `uv`, or separate dependency management yet.

## Current Scope

Supported now:

- Llama-family causal LM models.
- No-rotate compression path.
- Existing-rotation inference path is kept in the config shape, but the
  standalone `model_runner` still rejects `rotation.enabled=true`.
- W4A16KV16, `w_groupsize=64`, `w_clip`.
- Structured sparsity with `prune_n=4`, `prune_m=8`.
- `quant_fit_mode=post_prune_comp`.
- `split_mode=retained`.
- `gptq_quant_mode=full`.
- `prune_score=wanda`.
- YAML configs through PyYAML.
- Standalone WikiText2 PPL evaluation.
- qmodel state-dict save/load for compressed models.

Still intentionally out of scope for this scaffold:

- Training rotations.
- Gemma/Qwen adapters.
- Separate packaging and dependency metadata.
- Installing this package into an environment.

## Layout

```text
obr_standalone/
  README.md
  configs/
    llama2_7b_no_rotate_qep_4x8_g64.yaml
    llama2_7b_no_rotate_qep_pcg_hvp_jacobi24_4x8_g64.yaml
  src/obr_standalone/
    bench_one_block.py
    checkpoints.py
    config.py
    data.py
    eval.py
    layer_runner.py
    models.py
    model_runner.py
    obr_math.py
    obr.py
    quantization.py
    runtime.py
    run_spinquant.py
    backends/
      exact_quantopt.py
      pcg_hvp.py
      pcg_hvp_strict.py
  tests/
```

## Backends

`exact_quantopt`

- Standalone exact-safe non-PCG backend.
- Migrated math from the old quantopt path.
- Uses the local standalone quantizer and local no-sync GPTQ helpers.
- Current default config:
  `configs/llama2_7b_no_rotate_qep_4x8_g64.yaml`.

`pcg_hvp`

- Bridge to the current buffered masked-HVP PCG implementation under
  `SpinQuant/research/obr_fast/pcg_hvp_buffered_quantopt_v2.py`.
- Uses `row_batch_size=4096`, `pcg_iters=24`,
  `pcg_preconditioner=jacobi` in the current PCG config.
- Current config:
  `configs/llama2_7b_no_rotate_qep_pcg_hvp_jacobi24_4x8_g64.yaml`.

`pcg_hvp_strict`

- Bridge to the stricter RHS variant in the same research module.
- Kept as a separate backend file so variants stay simple and explicit.

## Environment

Run commands from the repository root:

```bash
cd /workspace/obr
export PYTHONPATH=obr_standalone/src
```

The parent repo environment is still required. In particular, the standalone
package currently relies on:

- the parent `requirements.txt`;
- Hugging Face cache and token setup used by SpinQuant;
- local SpinQuant model code for Llama modeling;
- some PCG backend code still under `SpinQuant/research/obr_fast`.

In TheStage, use the existing long-lived OBR container and keep generated
artifacts under `/workspace/obr/runs` or `/workspace/obr/checkpoints`.

## Configs

The YAML config is split into these sections:

- `model`: model family, HF model id, dtype, max sequence length.
- `rotation`: inference-time rotation settings. Training rotations must stay
  disabled.
- `calibration`: dataset, sample count, sequence length, seed.
- `compression`: quantization, sparsity, OBR/QEP, pruning, and profiling knobs.
- `backend`: backend name and backend-specific solver parameters.
- `evaluation`: PPL/qmodel options.
- `runtime`: default run/checkpoint roots.

To disable QEP, set:

```yaml
compression:
  qep_alpha: 0.0
```

The historical fast PCG table row used QEP disabled.

## Local Smoke Commands

Run unit tests:

```bash
PYTHONPATH=obr_standalone/src python -m pytest obr_standalone/tests
```

One-block exactness check:

```bash
PYTHONPATH=obr_standalone/src python -m obr_standalone.bench_one_block \
  obr_standalone/configs/llama2_7b_no_rotate_qep_4x8_g64.yaml \
  --nsamples 2 \
  --compare-samples 2 \
  --only-modules self_attn.o_proj \
  --require-exact-match \
  --profile-stdout
```

Layer-0 model smoke with tiny PPL and qmodel save:

```bash
PYTHONPATH=obr_standalone/src python -m obr_standalone.model_runner \
  obr_standalone/configs/llama2_7b_no_rotate_qep_4x8_g64.yaml \
  --max-layers 1 \
  --nsamples 2 \
  --compare-samples 2 \
  --ppl-max-samples 1 \
  --save-qmodel-path /workspace/obr/checkpoints/obr_standalone_smoke/qmodel.pt \
  --output-json /workspace/obr/runs/obr_standalone_smoke/model_runner_layer0.json \
  --profile-stdout
```

PPL eval from a saved qmodel:

```bash
PYTHONPATH=obr_standalone/src python -m obr_standalone.model_runner \
  obr_standalone/configs/llama2_7b_no_rotate_qep_4x8_g64.yaml \
  --load-qmodel-path /workspace/obr/checkpoints/obr_standalone_smoke/qmodel.pt \
  --ppl-max-samples 1 \
  --output-json /workspace/obr/runs/obr_standalone_smoke/qmodel_eval.json
```

Full standalone PPL run:

```bash
PYTHONPATH=obr_standalone/src python -m obr_standalone.model_runner \
  obr_standalone/configs/llama2_7b_no_rotate_qep_4x8_g64.yaml \
  --profile-stdout \
  --output-json /workspace/obr/runs/obr_standalone/full_ppl_exact_quantopt_qep_4x8_g64.json
```

Fast PCG standalone PPL run:

```bash
PYTHONPATH=obr_standalone/src python -m obr_standalone.model_runner \
  obr_standalone/configs/llama2_7b_no_rotate_qep_pcg_hvp_jacobi24_4x8_g64.yaml \
  --profile-stdout \
  --output-json /workspace/obr/runs/obr_standalone/full_ppl_pcg_hvp_jacobi24_qep_4x8_g64.json
```

The standalone runner prints these stable markers:

- `OBR_STANDALONE_ONE_BLOCK`
- `OBR_STANDALONE_LAYER`
- `OBR_STANDALONE_PPL`
- `OBR_STANDALONE_MODEL`
- `OBR_STANDALONE_SAVE_QMODEL`
- `OBR_STANDALONE_LOAD_QMODEL`

## TheStage Commands

For long runs, prefer TheStage. If code changes are already committed, use
`--skip-autocommit`:

```bash
thestage project run -cid container-8u1vgu6wx2hfj4lu -sa -nl \
  -t "OBR standalone exact QEP full PPL" \
  "PYTHONPATH=obr_standalone/src python -m obr_standalone.model_runner obr_standalone/configs/llama2_7b_no_rotate_qep_4x8_g64.yaml --profile-stdout --output-json /workspace/obr/runs/obr_standalone/full_ppl_exact_quantopt_qep_4x8_g64.json"
```

When the worktree has unrelated local artifacts, scope autocommit with
`--files-add` if a run needs fresh README/config/code changes.

## Legacy Bridge And Reference Runs

`obr_standalone.run_spinquant` builds a SpinQuant `main.py` argv from the YAML
config and monkeypatches `OBR_Wrapper.optimal_brain_restoration` with the
selected standalone backend. It is useful while the package is not fully
detached:

```bash
PYTHONPATH=obr_standalone/src python -m obr_standalone.run_spinquant \
  obr_standalone/configs/llama2_7b_no_rotate_qep_4x8_g64.yaml \
  --dry-run
```

For the historical fast PCG no-QEP row with PPL plus six-task `lm_eval`, use
the old wrapper directly. This is still the source of truth for that table row:

```bash
RUN_ROOT=/workspace/obr/runs/fast_obr_lm_eval \
RUN_NAME=full_lm_eval_fast_obr_buffered_jacobi24_4to8_gs64_noqep_rerun \
bash scripts/run_spinquant_fast_obr_lm_eval.sh
```

That wrapper defaults to:

- `backend=pcg_hvp_buffered`
- `row_batch_size=4096`
- `pcg_iters=24`
- `pcg_preconditioner=jacobi`
- `qep_alpha=0.0`
- `quant_fit_mode=post_prune_comp`
- `ppl_eval=1`
- `lm_eval=1`

The legacy wrapper prints `OBR_PROFILE`, `wikitext perplexity using wanda
codebase`, and `Task Name:` lines.

## Current Validation Snapshot

These are recent checkpoints of the current state, not final baselines:

| Run | Task | Result |
| --- | --- | --- |
| Unit tests | `task-mcn2ulngjihfhy9h` | 12 passed |
| Standalone layer-0 tiny PPL smoke | `task-l2bwic9gtak5f1gk` | `ppl=3.916525` |
| Standalone exact QEP full PPL | `task-n7rxft3oyhwlrxau` | `ppl=7.418079`, `total_s=3656.373405` |
| Standalone PCG QEP full PPL | `task-153ag8q9r0k82fyt` | `ppl=7.288876`, `total_s=543.233284` |
| Legacy PCG no-QEP PPL + lm_eval rerun | `task-rv8gyn3dgssbxdf9` | `ppl=11.701159`, six-task avg `0.6177`, `613.716617s` OBR layer total |

The legacy PCG no-QEP rerun reproduced the old table row almost exactly. The
standalone QEP numbers do not yet reproduce the older `7.1353` QEP result, so
the standalone path should be treated as under investigation for quality until
that discrepancy is resolved.

## What Remains

Highest priority:

1. Reconcile standalone exact/QEP quality against the old QEP result. Check
   seed, calibration samples, QEP application order, `w_clip`, final GPTQ,
   quantizer parameter fitting, and wrapper/source provenance before trusting
   new standalone full-model PPL rows.
2. Add an explicit no-QEP PCG YAML config so the historical fast row can be run
   from `obr_standalone` without editing `qep_alpha` by hand.
3. Decide whether the standalone PCG backend should keep bridging to
   `SpinQuant/research/obr_fast` for now or be migrated fully like
   `exact_quantopt`.

Package cleanup:

4. Remove remaining SpinQuant runtime dependencies from the standalone path:
   model loading, Llama modeling import, PCG backend import, and any wrapper
   assumptions that are still implicit.
5. Implement inference-only rotation loading from an existing `R.bin`; keep
   rotation training out of scope.
6. Add standalone `lm_eval` support or provide a clean maintained bridge for
   six-task evaluation.
7. Add a small set of regression configs and result fixtures for layer-0,
   qmodel load/save, full PPL smoke, and legacy PCG no-QEP reproduction.

Release setup later:

8. Add package metadata, dependencies, console entry points, and environment
   docs.
9. Split release docs from research notes.
10. Add CI-style tests that do not require the full Llama checkpoint.
