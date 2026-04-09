# SpinQuant Train Step Status

## Scope

This note documents the current state of the SpinQuant train-step implementation for `Llama-3.2-1B` in `configs/stage1/llama3_2_1b_spinquant_train.yaml`.

## What Changed

The trainable SpinQuant path was reworked so that `transform(trainable=true)` no longer bakes `R1_init` into model weights and then learns a correction adapter on top.

Current behavior:

- `transform` fuses norms and initializes a trainable `_sq_R1`.
- `transform` stores fixed per-layer `R2` rotations for later use.
- `transform` does not activate runtime train-time rotations yet.
- `train` activates train-time SpinQuant rotations immediately before QLIP fake-quant is attached.
- `train` then runs QLIP-backed fake quantization and optimizes `_sq_R1` with the Cayley/Stiefel optimizer.

This keeps the pre-train model on the fused baseline path and avoids the previous "baked init + learned correction" setup.

## Validation

Remote execution used `.local/sync.sh`:

- code sync: `./.local/sync.sh push`
- remote command: `./.local/sync.sh ssh "set -a && source .local/.env.local && set +a && <command>"`

Key test coverage:

- `tests/test_train_step.py`: passed on remote
- `tests/test_rotation_equivalence.py`: passed on remote

## Current Runtime Results

Remote pipeline run:

- config: `configs/stage1/llama3_2_1b_spinquant_train.yaml`
- command shape: `set -a && source .local/.env.local && set +a && .venv/bin/python scripts/run_pipeline.py --config ... --force`

Observed metrics:

- `eval_before_train` perplexity: `14.8773`
- `train_r1` completed steps: `100`
- `train_r1` loss initial: `12.5550`
- `train_r1` loss final: `12.6281`
- `eval_after_train` perplexity: `506180.3920`

Saved `_sq_R1` remains numerically close to orthogonal after training:

- Frobenius orthogonality error: about `2.5e-05`
- Max absolute orthogonality error: about `5.96e-07`

## Interpretation

The original failure mode from incorrect weight baking is fixed:

- pre-train perplexity is back to a sane baseline
- the runtime path now matches the intended training semantics more closely

The remaining issue is in the quantized optimization loop itself, not in the initialization path:

- QLIP fake-quant train-time setup still drives the model into a catastrophic post-train state
- the optimizer does not appear to destroy orthogonality
- the next debugging target is the interaction between train-time SpinQuant rotations and QLIP fake-quant modules

## Next Debugging Targets

- Measure perplexity immediately after enabling train-time rotations plus QLIP fake-quant, before any optimizer step.
- Compare the current fake-quant placement and semantics against the original SpinQuant training path.
- Verify whether `v_proj/o_proj` and `down_proj` train-time transforms match the expected quantized forward exactly.
- Add a short-run debug config with `max_steps: 1..5` and intermediate eval checkpoints.
