# Current Status

Date: 2026-03-21

## Goal

Build a container-oriented research pipeline for quantization/model-transformation experiments driven by YAML configs and runnable through TheStage.

## Current State

- Pipeline code exists and supports `load`, `quantize`, and reusable `eval` steps.
- Stage-1 configs exist for:
  - `meta-llama/Llama-3.2-1B`
  - `mistralai/Mistral-7B-v0.1`
- Repo has been converted to a `uv`-managed project via `pyproject.toml`.
- TheStage task execution now clones the new repo layout successfully and can bootstrap a `.venv` with `uv`.

## Latest Working Progress

Latest meaningful task:

- Task ID: `task-2aial1syah3ovm77`
- Title: `Mistral PTQ baseline`
- Container: `container-ud649e7aofcls105`
- Final status: `failed`

What succeeded in that run:

- `uv venv --system-site-packages .venv`
- `uv sync`
- Mistral tokenizer/model download
- Mistral checkpoint shard loading

## Current Blocker

The run now fails during dataset loading in the first `eval` step because:

- the `uv` environment pulled `numpy 2.x`
- the task uses `--system-site-packages`
- the container exposes an older system `scipy`
- `datasets` touches `scipy.io` internally
- system `scipy` is not compatible with `numpy 2.x`

Observed failure shape:

- SciPy warns it requires `numpy < 1.28`
- then import fails with:
  - `_ARRAY_API not found`
  - `numpy.core.multiarray failed to import`

## Local Uncommitted Fix

`pyproject.toml` has already been edited locally to add:

```toml
"numpy<2",
```

At the time this note was written, that fix had not yet been committed/pushed after the last interrupted turn.

## Likely Next Step

Commit and push the `numpy<2` pin, then rerun the same command:

```bash
thestage project run \
  --skip-autocommit \
  --container-id container-ud649e7aofcls105 \
  --working-directory "$PWD" \
  --title "Mistral PTQ baseline" \
  "bash -lc 'uv venv --system-site-packages .venv && source .venv/bin/activate && uv sync && uv run python scripts/run_pipeline.py --config configs/stage1/mistral7b_ptq.yaml'"
```

## Earlier Failures Already Resolved

- `transformers` / `torch` mismatch in the old container path
- gated Llama model access issue
- Mistral fast tokenizer JSON parse failure
- missing `sentencepiece` for slow tokenizer fallback
- missing `pyproject.toml` in remote checkout before the `uv` conversion was pushed
