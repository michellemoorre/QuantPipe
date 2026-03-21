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
- The current task flow uses:
  - `uv venv --system-site-packages .venv`
  - `uv sync`
  - `uv run python scripts/run_pipeline.py --config configs/stage1/mistral7b_ptq.yaml`

## Latest Working Progress

Latest submitted task:

- Task ID: `task-joeo5gafa5b6d2pa`
- Title: `Mistral PTQ baseline`
- Container: `container-ud649e7aofcls105`
- Status at time of writing: `scheduled/running submitted successfully`

Latest completed diagnostic task:

- Task ID: `task-2aial1syah3ovm77`
- Title: `Mistral PTQ baseline`
- Container: `container-ud649e7aofcls105`
- Final status: `failed`

What succeeded in that run:

- `uv venv --system-site-packages .venv`
- `uv sync`
- Mistral tokenizer/model download
- Mistral checkpoint shard loading
- WikiText-2 dataset download and split generation

## Most Recent Fixed Issues

Fixed after `task-2aial1syah3ovm77`:

- the `uv` environment pulled `numpy 2.x`
- the task uses `--system-site-packages`
- the container exposes an older system `scipy`
- `datasets` touches `scipy.io` internally
- system `scipy` is not compatible with `numpy 2.x`

Current handling:

- dependency pins were relaxed in `pyproject.toml`
- package resolution is expected to be adjusted per-instance with `uv add` / `uv remove` rather than by keeping generated exact versions in repo

Fixed after `task-qngy4c3sis0ns4ax`:

- activation dump code attempted to `torch.cat(...)` tensors with different token lengths
- this happened after eval data loading started working

Fix applied:

- activation dumping now pads chunks to the maximum token length before concatenation

## Current Likely Blocker

At the moment, the newest task has been submitted but not yet fully diagnosed.

The environment/bootstrap failures have been addressed. The next likely failure, if any, is expected in:

- later eval artifact handling, or
- missing `QLIP` packages at the `quantize` step

## Historical Failure Shapes

Previously observed failure shapes:

- SciPy warns it requires `numpy < 1.28`
- then import fails with:
  - `_ARRAY_API not found`
  - `numpy.core.multiarray failed to import`
- activation dump failure:
  - `RuntimeError: Sizes of tensors must match except in dimension 0`

## Earlier Failures Already Resolved

- `transformers` / `torch` mismatch in the old container path
- gated Llama model access issue
- Mistral fast tokenizer JSON parse failure
- missing `sentencepiece` for slow tokenizer fallback
- missing `pyproject.toml` in remote checkout before the `uv` conversion was pushed
- NumPy / SciPy ABI mismatch during dataset loading
- activation dump concatenation across variable sequence lengths
