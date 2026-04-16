# TorsionQuant Research Pipeline

YAML-driven research pipeline for model transforms, sparsity, quantization, and evaluation.

The intended operator flow is:
- write a config
- run it on TheStage
- inspect resolved configs and artifacts under the run directory

## Main Concepts

Public pipeline steps:
- `load`
- `transform`
- `quantize`
- `sparsify`
- `optimize`
- `obr`
- `materialize`
- `eval`

Current focus areas:
- rotate/SpinQuant-style transform and optimization paths
- magnitude pruning and SparseGPT
- QLIP-backed PTQ
- `lm_eval` benchmarks and debug/research perplexity

## Repository Layout

- `configs/`: experiment configs
- `pipeline/`: runner, step entrypoints, transforms, sparsity, quantization, evaluation
- `scripts/run_pipeline.py`: generic local entrypoint
- `scripts/setup_thestage_container.sh`: clean-container bootstrap for TheStage
- `scripts/bootstrap_thestage_container.sh`: one-time TheStage bootstrap helper
- `scripts/run_thestage_pipeline.sh`: short TheStage launcher
- `scripts/legacy/`: older convenience wrappers and migration helpers
- `docs/specs/`: design specs and historical refactor notes

## Config Model

Each run config has:
- `run`: run metadata
- `pipeline`: ordered steps
- top-level namespaces named after step kinds (`load`, `transform`, `quantize`, ...)

Each pipeline item can either:
- reference a named preset via `use`
- or define inline `config`

Example:

```yaml
pipeline:
  - step: load
    name: load_model
    use: llama3_1_8b_fp16

  - step: quantize
    name: dense_w4
    use: dense_w4

  - step: materialize
    name: materialize_model
    config: {}

  - step: eval
    name: eval_lm
    use: lm_eval_0shot
```

Run artifacts always include:
- `config.authored.yaml`: the original authored config
- `config.resolved.yaml`: the fully resolved pipeline config after `use`
- `steps/<step_name>/config.json`: resolved config for a specific step

## Quantization Semantics

Quantization uses one general schema:
- `weights` is required
- `activations` is optional

If `activations` is absent, the run uses the weight-only path automatically.  
If `activations` is present, the run uses joint weight/activation quantization.

Typical weight-only block:

```yaml
quantize:
  dense_w4:
    backend: qlip
    method: ptq
    exclude_lm_head: true
    weights:
      type: int
      n_bit: 4
      symmetric: false
      granularity:
        type: block
        axis: 1
        block_size: 64
```

Typical W4A4 block:

```yaml
quantize:
  q_w4a4:
    backend: qlip
    method: ptq
    quantization_mode: dynamic
    weights:
      type: int
      n_bit: 4
      symmetric: false
      granularity:
        type: block
        axis: 1
        block_size: 64
    activations:
      type: int
      n_bit: 4
      symmetric: false
      granularity: per-batch
```

## Materialize

`materialize` is the step that converts runtime-managed model state into a plain inference model.

Current responsibilities:
- remove QLIP quantization manager hooks/parametrizations
- optionally persist full quantization state via `QlipConfig`
- optionally save the resulting plain model state dict

Recommended primitive pattern before benchmarking:

```yaml
load -> transform -> optional sparsify -> optional quantize -> optional optimize -> materialize -> eval
```

Recipe-style methods that do not fit the primitive path cleanly should use dedicated top-level
steps such as `obr`.

## Evaluation

Two evaluation modes are supported:

- `lm_eval`
- `perplexity`

`lm_eval` is the primary quality path.  
Use a single combined eval step for multiple tasks when possible:

```yaml
eval:
  lm_eval_0shot:
    method: lm_eval
    tasks:
      - hellaswag
      - mmlu
    num_fewshot: 0
    batch_size: auto
    max_batch_size: 64
    add_bos_token: true
```

Perplexity is kept for:
- debugging
- paper-parity measurements

Supported perplexity protocols:
- `sliding_window`
- `blockwise`

## Artifacts

Each step writes:
- `meta.json`: descriptive metadata and step configuration summaries
- `metrics.json`: numeric metrics only

Additional notable artifacts:
- `steps/<quantize>/qlip/config.json`
- `steps/<quantize>/qlip/state.pth`
- `steps/<materialize>/qlip/full_state.pth` when `save_full_state: true`
- `steps/<materialize>/qlip/model_state_dict.pt` when `save_model_state: true`
- `steps/<eval>/lm_eval_results.json`
- `steps/<eval>/tasks/*.json`
- `steps/<eval>/tasks/*_subtasks.json`
- `tensorboard/` under the run root

TensorBoard logs only numeric metrics. Descriptive configuration values stay in JSON/YAML artifacts.

## Local Usage

Do not run the research stack locally on the laptop. The supported execution path is the
long-lived TheStage container described below.

Use `configs/canonical/...` for the main comparison surface, `configs/smoke/...` for quick
post-refactor regression checks, and `configs/MLX.Sparse/...` for the current sparse/OBR recipes.

## TheStage Usage

The clean-container flow is:
1. upload `.env` and SSH key into the container workspace
2. run the bootstrap script once
3. launch configs with plain `thestage project run`

Persistent caches are kept under:
- `/workspace/misc/cache/huggingface`
- `/workspace/misc/cache/uv`

Run logs and artifacts are kept under:
- `/workspace/logs`

Bootstrap files live under:
- `/workspace/misc/.local/.env`
- `/workspace/misc/.local/github_id_ed25519/`

Bootstrap command:

```bash
bash scripts/bootstrap_thestage_container.sh <container_id>
```

Run a config:

```bash
thestage project run \
  --container-id <container_id> \
  --title "Research run" \
  "bash scripts/run_thestage_pipeline.sh configs/MLX.Sparse/llama3_1_8b/fp16.yaml --force"
```

The bootstrap script:
- normalizes `.env` and GitHub SSH key into `/workspace/misc/.local`
- mirrors the env file into `/root/.env` and configures `/root/.ssh`
- installs `uv` if missing
- creates `/workspace/misc/.venv`
- runs `uv sync` once against the project checkout, targeting `/workspace/misc/.venv`
- clones or updates `qlip-algorithms` from `develop` into `/workspace/misc/qlip-algorithms`
- creates `/workspace/logs`
- configures persistent cache directories under `/workspace/misc/cache`

The pipeline runner assumes bootstrap has already been done. If `/workspace/misc/.venv`
is missing, it exits and tells you to run bootstrap first instead of reinstalling
dependencies on every task.

### Persistent Cache Defaults

If not already defined, bootstrap sets:
- `HF_HOME=/workspace/misc/cache/huggingface`
- `HUGGINGFACE_HUB_CACHE=/workspace/misc/cache/huggingface/hub`
- `HF_DATASETS_CACHE=/workspace/misc/cache/huggingface/datasets`
- `TRANSFORMERS_CACHE=/workspace/misc/cache/huggingface/transformers`
- `TORSIONQUANT_RUNS_ROOT=/workspace/logs`

This avoids repeated model and dataset downloads across tasks.

## Notes

- `load` is intentionally close to pure model/tokenizer loading.
- quantization-specific model mutation belongs in `quantize`, not `load`.
- `materialize` is the boundary between runtime-managed compression state and plain inference state.
- `scripts/legacy/` contains older entrypoints that are no longer part of the main operator flow.

## Specs

Historical design docs:
- `docs/specs/stage-1.md`
- `docs/specs/stage-2.md`
- `docs/specs/stage-2_5.md`
