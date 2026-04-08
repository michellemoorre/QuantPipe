# Model Research - Stage 2 Design and Execution Plan

## 1. Goal

Stage 2 extends the stage-1 pipeline from plain PTQ experiments to a small but clean research framework for:

- model transforms
- sparse model construction
- post-training quantization
- transform-aware and quantization-aware training

The core requirement is to keep the pipeline YAML-driven, lightweight, and easy to read while making room for the next set of baselines:

- dense weight-only 4-bit
- magnitude sparsity + weight-only PTQ 4-bit
- dense weight-only PTQ 2-bit
- the same pipeline shape must later support `transform -> train -> sparsify -> quantize -> eval`

This document is both a design spec and an implementation plan for the next refactor.

---

## 2. Stage-2 Deliverable

The deliverable for this stage is not "generic sparsity support" in isolation. The deliverable is a working, reproducible path to produce perplexity numbers for `llama-8b` on the following weight-only grid:

| Setting | Description |
|---|---|
| `dense-4bit` | No sparsity, weight-only PTQ to 4-bit |
| `magnitude-2:4-ptq-4bit` | Magnitude semi-structured sparsity `2:4`, then weight-only PTQ to 4-bit |
| `magnitude-1:4-ptq-4bit` | Magnitude semi-structured sparsity `1:4`, then weight-only PTQ to 4-bit |
| `dense-ptq-2bit` | No sparsity, weight-only PTQ to 2-bit |

The expected output of the stage is:

1. a pipeline design that supports these runs cleanly
2. YAML configs for the required runs
3. run artifacts for each experiment
4. a summary table with final perplexity numbers

Optional but recommended reference row:

- `fp16` or `bf16` baseline for the same model and eval protocol

---

## 3. Scope

### In Scope

- rename and redefine `prepare` as `transform`
- add explicit `sparsify` step
- support weight-only quantization as a first-class stage-2 use case
- clean up state/artifact flow between steps
- support the first pruning baseline family:
  - magnitude pruning
  - SparseGPT
- preserve existing training-based research paths, but move them onto cleaner semantics

### Out of Scope

- full framework-general class hierarchy
- deployment/export compiler integration
- checkpoint resume/restart semantics across steps
- arbitrary model families beyond the current HF causal LM target
- large generic recipe composition engine

Stage 2 should deliberately favor simple step contracts over a "universal compression framework".

---

## 4. Design Principles

### 4.1 Small public step vocabulary

The public pipeline vocabulary should be:

- `load`
- `transform`
- `train`
- `sparsify`
- `quantize`
- `eval`

This is enough for the next wave of experiments and remains easy to read in YAML.

### 4.2 Separate primitives from recipes

The pipeline should distinguish low-level primitives from paper-level algorithm recipes.

Examples:

- `SpinQuant` is not one step. It is primarily `transform + train`.
- `SmoothQuant` is best treated as a quantization recipe, even though internally it applies equalization transforms.
- Hadamard rotations, norm fusion, input scaling, channel equalization, and adapter injection are primitives and belong to `transform`.

### 4.3 Calibration belongs to the step that consumes it

Calibration data should not become a separate global concept for stage 2.

- If data is needed to build a sparse mask, it belongs to `sparsify`.
- If data is needed to estimate quantization parameters, it belongs to `quantize`.
- If data is needed to optimize trainable parameters, it belongs to `train`.

This keeps YAMLs explicit and avoids a new lifecycle layer.

### 4.4 Materialization must be explicit

The current codebase already mixes runtime hooks, parametrizations, and implicit baking. Stage 2 must make this visible.

Each step that modifies the model structurally must clearly state whether it leaves behind:

- runtime hooks
- parametrizations
- baked weights
- trainable auxiliary parameters

The pipeline must not rely on later steps to silently "fix up" model state.

### 4.5 Functional core, tiny runtime objects

Avoid a large inheritance-based framework.

Prefer:

- small functions for orchestration
- small dataclasses for metadata
- small handle/runtime classes only where lifecycle ownership is real

Examples of acceptable runtime objects:

- hook managers with `remove()`
- train runtime activators with `activate(context)`
- simple specs for trainable parameter names

---

## 5. Target Step Semantics

### `load`

Responsibilities:

- load HF model and tokenizer
- move model to target device
- initialize runtime state

Output:

- `state["model"]`
- `state["tokenizer"]`
- `state["device"]`
- `state["model_id"]`

### `transform`

Responsibilities:

- data-free structural model rewrites
- activation-side adapters
- weight parametrizations
- basis changes
- norm fusion
- declaration of trainable auxiliary parameters

Examples:

- SpinQuant basis setup
- Hadamard / random rotations
- `kill_exp_fg`
- future equalization primitive
- simple weight scaling transforms

Non-responsibilities:

- no optimizer loop
- no pruning mask estimation from calibration data
- no quantization parameter calibration

### `train`

Responsibilities:

- optimize parameters declared by previous steps
- run an optimizer/scheduler loop on task loss
- optionally enable training-time fake quant or other simulation-only modules

Important semantic note:

`train` may use quantization simulation internally, but this is not the same as the final `quantize` step. Training-time fake quant should be treated as optimization context, not as final model conversion.

### `sparsify`

Responsibilities:

- estimate or construct sparse masks
- apply sparse structure to the current model
- save sparse metadata and masks as artifacts

Stage-2 methods:

- `magnitude`
- `sparsegpt`

Default stage-2 behavior:

- masks are materialized immediately into model weights
- after the step, the runtime model is a sparse FP model, not a deferred mask recipe

Reason:

This keeps `sparsify -> quantize` simple and avoids fragile stacking of mask parametrizations with quantization hooks.

### `quantize`

Responsibilities:

- post-training quantization or quantization recipe application
- attach/configure quantization modules
- run calibration if required
- replace or mutate the runtime model to the quantized simulation form used by eval

Stage-2 methods:

- `ptq`
- optional later: `gptq`, `adaround`, `smoothquant`

Stage-2 first milestone is weight-only quantization. Activation quantization remains supported conceptually, but the stage result is centered on weight-only baselines.

### `eval`

Responsibilities:

- run deterministic evaluation
- compute metrics
- optionally dump activations
- optionally compare activations against references

Stage-2 primary metric:

- WikiText-2 perplexity

---

## 6. Weight-Only Quantization Policy for Stage 2

Stage 1 mostly assumed weight+activation quantization. Stage 2 must make weight-only quantization first-class.

### Target config behavior

Weight-only PTQ should be expressible without an activation quantization block.

Preferred config shape:

```yaml
quantize:
  dense_w4_wo:
    backend: qlip
    method: ptq
    weights_only: true
    weights:
      type: int
      n_bit: 4
      symmetric: true
      granularity: per-channel
```

Notes:

- `weights_only: true` is clearer than overloading missing `activations`.
- `data` remains optional and method-dependent.
- weight-only PTQ must be explicitly supported in the QLIP adapter layer.
- current practical QLIP policy is compatibility mode rather than a custom hidden path:
  - route `weights_only: true` through `WnA32` with `per-batch` activation granularity
  - do not mutate or disable QLIP activation quantizers after setup
  - preserve the old stable `W4A8` PTQ path unchanged for non-weight-only configs

### Stage-2 benchmark interpretation

For the stage deliverable, the requested grid should be interpreted as:

- `dense-4bit` = dense weight-only W4 PTQ
- `magnitude-2:4-ptq-4bit` = magnitude `2:4` sparsification + weight-only W4 PTQ
- `magnitude-1:4-ptq-4bit` = magnitude `1:4` sparsification + weight-only W4 PTQ
- `dense-ptq-2bit` = dense weight-only W2 PTQ

---

## 7. File Structure Plan

The current top-level layout is mostly correct. Stage 2 should refine, not rewrite, it.

### Keep

- `pipeline/runner.py`
- `pipeline/config.py`
- `pipeline/context.py`
- `pipeline/datasets.py`
- `pipeline/activations.py`
- `pipeline/logging.py`

### Change

Current `pipeline/steps/prepare.py` is overloaded and should be split conceptually.

Target layout:

```text
pipeline/
  runner.py
  config.py
  context.py
  datasets.py
  activations.py
  logging.py
  selectors.py            # new small utility module for module include/exclude logic
  runtime.py              # optional; only if lifecycle helpers outgrow train_runtime.py
  steps/
    __init__.py
    load.py
    transform.py
    train.py
    sparsify.py
    quantize.py
    eval.py
  transforms/
    __init__.py
    spinquant.py
    hadamard.py
    kill_exp_fg.py
    materialize.py
  sparsity/
    __init__.py
    magnitude.py
    sparsegpt.py
  quantization/
    __init__.py
    qlip.py
    ptq.py
    smoothquant.py        # optional in stage-2 implementation order
```

### Notes

- `steps/` files should be orchestration-only.
- algorithm details should live outside `steps/`.
- `rotations.py` should be split because it currently mixes:
  - hadamard math
  - Llama-specific transform logic
  - runtime hook managers
  - train-time parametrizations

This split improves readability without introducing a large framework.

---

## 8. Config Conventions

### 8.1 Pipeline shape

The existing `run` + `pipeline` + named step namespaces structure should stay.

This is already lightweight and readable.

### 8.2 Step config conventions

Stage-2 step configs should move toward a more uniform layout:

- `method`
- `targets` or `modules` only when the method supports sub-selection
- `exclude_modules`
- `exclude_lm_head`
- `data`
- `materialize`

Not every key is required for every step, but the vocabulary should be reused.

### 8.3 Backward compatibility

During migration:

- `prepare` may be kept as a temporary alias for `transform`
- old configs may continue to work while new configs move to `transform`

The goal is to migrate existing YAMLs gradually instead of doing a big-bang rename.

### 8.4 Example target YAMLs

#### Dense weight-only W4

```yaml
pipeline:
  - step: load
    name: load_model
    use: llama8b_fp16

  - step: quantize
    name: dense_w4
    use: dense_w4_weight_only

  - step: eval
    name: eval_w4
    use: wiki_ppl_llama8b
```

#### Magnitude `2:4` + weight-only W4

```yaml
pipeline:
  - step: load
    name: load_model
    use: llama8b_fp16

  - step: sparsify
    name: magnitude_2_4
    use: magnitude_2_4

  - step: quantize
    name: sparse_w4
    use: dense_w4_weight_only

  - step: eval
    name: eval_sparse_w4
    use: wiki_ppl_llama8b
```

#### Transform-aware sparse PTQ

```yaml
pipeline:
  - step: load
    name: load_model
    use: llama8b_fp16

  - step: transform
    name: spinquant_init
    use: spinquant_transform

  - step: train
    name: train_rotations
    use: spinquant_train

  - step: sparsify
    name: sparsegpt
    use: sparsegpt_default

  - step: quantize
    name: ptq_w4
    use: dense_w4_weight_only

  - step: eval
    name: eval_final
    use: wiki_ppl_llama8b
```

---

## 9. Runtime State Contract

The current shared mutable state is the right model, but `state["objects"]` is too unstructured for the next stage.

### Current problem

The code already stores many implementation-specific entries in `state["objects"]`, including:

- trainable parameter specs
- hook managers
- transform-specific runtime handles
- transform metadata

This will become fragile once sparsity and weight-only quantization are added.

### Stage-2 target

Keep the top-level state shape small:

```python
state = {
  "model": model,
  "tokenizer": tokenizer,
  "device": device,
  "model_id": "...",
  "objects": {
    "trainable_parameters": ...,
    "train_runtime": ...,
    "transforms": ...,
    "sparsity": ...,
    "quantization": ...,
    "handles": ...,
  },
}
```

### Runtime object rules

- `trainable_parameters`
  - stable, generic
  - should remain a small dataclass/spec

- `train_runtime`
  - allowed only if activation must be deferred until `train`
  - should expose `activate(context)`

- `transforms`
  - descriptive metadata about active transforms
  - should not be a bag of random algorithm-specific keys

- `sparsity`
  - current sparse state, if any
  - should describe whether a mask has already been materialized

- `quantization`
  - current quantization simulation metadata, if any
  - should be descriptive, not own all QLIP internals

- `handles`
  - runtime-owned removable objects
  - hook managers and similar lifecycle objects belong here

### Important constraint

Artifacts are for inspection and reproducibility.
Runtime state is for same-run step composition.

Later steps should not reload prior step artifacts by default if the same information is already in runtime state.

---

## 10. Artifact Contract

Stage 2 should standardize step artifacts without making the system heavy.

### Every step directory should contain

- `metrics.json`
- `meta.json`

### Additional files by step type

#### `load`

- optional `load_meta.json` or merged into `meta.json`

#### `transform`

- transform-specific payloads, for example:
  - `rotation.pt`
  - `rotation_meta.json`
  - `adapter_state.pt`
  - `transform_meta.json`

#### `train`

- `data_snapshot.json`
- `adapter_state.pt`
- `train_meta.json`
- optional `qlip/config.json` when fake quant is active

#### `sparsify`

- `data_snapshot.json` if calibration was used
- `mask.pt`
- `mask_meta.json`
- `sparsify_meta.json`

#### `quantize`

- `data_snapshot.json` if calibration was used
- `qlip/config.json`
- `quantize_meta.json`

#### `eval`

- `data_snapshot.json`
- optional `activations/`
- `eval_meta.json`

### Why standardize

This gives operators a predictable directory structure and makes it easier to write later result aggregation scripts.

---

## 11. Low-Level Interface Plan

Stage 2 should avoid introducing a deep object hierarchy.

### Keep as functions

- step handlers
- module selection helpers
- algorithm application helpers
- artifact writing helpers

### Keep as small dataclasses / small runtime classes

- `TrainableParametersSpec`
- sparse state metadata
- quantization state metadata
- hook managers
- train runtime activators

### Desired tiny interfaces

#### Train runtime

```python
class TrainRuntime:
    def activate(self, context) -> None: ...
```

Use only where activation must be deferred until `train`.

#### Removable handle

```python
class RemovableHandle:
    def remove(self) -> None: ...
```

Use for hook managers or any runtime-installed structure that must be cleaned up explicitly.

#### Materializable transform or sparsity object

This does not need a formal base class in stage 2, but conceptually each method should clearly expose:

- whether it is already materialized
- whether it leaves runtime hooks
- whether it introduces trainable parameters

The implementation can remain function-based as long as these semantics are explicit in metadata.

---

## 12. QLIP Integration Policy

QLIP should remain the backend for quantization and pruning algorithms where it fits naturally.

### Good fits

- PTQ
- SmoothQuant
- SparseGPT
- quantization simulation for training

### Not a good fit for full ownership

- all of SpinQuant lifecycle
- all transform state management
- generic pipeline state orchestration

### Target boundary

The QLIP integration layer should move out of the step files and live in `pipeline/quantization/qlip.py` and related modules.

Step files should orchestrate:

1. resolve config
2. load data if needed
3. call algorithm adapter
4. update runtime state
5. write artifacts

This keeps QLIP-specific logic contained and readable.

---

## 13. Refactor Priorities

The following refactors give the highest design payoff for the least structural complexity.

### Priority 1

- add `sparsify` step
- rename `prepare` to `transform`
- keep backward alias for `prepare`

### Priority 2

- split `steps/prepare.py` into:
  - step orchestration
  - transform method implementations
- split `rotations.py` into smaller transform-focused modules

### Priority 3

- move QLIP integration out of `steps/quantize.py`
- introduce explicit weight-only quantization config path

### Priority 4

- standardize artifacts with `meta.json`
- add namespaced runtime state inside `state["objects"]`

### Priority 5

- add compatibility checks between steps, for example:
  - unsupported quantize-after-runtime-only transform combination
  - unsupported sparsify method on already fake-quantized model
  - missing trainables for `train`

---

## 14. Stage-2 Implementation Plan

### Phase 1: Structural cleanup

- introduce `transform` step as the new public name
- keep old `prepare` path as compatibility alias
- create `sparsify` step entrypoint
- leave current algorithms wired in, but move orchestration toward new names

### Phase 2: First sparsity baseline

- implement `magnitude` sparsify method
- support semi-structured patterns needed for stage result:
  - `2:4`
  - `1:4`
- materialize masks into weights immediately
- write `mask.pt` and metadata

### Phase 3: Weight-only PTQ

- extend quantization adapter for `weights_only: true`
- validate dense W4 and dense W2 runs
- ensure metrics/artifacts remain consistent with existing eval pipeline

### Phase 4: Sparse + PTQ baselines

- validate:
  - magnitude `2:4` + W4
  - magnitude `1:4` + W4

### Phase 5: SparseGPT

- add `sparsegpt` sparsify method
- keep calibration local to `sparsify`
- produce a materialized sparse FP model before quantization

### Phase 6: Transform-aware path cleanup

- move SpinQuant implementation onto cleaner `transform + train` semantics
- reduce hidden bake behavior
- make materialization explicit

---

## 15. Stage-2 Benchmark Plan

### Model

- `meta-llama/Meta-Llama-3-8B` or equivalent approved Llama 8B HF checkpoint

### Metric

- WikiText-2 raw perplexity

### Eval protocol

- use the same evaluation dataset/protocol across all rows
- fixed seed
- fixed `seq_len`
- fixed tokenizer behavior
- identical eval config except for model compression path

### Required result table

| Model | Setting | Sparsity | Quantization | PPL | Notes |
|---|---|---:|---:|---:|---|
| Llama 8B | `dense-4bit` | `0%` | `W4` | pending | |
| Llama 8B | `magnitude-2:4-ptq-4bit` | `50%` semi-structured | `W4` | pending | |
| Llama 8B | `magnitude-1:4-ptq-4bit` | `75%` semi-structured | `W4` | pending | |
| Llama 8B | `dense-ptq-2bit` | `0%` | `W2` | pending | |

Recommended reference row:

| Model | Setting | Sparsity | Quantization | PPL | Notes |
|---|---|---:|---:|---:|---|
| Llama 8B | `fp16` | `0%` | `none` | pending | reference baseline |

### Output artifacts

At the end of the stage, results should be summarized in a stable machine-readable and human-readable form, for example:

- `runs/stage2_llama8b_weight_only_summary.json`
- `docs/stage2-matrix-results.md`

This summary file is not required to exist before implementation starts, but it is part of the execution deliverable.

---

## 16. High-Level Test Plan

Stage 2 does not require a large formal test suite, but it does require a small high-signal test plan.

### 16.1 Unit-level tests

Focus on invariants and config semantics rather than large end-to-end runs.

Recommended coverage:

- config parsing for new `transform` and `sparsify` namespaces
- backward compatibility for legacy `prepare` configs
- module selector behavior:
  - include/exclude names
  - `exclude_lm_head`
- mask construction invariants:
  - expected density for magnitude pruning
  - expected semi-structured pattern for `2:4` and `1:4`
- artifact writing:
  - `meta.json`
  - `data_snapshot.json` when data is used

### 16.2 Small integration tests

Use a small model or a small available Llama checkpoint where practical.

Recommended smoke paths:

- `load -> quantize(weight-only) -> eval`
- `load -> sparsify(magnitude) -> quantize(weight-only) -> eval`
- `load -> transform(spinquant init) -> eval`

The purpose is to catch lifecycle and state-flow regressions, not to establish benchmark quality.

### 16.3 Method interaction tests

These are the most important stage-2 integration checks.

Recommended checks:

- `sparsify` produces a normal model state usable by `quantize`
- `quantize` does not silently destroy previously materialized sparsity
- `train` still resolves trainable parameters after fake quant setup
- transform methods that rely on hooks/parametrizations declare this clearly in metadata

### 16.4 Remote benchmark validation

The real acceptance test for the stage is the remote `llama-8b` benchmark matrix.

Acceptance condition:

- all required rows complete successfully
- perplexity numbers are written to run artifacts
- a single summary table is produced
- run configs and artifacts are reproducible from committed YAML + manifest

---

## 17. Acceptance Criteria

Stage 2 is complete when all of the following are true:

1. the pipeline supports `transform`, `sparsify`, `quantize`, and `eval` as explicit concepts
2. the codebase still reads as a lightweight YAML-driven runner, not as a large framework
3. magnitude sparsity baselines work in a clean `load -> sparsify -> quantize -> eval` path
4. weight-only PTQ is a first-class quantization mode
5. the `llama-8b` weight-only matrix is executed and summarized
6. there is a small high-signal test layer covering config parsing, mask invariants, and basic step composition

---

## 18. Summary

Stage 1 proved the minimal pipeline idea.

Stage 2 should not add complexity by introducing many new abstractions. Instead, it should:

- sharpen step semantics
- make lifecycle behavior explicit
- add `sparsify`
- make weight-only quantization first-class
- preserve the current readability of YAML-driven experiments

If done well, the stage-2 result is a pipeline that is still small enough to understand in one sitting, but strong enough to support:

- dense PTQ baselines
- sparse PTQ baselines
- transform-aware training and post-training pipelines
- the next wave of SpinQuant / SmoothQuant / SparseGPT experiments

---

Checkpoint note [1]:

- checkpoint commit: `d3d3d78` (`Add stage-2 sparsify flow and PTQ diagnostics`)
- status at this checkpoint:
  - public `transform` and `sparsify` steps are present
  - materialized magnitude sparsity (`2:4`, `1:4`) works end-to-end
  - old stage-1 QLIP PTQ configs still reproduce finite numbers on remote
  - new stage-2 weight-only path is only partially stable: `1B W4` is finite, but `3B` weight-only PTQ still becomes non-finite
  - next refactor target after this checkpoint is to stop treating weight-only PTQ as a special fragile path and preserve old stable PTQ numbers while cleaning step boundaries

Checkpoint note [2]:

- checkpoint commit: `dfa5128` (`Extract QLIP adapter and stabilize weight-only compat`)
- status at this checkpoint:
  - QLIP-specific code is moved out of `steps/quantize.py` into a dedicated adapter module
  - old stage-1 PTQ baselines still reproduce the same remote numbers after the refactor
  - stage-2 `weights_only` path no longer relies on ad hoc quantizer disabling
  - `3B` dense `W4` weight-only PTQ is finite again under `WnA32/per-batch` compat mode
  - `3B` dense `W2` weight-only PTQ is finite but extremely degraded, so low-bit quality remains an algorithmic issue rather than a lifecycle bug

Checkpoint note [3]:

- checkpoint commit: `6676658` (`Split prepare into transform modules`)
- status at this checkpoint:
  - `steps/prepare.py` is reduced to a thin dispatcher over transform-specific helpers
  - `kill_exp_fg` and SpinQuant setup logic live in dedicated `pipeline/transforms/*` modules
  - compatibility imports for existing tests and train-time code paths are preserved
  - remote regression tests remain green after the extraction
  - old stage-1 PTQ baselines still reproduce the same remote perplexities: `20.9082` for `llama3_2_1b_ptq_w4a8` and `10.7507` for `ptq_48`

Checkpoint note [4]:

- checkpoint commit: `da64c99` (`Add runtime namespaces for step state`)
- status at this checkpoint:
  - `RunContext` now exposes a small runtime-state API on top of the legacy state bag
  - step-owned state starts moving into explicit namespaces: `runtime.transforms`, `runtime.train`, `runtime.sparsity`, `runtime.quantization`
  - legacy `state["objects"]` compatibility is still preserved, so existing tests and callers do not need a big-bang migration
  - remote regression tests remain green after the runtime-state cleanup
  - old stage-1 PTQ baselines still reproduce the same remote perplexities: `20.9082` for `llama3_2_1b_ptq_w4a8` and `10.7507` for `ptq_48`

Checkpoint note [5]:

- checkpoint commit: `a638d89` (`Standardize step meta artifacts`)
- status at this checkpoint:
  - stage-2 steps now write a standard `meta.json` alongside method-specific metadata files
  - `transform`, `train`, `sparsify`, and `quantize` artifacts are easier to inspect uniformly without special-case filenames
  - method-specific files are still preserved (`rotation_meta.json`, `adapter_meta.json`, `mask_meta.json`, `train_meta.json`, `qlip/config.json`)
  - remote regression tests remain green after the artifact-contract cleanup

Checkpoint note [6]:

- checkpoint commit: `93a7e94` (`Make transform the primary step path`)
- status at this checkpoint:
  - `transform_step` is now the internal owner of transform dispatch
  - `prepare_step` remains as a compatibility alias instead of being the implementation root
  - config loading supports `prepare`/`transform` namespace aliasing in both directions, which enables gradual YAML migration
  - remote regression tests remain green after the semantic-center shift

Checkpoint note [7]:

- checkpoint commit: `5ab11a3` (`Write per-step config snapshots`)
- status at this checkpoint:
  - the runner now writes `steps/<step_name>/config.json` for every step before execution
  - each step directory is more self-contained for inspection and replay debugging
  - remote regression tests remain green after the artifact snapshot addition

Checkpoint note [8]:

- checkpoint commit: `bc7d5a2` (`Migrate configs from prepare to transform`)
- status at this checkpoint:
  - all repository configs are migrated to `transform` as the public step name
  - legacy `prepare` entries are removed from committed configs and matrix generator output
  - regression tests now verify both that all repo configs load and that no committed config reintroduces legacy `prepare` step/namespace entries
  - a representative migrated SpinQuant config executes end-to-end through `transform`

Checkpoint note [9]:

- checkpoint commit: `d33e849` (`Remove prepare compatibility alias`)
- status at this checkpoint:
  - the runtime code no longer exposes `prepare` as a supported step type
  - `pipeline/steps/prepare.py` is removed and `transform` is the only live step entry point
  - config loading now rejects legacy `step: prepare` instead of silently aliasing it
  - remote regression tests remain green after alias removal

Checkpoint note [10]:

- checkpoint commit: `4b18d3a` (`Finish transform terminology cleanup`)
- status at this checkpoint:
  - `load` and `eval` now participate in the same `meta.json` artifact contract as the other steps
  - `eval` reads SpinQuant rotation state through the runtime namespace instead of reaching directly into the legacy object bag
  - internal transform helpers are renamed around `transform_*`, so live pipeline code no longer uses `prepare` terminology outside explicit legacy-rejection paths
  - remote regression tests remain green after the final structural cleanup pass

Checkpoint note [11]:

- checkpoint commits:
  - `7aeb28a` (`Pin qlip-core 0.2.2 from staging`)
  - `da7f2b7` (`Add SparseGPT sparsify step`)
- status at this checkpoint:
  - project dependencies are pinned so remote `uv sync` resolves `qlip-core==0.2.2` from TheStage staging index, which exposes `qlip.pruning` required by `SparseGPT`
  - `sparsify` now supports `method: sparsegpt` with step-owned calibration data, immediate materialization, `mask.pt`, `mask_meta.json`, `meta.json`, and runtime-state registration under `runtime.sparsity`
  - unit coverage includes a mock-backed `SparseGPT` orchestration test in addition to the existing magnitude sparsity checks
  - a live smoke config exists for `load -> sparsify(sparsegpt) -> quantize(ptq) -> eval`: `configs/stage2/llama3_2_1b/sparsegpt_2_4_w4_smoke.yaml`
  - remote smoke run on `meta-llama/Llama-3.2-1B` completed end-to-end with finite output and `perplexity = 248.6154` on the reduced smoke protocol (`8 x 512` eval after `8 x 512` SparseGPT calibration)

Checkpoint note [12]:

- checkpoint commit: `56248fc` (`Use QLIP generators for magnitude sparsity`)
- status at this checkpoint:
  - `magnitude` sparsify no longer owns its own mask implementation; it now uses QLIP pruning mask generators and keeps only orchestration, materialization, and artifact handling in the pipeline step
  - this keeps `magnitude` and `sparsegpt` aligned on one pruning backend without introducing `PruningManager` lifecycle overhead into the data-free path
  - remote unit tests for `sparsify` remain green after the switch
  - live remote run for `configs/stage2/llama3_2_1b/magnitude_2_4_w4.yaml` still completes end-to-end and produces finite output (`perplexity = 5984.0496`)

Checkpoint note [13]:

- checkpoint commit: `d55487d` (`Split sparsify step into helper modules`)
- status at this checkpoint:
  - pruning-specific logic is split out of `pipeline/steps/sparsify.py` into `pipeline/sparsity/common.py`, `pipeline/sparsity/magnitude.py`, and `pipeline/sparsity/sparsegpt.py`
  - `pipeline/steps/sparsify.py` is back to a thin dispatcher, matching the same orchestration-only style already used by `transform` and `quantize`
  - remote `tests/test_sparsify_step.py` remains green after the split
  - live remote smoke for `configs/stage2/llama3_2_1b/sparsegpt_2_4_w4_smoke.yaml` still reproduces the same finite result (`perplexity = 248.6154`)
