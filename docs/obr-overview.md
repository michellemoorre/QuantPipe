# OBR Overview

High-level notes for integrating `OBR` (Optimal Brain Restoration) into this repository.

Primary references:
- Paper: `Optimal Brain Restoration for Joint Quantization and Sparsification of LLMs`, arXiv `2509.11177v2`, September 16, 2025
- Project repo: `https://github.com/csguoh/OBR`

## What OBR Is

OBR is a training-free, post-training method for **joint pruning and quantization**.

The core claim is:
- pruning and quantization have conflicting preferences over weight distributions
- low-bit quantization prefers flatter, narrower ranges
- pruning prefers stronger magnitude contrast
- Hadamard-based rotation helps quantization, but makes naive pruning on rotated weights much worse
- OBR reconciles the two by computing a **closed-form compensation** on the surviving weights

In the paper, the high-level flow is:

1. Rotate the model weights with a Hadamard-style scheme such as QuaRot, SpinQuant, or FlatQuant.
2. Build a pruning mask with an existing pruning method.
3. Compensate pruning error onto the retained weights.
4. Partition the retained weights into two groups for quantization.
5. Compensate quantization error from one group onto the other.
6. Quantize the final compensated weights.

The method is layer-local and row-wise. It does not retrain the model.

## Why Rotation Matters

OBR assumes the model is already in a rotated basis where weight outliers have been redistributed.

This is not an optional detail:
- the paper explicitly applies OBR on top of Hadamard-style rotated weights
- the quantization-side grouping relies on the retained weights having relatively flat distributions
- without rotation, both the pruning mask quality and the quantization compensation story become much less stable

For this repository, that means the natural starting point is the existing `SpinQuant` transform path used by `configs/MLX.Sparse/...`.

## Optimization View

OBR starts from the standard second-order objective used by Optimal Brain Damage / GPTQ-style methods:

- for one linear layer, minimize the downstream loss increase induced by a weight perturbation
- approximate the loss locally with a second-order Taylor expansion
- approximate the Hessian with an activation-statistics surrogate
- decouple rows so each output row can be solved independently

After the approximation, each row solves a quadratic problem of the form:

- choose a set of "evicted" coordinates whose error will be absorbed
- choose a set of "retained" coordinates that will carry the compensation
- solve a closed-form linear system using Hessian sub-blocks

Conceptually, the Hessian acts as the bridge that says how error should propagate from one coordinate subset to another.

## OBR for Pruning

For one row of one weight matrix:

- let `I` be the retained indices from the pruning mask
- let `Z` be the pruned indices
- the pruned weights in `Z` are treated as lost information
- OBR computes a compensation `delta_prune` on `I`

The compensation is derived from Hessian sub-blocks:
- `H_II`: retained-retained block
- `H_IZ`: retained-pruned block

At a high level, OBR solves:
- move the information lost by zeroing `w_Z`
- inject the correction only into the surviving coordinates `w_I`

The output of the pruning stage is therefore not just `W * M`.
It is:
- sparse weights after masking
- plus a row-wise compensation on the nonzero entries

This is the first place where OBR differs from our current pipeline.

## OBR for Quantization

After pruning compensation, OBR performs a second compensation stage before final quantization.

For the retained indices `I`:
- split them into two groups
- one group acts as the error source for quantization
- the other group carries the compensation

The paper describes a simple index-based partition in the rotated basis.
The public code uses a ratio parameter (`obr_alpha`) and an index-order split rather than a learned partition.

At a high level:
- quantize one subset of retained weights
- measure the quantization error on that subset
- solve another closed-form system
- push that error into the other retained subset
- quantize the final compensated tensor

This gives OBR its "joint" character:
- stage 1 compensates pruning loss
- stage 2 compensates quantization loss on the already-pruned tensor

## What Exists Already in This Repository

The current `MLX.Sparse` path already matches the OBR prerequisites structurally:

- `load`
- `transform` with `SpinQuant`
- `sparsify` with `SparseGPT` or magnitude
- `quantize`
- `materialize`
- `eval`

Relevant existing pieces:

- Rotation:
  - `pipeline/steps/transform.py`
  - `pipeline/transforms/spinquant.py`
  - `pipeline/transforms/rotations.py`
- Pruning:
  - `pipeline/steps/sparsify.py`
  - `pipeline/sparsity/sparsegpt.py`
  - `pipeline/sparsity/magnitude.py`
- Quantization:
  - `pipeline/steps/quantize.py`
  - `pipeline/quantization/spinquant_ptq.py`
  - `pipeline/quantization/qlip.py`

The old `configs/MLX.Sparse/.../spinquant_sparsegpt_*.yaml` family is useful
only as historical context. Those configs still show the previous
artifact-driven `obr_restore` shape, but that path is no longer the supported
implementation contract.

## Current Repository Contract

The current `step: obr` is a bridge into `obr_standalone`, not a separate
in-pipeline reimplementation of OBR math.

High-level flow inside the step:

1. Pipeline loads calibration batches through `pipeline.datasets`.
2. Pipeline reuses the GPTQ decoder-layer replay helpers so Gemma-style layer
   kwargs, attention masks, position embeddings, and per-layer inputs are
   handled by the existing model-specific replay path.
3. For each selected layer subgroup, the step creates `obr_standalone.OBRWrapper`
   instances and collects Hessian/QEP statistics through those wrappers.
4. The actual OBR pruning, compensation, and quantization solve is delegated to
   `obr_standalone.backends.load_backend_runner(...)`.
5. The resulting sparse quantized weights are materialized directly into the
   live model.

The old `artifacts_from`, `artifacts_manifest`, post-quantize `obr_restore`,
and local `pipeline.transforms.obr` implementation are intentionally removed.
Configs using those keys should be treated as obsolete.

## Step Config Shape

Use the standalone-style sections inside the pipeline step:

```yaml
pipeline:
  - step: obr
    name: obr_standalone
    use: obr_standalone

obr:
  obr_standalone:
    data:
      dataset: text
      split: train
      data_files:
        - ...
      n_samples: 141
      seq_len: 5120
      sample_mode: joined_chunks
      format: plain
    compression:
      w_bits: 4
      w_groupsize: 64
      prune_n: 4
      prune_m: 8
      percdamp: 0.01
      obr_alpha: 0.5
      qep_alpha: 0.0
      quant_fit_mode: post_prune_comp
      gptq_quant_mode: full
      prune_score: wanda
      max_obr_layers: 1  # optional smoke limit
    backend:
      name: exact_quantopt
    execution:
      cache_device: cpu
```

Supported backend names come from `obr_standalone.backends`.

## Current Scope

The current supported path is still intentionally narrow:

- weight-side OBR only
- standalone OBR backends only
- layer-local groups matching the standalone `SEQUENTIAL_GROUPS`
- dense input model; do not run after a separate `sparsify` or `quantize` step
- materialized sparse quantized weights

## Recommended First Integration Scope

The most pragmatic v1 is:

- only weight-side OBR
- no separate pruning/quantization steps before OBR
- one backend first, preferably `exact_quantopt`
- one compression setting first, such as `4:8`, `w_bits=4`, `w_groupsize=64`
- Gemma4 text decoder only, with PLE modules left untouched by selection

## Likely Repo Design Direction

For this repository, OBR should be treated as a joint compression step.
Splitting it into `sparsify -> quantize -> restore` lost the exact algorithmic
ownership boundary and led to incompatible manager/artifact assumptions.

## Concrete Requirements for a v1 OBR Backend

The bridge must keep doing the following per eligible linear module:

1. Access the rotated dense weight before final quantization.
2. Access the pruning mask `M`.
3. Access or recompute a curvature surrogate `H`.
4. Build retained/pruned index sets row-wise.
5. Solve pruning compensation on the retained set.
6. Split retained indices into two quantization groups using a configurable ratio.
7. Compute quantization error on one group.
8. Solve quantization compensation onto the other group.
9. Run the final weight quantizer.
10. Materialize the sparse quantized weight back into the model.

Artifacts should include at least:
- OBR config
- calibration data snapshot
- per-module density summary
- OBR hyperparameters such as `obr_alpha`, `percdamp`, block size, partition rule
- backend name and standalone package path

## Key Implementation Risks

### Runtime ownership

OBR owns mask generation, compensation, and final quantization inside one step.
Do not run it after runtime sparsity or QLIP/GPTQ managers have already mutated
the model.

### Calibration reuse

OBR and GPTQ-style quantization both depend on activation statistics. The
current bridge recalibrates inside `step: obr`; any future reuse should happen
inside `obr_standalone` rather than through stale sparse artifact bundles.

### Semi-structured semantics

For `2:4`, the mask semantics must survive compensation.
OBR should only compensate onto the retained entries; it must not "resurrect" pruned positions.

### Quantizer mismatch

The quantizer semantics come from `obr_standalone`. Do not rebuild a separate
surrogate quantizer in pipeline code.

## Proposed v1 Mental Model for This Repo

The simplest way to think about OBR here is:

- optional pipeline transforms prepare the dense model
- `step: obr` takes dense weights and calibration curvature
- `obr_standalone` generates masks, compensates, and quantizes
- pipeline only handles model replay and artifact writing

In other words, for our codebase OBR is best understood as:
- not a new rotation method
- not a post-quantization fixup
- not a sparse artifact consumer
- but a **standalone-backed joint compression step**

## Suggested Next Implementation Step

1. Add a narrow Gemma4 OBR config using `step: obr`, `backend.name=exact_quantopt`,
   and the same Bartowski calibration shape used by the GPTQ/QEP baseline.
2. Run only a tiny TheStage smoke first, for example one layer or one module via
   `execution.groups` / `execution.only_modules`, before a full model run.
3. Compare its proxy row against the current GPTQ+QEP q5-to-q4 gs64 baseline.
