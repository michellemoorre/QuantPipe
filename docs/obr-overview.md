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

The most relevant existing config family is:
- `configs/MLX.Sparse/.../spinquant_sparsegpt_*.yaml`

That path already does:
- rotation first
- calibration-backed pruning
- weight quantization afterward

So the current repo is not missing the overall pipeline shape.
The current implementation now ships the compensating operator as a post-quantize `transform: obr`.

## Current Repository Contract

The current OBR path uses a generic sparse-artifact bundle written by `sparsify`.

High-level flow:

1. `sparsify` optionally writes `steps/<step_name>/sparse_artifacts/manifest.json`
2. the manifest points to per-module tensors on disk:
   - `mask`
   - `dense_weight`
   - `xtx`
3. `transform: obr` declares either:
   - `artifacts_from: <sparsify_step_name>` for same-run consumption, or
   - `artifacts_manifest: /abs/path/to/manifest.json` to reuse artifacts from an earlier run
4. OBR lazy-loads the required tensors module-by-module and rewrites the model weights

This keeps large tensors out of `RunContext` and avoids backend-specific runtime payloads.

## Sparse Artifact Bundle

The generic sparse artifact contract is:

- producer step writes `sparse_artifacts/manifest.json`
- manifest records:
  - producer step name
  - producer method
  - emitted artifact kinds
  - ordered module list
  - relative file paths for each emitted tensor
- tensors are stored per module on disk rather than in runtime state

Artifact kinds currently used by OBR:

- `mask`
- `dense_weight`
- `xtx`

Current on-disk storage is intentionally compact:

- `mask` is stored as a dense boolean tensor
- `dense_weight` is stored in the source weight dtype rather than eagerly expanded to `float32`
- `xtx` is stored as a packed upper-triangular tensor and reconstructed lazily by OBR

The OBR transform does not require the producer to be named `SparseGPT`.
It requires only that the producer emit those artifact kinds with the manifest layout above.

## Current Scope

The current supported OBR path is still intentionally narrow:

- `MLX.Sparse` configs
- rotated models via `SpinQuant`
- weight-only quantization
- `quantize.backend: qlip`
- a producer that emits `mask + dense_weight + xtx`

At the moment, `SparseGPT` is the only producer in this repository that emits the full required bundle.
That is an implementation fact, not a design requirement of `transform: obr`.

## Recommended First Integration Scope

The most pragmatic v1 is:

- only the `MLX.Sparse` path
- only rotated models
- only weight-side OBR
- only semi-structured `2:4` or `1:4` sparsity at first
- only `SparseGPT` mask generation at first
- only `SpinQuant` weight PTQ at first

That means:
- keep the existing `transform: spinquant`
- keep the existing calibration dataset semantics
- start from `configs/MLX.Sparse/.../spinquant_sparsegpt_*.yaml`
- use `emit_artifacts: [mask, dense_weight, xtx]` on `sparsify`
- point `transform: obr` at the producer with `artifacts_from: <step_name>`

This keeps the implementation narrow while making the artifact contract reusable by future pruning backends.

## Likely Repo Design Direction

At a high level, there are two plausible ways to integrate OBR:

### Option A: new joint step

Example:

```yaml
pipeline:
  - step: load
  - step: transform
  - step: joint_compress
  - step: materialize
  - step: eval
```

Pros:
- matches the algorithm more honestly
- one place owns mask generation, curvature collection, compensation, and final quantization
- cleaner runtime contract

Cons:
- larger pipeline change
- duplicates some existing `sparsify` and `quantize` logic unless refactored carefully

### Option B: implement OBR as a quantization backend that consumes sparsity artifacts

Example:

- `sparsify` still generates and stores mask + calibration stats
- `quantize.backend: obr_spinquant`
- `quantize` performs pruning compensation + quantization compensation + final quantization

Pros:
- smaller surface change
- easier to preserve the current pipeline order
- fits the current `MLX.Sparse` configs best

Cons:
- `quantize` starts owning some pruning-specific logic
- requires `sparsify` to stop being "fire and forget"

For this repository, **Option B is probably the best first implementation**.
It keeps the current operator flow intact while still letting OBR own the joint compensation logic.

## Concrete Requirements for a v1 OBR Backend

The backend will need to do the following per eligible linear module:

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
- whether compensation was pruning-only or pruning+quantization

## Key Implementation Risks

### Runtime ownership

If `sparsify` still zeroes weights immediately, OBR loses access to the pre-compensation rotated tensor.
We need a clear ownership rule for:
- original rotated weights
- mask
- compensated sparse weights
- final quantized weights

### Calibration reuse

OBR and `SparseGPT` both depend on activation statistics.
We should avoid a design that calibrates once for mask generation and again for compensation if the same signal can be shared.

### Semi-structured semantics

For `2:4`, the mask semantics must survive compensation.
OBR should only compensate onto the retained entries; it must not "resurrect" pruned positions.

### Quantizer mismatch

The public OBR code mixes OBR compensation with RTN/GPTQ-style quantization flows.
Our first implementation must choose one clear target:
- match our current `SpinQuant` weight quantizer semantics
- or add a GPTQ-style OBR path separately

For this repo, matching the current `SpinQuant` weight quantizer first is the safer starting point.

## Proposed v1 Mental Model for This Repo

The simplest way to think about OBR here is:

- `SpinQuant` gives us the rotated basis
- `SparseGPT` gives us the mask
- OBR takes the rotated weights, the mask, and calibration curvature
- OBR reconstructs better surviving weights before quantization
- the final quantizer is still our existing weight PTQ

In other words, for our codebase OBR is best understood as:
- not a new rotation method
- not a new pruning mask generator
- not necessarily a new low-level quantizer
- but a **second-order reconstruction layer inserted between the current sparsity and quantization machinery**

## Suggested Next Implementation Step

Before writing the main algorithm, the first engineering step should be a small refactor:

1. Make `sparsify` capable of exposing full masks in runtime state.
2. Decide where the OBR calibration / Hessian artifact lives.
3. Choose whether OBR ships as:
   - a new quantization backend, or
   - a new joint step
4. Add one narrow config target:
   - `SpinQuant`
   - `SparseGPT 2:4`
   - weight-only `W4`
   - one `MLX.Sparse` Llama config

That is enough to get a first end-to-end OBR prototype without broadening the design prematurely.
