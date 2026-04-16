# Library + Recipes First

## Goal

This note fixes the next architectural move for the repository.

The goal is not to design a universal compression framework.
The goal is to make the repo easier to use for fast research iteration while moving it closer to the actual QLIP ecosystem it will later join.

Important clarification:
- QLIP is the conceptual reference, not a requirement to mirror its package structure or API 1:1
- we should align with its lifecycle ideas, not force perfect implementation symmetry prematurely

## Main Decision

We keep two layers:

1. A small reusable library layer for:
   - model loading
   - datasets and token batching
   - evaluation
   - rotation and other exact transforms
   - quantization and sparsity attachment helpers
   - optimization helpers
   - artifact writing

2. A recipe layer for paper-level procedures.

The library layer should stay stable.
The recipe layer is allowed to evolve quickly.

Important constraint:
- do not build a second generic framework on top of the first one
- add new abstraction only when at least two real methods need the same contract

## What QLIP Already Looks Like

This note is based on the public API available on the current instance:
- `qlip.core==0.2.2`
- `qlip.algorithms==0.2.0`

The current QLIP mental model is not "step X produces a final model".
It is mostly "attach optimization objects to a live model, run passes, then optionally remove or fuse them".

Observed public contracts:
- `QuantizationManager.setup_modules(...)`
- `QuantizationManager.make_param_groups(model)`
- `QuantizationManager.extend(...)`
- `QuantizationManager.remove(...)`
- `PruningManager.setup_modules(...)`
- `PruningManager.extend(...)`
- `PruningManager.remove(...)`
- `OptimizationNode.enable(value)`
- `enable_degradations(module, value)`
- `LayerwiseOptimization(...)`
- `LayerwiseDistillation(...)`
- `BiasCorrection(...)`

This matters because it means the repo should align with:
- attached managers and adapters
- optional trainable parameter groups
- optional layerwise post-train procedures
- optional final materialization

not with a rigid assumption that every compression step must immediately produce final plain weights.

The intended use here is conceptual:
- align to manager-oriented lifecycle
- align to explicit optimization state
- align to optional bake/export boundaries

not:
- copy QLIP package topology into this repo
- force every local abstraction to be named exactly like a QLIP abstraction

## What OneCompression Reinforces

`OneCompression` is useful here not as a target architecture, but as a second data point from a real research codebase.

Useful signals from that repo:
- it keeps a stable orchestrator (`Runner`) while method-specific complexity lives in quantizers, pre-process modules, post-process modules, and runner-method helpers
- QEP is implemented as an explicit sequential layerwise procedure, not as a generic flag on a primitive step
- orchestration variants such as chunked calibration and error propagation live in dedicated modules instead of hiding inside one giant generic step
- rotation preprocessing is treated as its own concern that can save a rotated artifact and then hand control back to the ordinary quantization flow
- typed config and result objects (`QEPConfig`, `QuantizationResult`, post-process base classes) keep method-specific state explicit

This reinforces several choices in this note:
- keep the public step vocabulary small
- keep `rotate` honest as a transform or preprocessing primitive
- treat QEP-like methods as recipe-shaped step modules
- keep orchestration variants explicit instead of burying them in hidden branches
- prefer explicit runtime payloads and method configs over ad hoc private-state inference

## QLIP-Native Repository Model

Target mental model:
- `transform` attaches exact rewrites or trainable parameterizations
- `quantize` attaches quantization-side managers, quantizers, or adapters
- `sparsify` attaches pruning-side managers or performs an explicit one-shot sparse rewrite
- `optimize` runs iterative optimization over explicit parameters, parameter groups, or layerwise post-train procedures
- `materialize` removes managers, bakes parameterizations, or exports plain artifacts when needed
- `eval` can run on either runtime-managed state or materialized state

This is close to QLIP already:
- PTQ uses `setup_model` and then `configure_model`
- SmoothQuant explicitly switches between equalization and quantization phases
- LSQ exposes trainable quantization parameters through manager param groups
- SparseGPT attaches a pruning manager and expects calibration through forward passes
- post-train utilities already exist as context-manager-style optimization procedures

## Public Step Vocabulary

Target step vocabulary:
- `load`
- `transform`
- `quantize`
- `sparsify`
- `optimize`
- `materialize`
- `eval`

Do not add a generic `compress` step now.

Reason:
- QLIP does not center its API around a generic "compress dispatcher"
- a dispatcher plus registry plus parallel package tree is more framework weight than we currently need
- the repo already has a stable top-level step system; multiplying step vocabularies now would increase drift, not reduce it

If a paper method does not fit the primitive path honestly:
- start as a method-specific step module
- promote shared orchestration only after at least two methods need the same abstraction

## Naming Fix

The current `transform(method=spinquant)` name is misleading.

In practice that primitive is a rotation setup closer to `QuaRot`-style basis transformation than to the full `SpinQuant` method.

Current:
- `transform.method: spinquant`

Target:
- `transform.method: rotate`

Suggested shape:

```yaml
transform:
  quarot_basis:
    method: rotate
    fuse_norms: true
    trainable: false
    basis:
      r1:
        mode: hadamard
      r2:
        enabled: true
        mode: hadamard
    runtime:
      residual_mode: weights
      apply_r4: true
```

This makes the primitive honest:
- it rotates
- it may expose trainable matrices
- it does not claim to be the whole paper

## Method Mapping

### QuaRot-style baseline

Use:
- `load`
- `transform(method=rotate, trainable=false)`
- optional `sparsify`
- optional `quantize`
- optional `materialize`
- `eval`

`materialize` is not required for every baseline path.
Some current baseline configs already evaluate directly after `quantize`.

### Spin-family methods

`SpinQuant`, `SpinSparse`, and `SpinJoint` should stay on the primitive path.

They are one family built on top of:
- the same rotation primitive
- the same trainable matrix state
- different optimization objectives

Canonical shape:
- `load`
- `transform(method=rotate, trainable=true)`
- optional `quantize`
- optional `sparsify`
- `optimize`
- optional `materialize`
- `eval`

In this path:
- pre-optimization `quantize` means attach quantization-side runtime context
- pre-optimization `sparsify` means attach sparsity-side runtime context
- `materialize` is the export or bake boundary, not the only place where evaluation becomes possible

#### SpinQuant

Canonical meaning:
- rotate with trainable matrices
- attach quantization-side runtime state
- optimize against a quantization-aware objective
- optionally materialize the final state afterward

#### SpinSparse

Canonical meaning:
- rotate with trainable matrices
- attach sparsity-side runtime state
- optimize against a sparsity-aware objective
- optionally materialize the final state afterward

#### SpinJoint

Canonical meaning:
- rotate with trainable matrices
- attach both quantization and sparsity runtime state
- optimize against a joint objective
- optionally materialize the final state afterward

### OBR / QEP / Elsa

These methods should be treated as recipes first, not as new primitives.

Initial home:
- a method-specific step module such as:
  - `pipeline/steps/obr.py`
  - `pipeline/steps/qep.py`
  - `pipeline/steps/elsa_admm.py`

This means:
- they can have their own top-level step names
- they still reuse the stable library layer underneath
- they do not justify a generic `compress` dispatcher

They should reuse the stable library layer:
- transforms
- quantization helpers
- sparsity helpers
- optimize helpers
- artifact writing

Why this is the right initial shape:
- `OneCompression` implements QEP as a sequential layerwise orchestration procedure, not as a small variation on baseline PTQ
- these methods have their own internal sequencing and artifact needs
- they benefit from dedicated codepaths more than from squeezing extra semantics into `quantize` or `optimize`

Do not add a generic `compress` abstraction just for them yet.

## `train` Becomes `optimize`

The public step name should move from `train` to `optimize`.

Reason:
- the step is no longer only about task-loss fine-tuning
- future methods may optimize rotations, masks, quantizer scales, or auxiliary ADMM state
- QLIP already has trainable quantization and layerwise post-train procedures that fit `optimize` much better
- the migration should cut over to the new name rather than preserving long-lived aliases

`optimize` should be able to work with:
- explicit parameter name selectors
- manager-provided param groups such as `QuantizationManager.make_param_groups(model)`
- layerwise post-train procedures such as `LayerwiseOptimization`
- hybrids of the above in one step
- explicit objective configuration

Flexibility is required here.
Do not optimize this contract for only one source of trainables.

## Step Semantics

### `transform`

Meaning:
- exact rewrites
- structural parameterization
- registration of trainable auxiliary tensors

Examples:
- layer norm fusion
- rotation basis setup
- trainable rotation parameter registration

### `quantize`

Meaning:
- attach quantization-side runtime objects to the live model
- run quantization calibration if the algorithm needs it
- expose manager state and parameter groups if available

Typical QLIP-aligned outputs:
- manager or managers
- quantization metadata
- optional param groups
- artifact paths

Do not introduce `mode=runtime|finalize` now.
That adds a second lifecycle axis before any real method needs it.

### `sparsify`

Meaning:
- either attach pruning-side runtime objects and run calibration
- or perform a one-shot explicit sparse rewrite when the method itself is immediate

The crucial rule:
- metadata must say whether weights are already materialized or still manager-controlled

This is where the current repo is wrong today.

### `optimize`

Meaning:
- iterative optimization against explicit objectives
- consumes trainable parameters, param groups, managers, or layerwise optimization contexts

This step should be QLIP-aware rather than SpinQuant-special-cased.

The minimum supported input families are:
- explicit named parameters
- manager-provided parameter groups
- layerwise optimization contexts
- mixed setups where auxiliary trainables and manager param groups coexist

### `materialize`

Meaning:
- optional bake or export boundary
- remove managers
- fuse scales
- drop parameterizations
- serialize plain state when needed

This should align with manager operations such as:
- `remove(...)`
- algorithm-specific fuse operations

It should not infer compression state primarily from private model attributes.

### `eval`

Meaning:
- evaluate either runtime-managed or materialized model state

This distinction matters because current baseline PTQ flows already evaluate without materializing first.

## Runtime Contract

Every step that changes optimization or compression state should record a small explicit runtime payload.

Minimum useful contract:
- `backend` or `method`
- `manager` or `managers`
- `param_groups` if available
- `materialized`
- `artifacts_dir`
- `state_path` if exported

For transform-side trainable parameterizations:
- trainable parameter names
- optional structured groups such as Stiefel-constrained subsets

For QLIP-aligned degradations:
- whether degradations are enabled
- whether the live model still contains `OptimizationNode` instances or equivalent runtime objects

The point is not to mirror all internal state.
The point is to stop guessing.

## Highest Priority Changes

### P0: Experiment Honesty

1. Add strict config validation for every step and method.
   - Today only `load` rejects unknown keys.
   - Research config typos can still be silently ignored.

2. Remove hidden research-critical defaults from serious configs.
   - `weights_only`
   - `apply_r2`
   - `apply_r4`
   - `residual_mode`
   - `quantization_mode`
   - `calibration`

3. Fix sparsity state semantics.
   - if a method already rewrites weights, record `materialized: true`
   - if a method leaves a live pruning manager attached, record `materialized: false`

4. Stop hiding quantization setup inside generic `train`.
   - the current train step can attach QLIP fake-quant internally
   - this makes YAML order misleading
   - the public fix is `optimize`

5. Formalize the runtime payload for quantization, sparsity, and transform state.
   - managers
   - param groups
   - materialization state
   - artifact paths

### P1: Naming and Lifecycle Cleanup

6. Rename the rotation primitive.
   - move from `transform.method=spinquant` to `transform.method=rotate`

7. Rename `train` to `optimize`.
   - migrate configs and code directly rather than carrying a long-lived alias

8. Make `materialize` optional but honest.
   - it is the canonical export and bake boundary
   - it is not the only valid precondition for evaluation

### P2: Reduce Coupling

9. Shrink `materialize` to a generic orchestration layer.
   - prefer manager removal and algorithm-specific helpers
   - avoid inspecting many private model attributes directly

10. Split the current rotation implementation.
   - hadamard math
   - structural rewrite logic
   - trainable runtime setup
   - bake/materialize logic
   should not all live in one file

11. Reuse QLIP post-train utilities when they already match the problem.
   - `LayerwiseOptimization`
   - `LayerwiseDistillation`
   - `BiasCorrection`
   - `enable_degradations`

## Sequential vs Parallel SparseGPT / Wanda

The old hardcoded sequential bug is not present in the same form anymore.

Current state:
- `sparsegpt` exposes `calibration`
- `wanda` exposes `calibration`

But the repo is still unsafe if configs rely on defaults.

Target policy:
- require `calibration` to be explicit in research-grade configs
- write it to step metadata

This is part of config honesty, not a separate architecture problem.

## Code Layout

Keep the current layout unless shared code proves otherwise.

Do not pre-create:
- `pipeline/optimization/`
- `pipeline/compression/`
- `pipeline/steps/compress.py`

Current likely additions:
- `pipeline/steps/optimize.py` as the new public step entry
- method-specific step modules when a paper path deserves first-class YAML integration
- small typed config or result helpers when a method carries non-trivial internal state
- shared helpers only where reuse is real

If recipe methods start to share concrete orchestration code later, then extract a common module.
Not earlier.

## What "Recipes First" Means Here

For new research methods, simpler than main-pipeline code is not only acceptable but desirable.

That means:
- shared utilities stay in the library
- unstable papers can still start as dedicated step modules
- promotion into stable step vocabulary happens only after the method stops changing rapidly

This is intentionally closer to:
- well-organized research recipes

than to:
- a universal compression DSL

## Immediate Implementation Order

1. Add strict per-method config validation.
2. Remove hidden research defaults from the important configs.
3. Fix `sparsify.materialized` semantics.
4. Introduce the explicit runtime payload contract.
5. Introduce `transform(method=rotate)` and migrate old configs gradually.
6. Introduce `optimize` as the public step name.
7. Stop attaching QLIP fake-quant inside generic `train`.
8. Make `materialize` manager-driven rather than private-attribute-driven.
9. Keep SpinQuant / SpinSparse / SpinJoint on the primitive path.
10. Implement OBR / QEP / Elsa as method-specific step modules, not as new generic framework machinery.

## Cutover Policy

This migration should be a hard cutover, not a long deprecation period.

Policy:
- do not keep `train` as a compatibility alias for long-term use
- do not keep `transform.method=spinquant` as a compatibility alias for long-term use
- remove or explicitly deprecate old `stage-1` and `stage-2` configs from the active repo surface

The old configs will still exist in git history.
They do not need to remain part of the living interface of the repository.

## Summary

The stable mental model should be:
- primitives stay small and honest
- lifecycle should look like QLIP: attach, calibrate or optimize, optionally materialize
- runtime state should record managers and param groups explicitly
- `optimize` is the right public name for trainable compression procedures
- recipe methods should reuse the library, not force a second framework into existence
- migration should prefer a clean cutover over long-lived aliases
