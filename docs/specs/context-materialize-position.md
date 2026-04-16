# Context + Materialize — Current Position

This note captures where the discussion around `library-recipes-first.md` has
landed after several rounds of pushback. It is not a replacement for that
document, nor a final spec. It is a snapshot of the shared mental model we
converged on, plus the open questions we have not resolved yet.

## Starting positions

**Original proposal (`library-recipes-first.md`)** introduced a
`quantize(mode=runtime)` vs `quantize(mode=finalize)` axis, a new
`compress` dispatcher step, and separate `pipeline/optimization/` +
`pipeline/compression/` packages.

**First response (`library-recipes-first-response.md`)** pushed back that this
was too heavy: proposed dropping the `mode:` axis, replacing `compress` with
either per-paper step kinds or scripts, and keeping magnitude-style primitives
as immediate-bake.

**After two rounds of critique**, two of those counter-proposals turned out to
be wrong:

- "N new step kinds per paper" is strictly more frameworky than one
  `compress.method=*` dispatcher in this repo's config contract
  (`pipeline/config.py`, `pipeline/steps/__init__.py`). Retracted.
- "Scripts as the default home for recipes" loses the pipeline's audit trail
  (resolved config snapshot, manifest, per-step metrics, uniform run layout
  via `pipeline/runner.py`). Retracted — scripts stay as a temporary escape
  hatch, not a trajectory.
- "`materialize` is the only finalizer, full stop" was too strong in the
  abstract. Softened and then re-strengthened after looking at how qlip
  actually models this (see below).

## The converged position

### Primitives are contexts; `materialize` is the canonical tie-off

The cleanest mental model — and the one that matches how qlip itself is
already designed — is:

- **`sparsify`, `quantize`**: attach runtime context (managers, adapters,
  mask buffers, fake-quant wrappers) to modules. State lives on the model
  until removed.
- **`optimize`**: iteratively tunes whatever trainable parameters live in
  the attached contexts (trainable rotations, mask logits, quantizer scales,
  ADMM auxiliary state).
- **`materialize`**: removes managers, bakes runtime state into plain
  weights, writes the canonical artifact. It is the single boundary where
  "model with active managers" becomes "model as a serialized artifact".
- **`transform`**: different category — exact, irreversible structural
  weight math (rotations, `fuse_norms`). Not context-based. See below.

This is not a new architecture; it is what qlip already does. `PruningManager`,
`QuantizationManager`, `AdapterManager` are all designed to be attached,
optionally trained through, and removed with a bake step. The current local
pipeline dropped out of this contract in a few places (notably
`pipeline/sparsity/magnitude.py` applies masks directly to weights instead of
routing through `PruningManager`), which is what produced the
`sparsify.materialized: false` dishonesty in the first place. The fix is
returning to the qlip-native shape, not inventing a new one.

### Why the "one `mode:` axis" idea is not needed

Under the context model, there is no per-step ambiguity to resolve:

- `quantize` always attaches. Full stop.
- `sparsify` always attaches. Full stop.
- Before `materialize`, modules carry active managers; after `materialize`,
  they do not.

`eval` runs on whatever state is currently on the model — which is fine,
because fake-quant eval and materialized-weight eval must agree numerically
by construction. We will add this equality as a CI invariant (see open
questions).

### `transform` is not a context — and that is by design

`transform(method=rotate, fuse_norms=true)` does exact, irreversible weight
math:

- rotations on Linear weights (QuaRot-style basis) — math-preserving rewrite.
- RMSNorm absorption into following Linear — the norm module is replaced
  with identity; the norm scale is folded into weights.

There is no "runtime representation" to attach — rotating weights by an
orthogonal matrix is algebraically the same model; fused norms cannot be
expressed as an adapter without wasteful compute. `transform` is the step
that does this kind of math immediately.

**Resolution**: `transform` keeps its immediate-rewrite character. It is not
an "honest exception" to the context rule — it is operating at a different
layer (structural / irreversible weight math) than `sparsify`/`quantize`
(parameterized simulation). `fuse_norms` stays in `transform`.

The one wrinkle: trainable rotations (SpinQuant-family) do attach adapter
state on top of the immediate rewrite. In that case `transform(method=rotate,
trainable=true)` does both — immediate basis rewrite of non-trainable parts,
plus an attached rotation adapter for trainable parts. This is already how
the current `spinquant_runtime.py` works conceptually; we just name it
honestly.

### Manager composition order is a research knob, not a fixed contract

Originally flagged as a risk: with rotation adapter + sparsity mask +
fake-quant wrapper all active simultaneously, the forward-pass composition
order matters and a wrong order is a silent numerical bug.

Resolution: **ordering should differ per method, and in some cases per
layer**. Different orderings are literally different formulas, and finding
the right order for a given layer type is part of the research itself
(e.g., whether to quantize before or after applying the rotation; whether
to apply sparsity mask before or after quantization in the forward).

Therefore:

- Do not enforce a single global forward-composition order.
- Do expose ordering as part of the recipe / method config.
- Do validate that the ordering specified in config is actually realized at
  attach time (no silent reordering by the manager registry).
- Do log the realized order into the per-step config snapshot for audit.

This reframes ordering from "contract to lock down" to "knob to research
over."

### `compress` step stays as a single dispatcher

Given the pipeline's step-registration cost (`STEP_REGISTRY`, loader schema,
runner config/metrics handling), **one `compress` step with `method=obr|qep|
elsa_admm` is cheaper than N per-paper step kinds**.

Each recipe method under `compress` is free to own its internal phase
structure, but it should still:

- attach its own managers during the step;
- let `materialize` remove and bake them through the universal path;
- write per-step config and artifacts through `StepArtifacts` so the audit
  trail stays uniform.

This is still the open question (see below).

## Open questions

These were left explicitly unresolved in the last round.

1. **`materialize` as dispatcher for method-specific bake.** Under the
   context model, `materialize` becomes aware of some method-specific
   finalization (fuse trained rotations, set up SpinQuant online R3/R4,
   OBR-specific bake). The alternative is that each method's manager owns
   its own `remove(bake=True)` path and `materialize` is a thin loop over
   active managers. Not decided. The latter is cleaner if qlip's manager
   API already supports it.

2. **SpinQuant `materialize` internals.** For SpinQuant-family,
   `materialize` needs to (a) fuse trained R1/R2 into Linear weights, and
   (b) leave online R3/R4 as runtime adapters. This is concrete and known,
   but the exact split between "what qlip's `AdapterManager.remove()` can
   do" and "what needs our own code" has not been audited.

3. **`PruningManager.remove()` semantics in qlip.** Does it already support
   bake-vs-discard? If yes, our `materialize` for sparsify is a one-liner.
   If not, this is work inside qlip, not in the pipeline. Not checked yet.

4. **CI invariant `eval(runtime) == eval(materialized)`.** Proposed as a
   hedge against silent divergence between fake-quant forward and baked
   weights. Mechanics not designed yet. Probably belongs in a per-recipe
   test, not as a global pipeline gate.

## What this changes vs current code

Highest-impact rework to get the pipeline back into the context model:

- `pipeline/sparsity/magnitude.py`: stop writing `module.weight.data =
  weight * mask` directly. Route through `PruningManager.setup_modules(...,
  mask_overload="unstructured")` like SparseGPT does. This fixes the
  `sparsify.materialized: false` lie at the root.
- `pipeline/steps/sparsify.py`: all methods leave active managers on the
  model; `materialize` is the only point that bakes.
- `pipeline/steps/quantize.py`: same shape — attach only. Currently the
  baseline PTQ path already mostly does this through QLIP's `setup_model`;
  just needs the manager to stay attached rather than being implicitly
  finalized.
- `pipeline/steps/transform.py`: unchanged in spirit. `fuse_norms` stays
  here, rotation basis rewrite stays here. Trainable rotations also attach
  an adapter.
- `pipeline/steps/materialize.py`: grows into the canonical bake step.
  Walks active managers and removes-with-bake. Method-specific bake (open
  question #1) either lives here as a small dispatch or behind uniform
  manager API.
- Rename `transform.method: spinquant` → `rotate` (with temp alias).
- Rename `train` → `optimize` (with temp alias).
- Strict per-step / per-method config validation with no hidden defaults
  (`weights_only`, `apply_r2`, `apply_r4`, `residual_mode`,
  `quantization_mode`, `calibration`).

What does **not** happen:

- No `mode=runtime|finalize` axis on `quantize` / `sparsify`.
- No N per-paper top-level step kinds. `compress.method=*` is the single
  dispatcher.
- No forced global forward-composition order for manager stacks — order is
  a method-level / layer-level knob.
- No `scripts/recipes/*` as the default trajectory; reserved for
  in-flight research that has not stabilized yet.

## Where Spin-family lands

Canonical shape, unambiguous:

```
load
transform(method=rotate, trainable=true, fuse_norms=true)
sparsify(...)    # optional — attaches mask context
quantize(...)    # optional — attaches fake-quant context
optimize(...)    # trains rotations / masks / scales against chosen objective
materialize
eval
```

Spin-family (SpinQuant, SpinSparse, SpinJoint) all live on these primitives.
They are not `compress` recipes and are not expected to move there.

## Where paper recipes land

`compress.method=obr`, `compress.method=qep`, `compress.method=elsa_admm`:
one `compress` step, internal phase structure owned by each method, uniform
artifact emission through `StepArtifacts`, finalization through the same
`materialize` boundary.

## Summary

The honest framing of the final position is:

- **`materialize` is the canonical tie-off boundary for runtime-context
  state.** Managers attach during `sparsify` / `quantize`, are optionally
  tuned by `optimize`, and are removed/baked by `materialize`.
- **`transform` is its own thing** — exact structural weight math, done
  immediately. Trainable rotations additionally attach an adapter on top.
- **Ordering of managers in the forward pass is a research knob**, not a
  fixed contract.
- **`compress` exists as a single dispatcher step** for paper-level recipes
  that do not fit the primitive path.
- **Scripts are an escape hatch, not a default.**

This is meaningfully lighter than the original spec (no `mode:` axis, no
per-paper step kinds, no parallel optimization/compression packages) and
meaningfully stricter than the current code (no manager-bypassing
primitives, no hidden finalization inside non-`materialize` steps).
