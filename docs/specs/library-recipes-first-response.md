# Response: Library + Recipes First

This is a reader-side response to `library-recipes-first.md`. The goal is not to
rewrite that document but to mark which parts feel load-bearing, which parts
quietly add a second framework on top of the first one, and what a lighter
version of the same move would look like.

## What the original document gets right

- **Experiment honesty (P0, items 1–3).** Strict config validation, fixing
  `sparsify.materialized`, and killing hidden defaults (`weights_only`,
  `apply_r2`, `apply_r4`, `residual_mode`, `quantization_mode`, `calibration`)
  are pure bug fixes. They do not depend on any architectural reshuffle and can
  ship as their own wave. Right now the document bundles them with the
  library/recipe split, which slows them down.
- **Rename `transform.method: spinquant` → `rotate`.** The current primitive
  lies about what it does. Pure rename, cheap, removes real confusion between
  QuaRot-style basis setup and full SpinQuant.
- **Rename `train` → `optimize` with a temporary alias.** Matches what the step
  already does (QLIP adapters, rotation optimization, not just task-loss
  fine-tuning) and matches QLIP-style trainable algorithms.
- **QLIP alignment framing.** Attach managers → configure → optimize →
  materialize is the right mental model and fits what the code already does
  with `PostTrainingQuantization.setup_model`, `AdapterManager`, and the
  pruning manager path.

These pieces should land regardless of whether the rest of the proposal is
accepted.

## Where the document itself becomes heavy

### 1. `quantize(mode=runtime)` vs `quantize(mode=finalize)`

This is the single most expensive idea in the spec. It doubles the meaning of
each step and forces every YAML to carry a second lifecycle axis.

In practice there is already a natural separator: **everything before
`materialize` is runtime, `materialize` is the only finalizer.** No live
pipeline currently needs "finalize quantization first, then keep optimizing".
SpinQuant, SpinSparse, and SpinJoint — which the document itself names as the
main motivator — do not use this mode either. Their shape is:

```
transform(rotate, trainable=true) → quantize/sparsify (attach) → optimize → materialize
```

and `materialize` is the single finalization point.

Proposal: **do not introduce `mode:` at all.** Adopt the convention
"`quantize` and `sparsify` always attach runtime context; finalization happens
only in `materialize`" and enforce it in validation. If a future method
genuinely needs finalize-before-optimize, extend then. This is consistent with
the document's own opening line ("not a perfect long-term framework").

### 2. `compress` as a generic dispatcher step

`compress.method=obr` is a second top-level step that parallels the entire
rest of the pipeline. The indirection is not free:

- a new `pipeline/steps/compress.py` dispatcher
- a new `pipeline/compression/` package with `common.py`
- a recipe registry
- a pressure gradient that says "anything paper-shaped goes here"

The document itself flags that last point as a hazard, then creates the slot
that produces it.

A lighter alternative that keeps the same separation of concerns:

- For **OBR, QEP, ADMM**: let the step be named after the method
  (`step: obr`, `step: qep`, `step: elsa_admm`). Implementation lives in
  `pipeline/steps/obr.py` and reuses `pipeline/sparsity/*`,
  `pipeline/quantization/*`, `pipeline/transforms/rotations.py` as library
  code. No generic `compress` wrapper.
- Even lighter: a recipe is just a script under `scripts/recipes/obr.py` that
  calls into the library and writes artifacts into `runs/`. YAML is not
  mandatory for a method that changes every two days. Promote to a proper step
  only once the method stabilizes.

This keeps the recipe/primitive distinction the document wants, but removes
the dispatcher abstraction that wants to grow.

### 3. Spin-family placement

The document eventually says the right thing — "strongest case for keeping the
implementation in stable primitives" — but earlier sections (the `Recipes`
examples list, and the framing around `compress`) leave room to read
SpinSparse / SpinJoint as recipe candidates. That ambiguity should be removed.

Fixed position: **SpinQuant, SpinSparse, SpinJoint stay on primitives.** Their
canonical shape is `transform(rotate, trainable=true) → (quantize|sparsify
attach) → optimize → materialize`. `compress` (if it exists at all) never
touches them.

### 4. New package layout `pipeline/optimization/` + `pipeline/compression/`

Two new packages, each with its own `common.py` and dispatcher, plus a method
registry, is exactly the weight the document rhetorically rejects. With one
real compression method today (OBR), there is no package to create — that is
just `pipeline/steps/obr.py`. Promote to a package when there are ≥2 methods
with concretely shared code, not preemptively.

### 5. P0 "split baseline and runtime semantics"

This item is P0 only if the `mode=runtime|finalize` idea is accepted. If we
drop that (see point 1), the item disappears, and the P0 list becomes cleanly
about config honesty rather than architecture.

## Minimum viable plan

In order, without large refactors:

1. **Strict per-step / per-method config validation.** Registry-level
   whitelists, unknown keys reject. Cheapest and highest leverage P0.
2. **Remove hidden defaults** for `weights_only`, `apply_r2`, `apply_r4`,
   `residual_mode`, `quantization_mode`, `calibration`. Research-grade configs
   must state them explicitly; the pipeline fails loudly otherwise.
3. **Fix `sparsify.materialized` semantics** so runtime state and artifact
   metadata agree.
4. **Rename `transform.method: spinquant` → `rotate`** with a temporary alias.
5. **Rename `train` → `optimize`** with a temporary alias.
6. **Stop.** Observe. If (1)–(5) resolve the pain, no further architectural
   move is needed. If OBR / QEP genuinely need their own step, add it as a
   named step (`step: obr`), not as `compress.method=obr`.

What falls away under this plan:

- `compress` as a dispatcher
- `quantize/sparsify (mode=runtime|finalize)`
- new `pipeline/optimization/` and `pipeline/compression/` packages
- implicit pressure for Spin-family to drift into recipes

The document's spirit survives. The framework-shaped scaffolding does not.

## Small points

- `transform.quarot_basis.family: quarot` — redundant until a second `family`
  actually exists. Introduce "family" the day a non-QuaRot basis lands.
- "Sequential vs Parallel SparseGPT/Wanda" is really one line in the strict
  validation story (`calibration` must be explicit). It does not deserve a
  standalone section.
- "Known Current Hazards" and "Highest Priority Changes" overlap ~70%. Merge
  into a single prioritized list to avoid reading the same concern twice.

## Open questions for discussion

1. Is there any real method on the near-term roadmap that needs
   finalize-before-optimize for `quantize` or `sparsify`? If not, the
   `mode=` axis should not exist yet.
2. For OBR specifically: does it want YAML-driven invocation as a pipeline
   step, or is a recipe script that imports the library enough for the
   current research cadence?
3. Is `compress` meant to be the long-term home for paper methods, or a
   holding pen until methods stabilize and get promoted back to primitives?
   These two readings imply very different amounts of machinery.
