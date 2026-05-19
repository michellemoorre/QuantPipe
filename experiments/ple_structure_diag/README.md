# PLE Structure Diagnostics

Standalone diagnostics for Gemma 4 `embed_tokens_per_layer`.

The first version is intentionally tensor-only: it does not run the model and it
does not implement PQ. It answers whether the PLE table has useful structure for
codecs such as:

```text
E[v, l, c] ~= B[v, c] + Delta[v, l, c]
Delta[v, l, c] ~= A[v, r] T[r, l, c]
```

The default runner writes reports under:

```text
/workspace/logs/ple_diag/gemma4_e2b/mvp
```

Run in TheStage/container:

```bash
bash scripts/run_gemma4_e2b_ple_structure_diag.sh
```

Useful knobs:

```bash
OUTPUT_DIR=/workspace/logs/ple_diag/gemma4_e2b/test \
BLOCK_SIZE=2048 \
SHARED_RANKS=64,128,256,512,1024 \
GAUGE_ALPHAS=1.5,2.0 \
bash scripts/run_gemma4_e2b_ple_structure_diag.sh
```

