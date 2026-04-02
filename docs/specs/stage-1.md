# Model Research — Minimal Design (v1)

## 1. Goal

Build a clean, reproducible research framework for studying quantization methods on LLMs.

**Execution backend:** TheStage + QLIP Quantization API

**Current milestone:**
- Reproduce baseline results for:
  - FP16 model
  - Plain PTQ (via QLIP)
- Dataset: WikiText-2
- Model: Llama-3.2-1B
- Metrics: Perplexity

SpinQuant and other training-based methods are **out of scope for this stage**.

---

## 2. Core Design

A run is defined as an **ordered sequence of steps**.

Supported step types:

- `load`
- `prepare`
- `train`
- `quantize`
- `eval`

Each step:
- references a named config (`use`)
- has a unique instance name (`name`)
- operates on a shared mutable runtime state

---

## 3. Run Config

### Example

```yaml
run:
  name: llama1b_ptq_baseline
  seed: 42

pipeline:
  - step: load
    name: load_model
    use: llama_1b_bf16

  - step: eval
    name: fp16_eval
    use: wiki_eval

  - step: quantize
    name: ptq
    use: plain_ptq_w4a8

  - step: eval
    name: ptq_eval
    use: wiki_eval
````

---

## 4. Component Configs

### 4.1 Load

```yaml
load:
  llama_1b_bf16:
    kind: hf_causal_lm
    hf_id: meta-llama/Llama-3.2-1B
    dtype: bfloat16
    device: cuda
```

---

### 4.2 Quantize (QLIP-backed PTQ)

```yaml
quantize:
  plain_ptq_w4a8:
    backend: qlip
    method: ptq
    quantization_mode: dynamic
    exclude_lm_head: true

    data:
      dataset: wikitext2-raw
      split: train
      n_samples: 512
      seq_len: 2048
      sample_mode: joined_random_windows

    weights:
      type: int
      n_bit: 4
      symmetric: true
      granularity: per-channel

    activations:
      type: int
      n_bit: 8
      symmetric: true
      granularity: per-token
```

---

### 4.3 Eval

```yaml
eval:
  wiki_eval:
    data:
      dataset: wikitext2-raw
      split: test
      seq_len: 2048
      sample_mode: joined_chunks

    activations:
      dump: true
      layers: []

    metrics:
      perplexity: {}
      activations_match:
        reference: runs/llama1b_fp16_baseline/steps/fp16_eval/activations
        align_basis: residual_r1
        max_abs_diff: 0.1
        mean_abs_diff: 0.002
        require_all_layers: true
```

---

## 5. Step Semantics

### `load`

* Loads HF model + tokenizer
* Moves to target device
* Initializes runtime state

### `quantize` (QLIP integration)

* Delegates quantization to **QLIP Quantization API**

* Internally mapped to:

  1. QLIP config construction
  2. Calibration dataset binding
  3. Quantization execution
  4. Model replacement in runtime state

* Output:

  * Quantized model replaces `state["model"]`
  * QLIP artifacts (optional) stored under step directory

### `eval`

* Runs deterministic forward pass
* Computes metrics
* Optionally dumps activations
* Supports multiple dataset batching modes:
  * `random_rows` for row-wise sampling
  * `joined_random_windows` for SpinQuant-like calibration where all rows are joined first and then random contiguous windows are sampled from the token stream
  * `joined_chunks` for WikiText-style perplexity evaluation where all rows are joined first and then split into contiguous token windows
  * `n_samples` is optional in `joined_chunks`; when omitted, eval uses all full `seq_len` windows available in the joined corpus

---

## 6. Runtime State

```python
state = {
  "model": model,
  "tokenizer": tokenizer,
  "device": device,
  "objects": {},   # adapters, auxiliary params
}
```

---

## 7. QLIP Integration Layer

A thin adapter must be implemented:

```python
def run_qlip_quantization(model, tokenizer, config, dataloader):
    """
    Translates internal quantize config → QLIP API calls.
    Returns quantized model.
    """
```

### Responsibilities

* Map config → QLIP API:

  * weight quant params
  * activation quant params
  * calibration dataset
* Wrap model into QLIP-compatible format (if required)
* Execute quantization
* Return quantized model (torch module)

### Constraints

* No QLIP-specific logic leaks into pipeline layer
* All QLIP usage isolated in adapter
* Future methods (SpinQuant) can bypass or extend this

---

## 8. Artifacts

```text
runs/<run_name>/
  config.yaml
  metrics.json
  manifest.json
  logs.txt
  steps/
    <step_name>/
      metrics.json
      data_snapshot.json
      activations/
        *.safetensors
        meta.json
      qlip/                  # optional
        config.json
        logs.txt
```

---

## 9. Metrics

```json
{
  "fp16_eval": {
    "perplexity": 6.91
  },
  "ptq_eval": {
    "perplexity": 7.23
  }
}
```

---

## 10. Activation Dump Format

### Directory

```text
activations/
  layer_00_mlp.safetensors
  layer_01_mlp.safetensors
  meta.json
```

### `meta.json`

```json
{
  "schema_version": 1,
  "run_name": "llama1b_ptq_baseline",
  "step_name": "ptq_eval",
  "model": "meta-llama/Llama-3.2-1B",
  "data": {
    "dataset": "wikitext2",
    "split": "validation",
    "n_samples": 8,
    "seq_len": 2048
  },
  "axes": ["sample", "token", "hidden"],
  "layers": {
    "layer_00_mlp": {
      "shape": [8, 2048, 4096],
      "dtype": "float16",
      "module": "model.layers.0.mlp"
    }
  }
}
```

---

## 11. Activation Match

```yaml
metrics:
  activations_match:
    reference: runs/<run>/steps/<step>/activations
    align_basis: residual_r1
    max_abs_diff: 0.1
    mean_abs_diff: 0.002
    require_all_layers: true
```

Output:

```json
{
  "layers": {
    "layer_00_mlp": {
      "max_abs_diff": 1.4e-5,
      "mean_abs_diff": 3.2e-7
    }
  },
  "compared_layer_count": 1,
  "missing_in_reference": [],
  "missing_in_current": []
}
```

---

## 12. Config Resolution

Two levels:

### 1. Source configs (`configs/`)

* reusable presets

### 2. Resolved config (saved in run)

* fully expanded
* includes QLIP-ready parameters

---

## 13. Reproducibility

Each run must fix:

* global seed
* dataloader seed
* dataset sampling

Additionally:

* save resolved config
* save git commit hash
* save environment metadata

### `manifest.json`

```json
{
  "git_commit": "...",
  "git_dirty": false,
  "seed": 42,
  "timestamp": "...",
  "python": "...",
  "torch": "...",
  "cuda": "..."
}
```

---

## 14. Data Determinism

Each step materializes:

```text
steps/<step_name>/data_snapshot.json
```

Ensures:

* identical calibration data for QLIP
* reproducible activation dumps
* stable evaluation

---

## 15. Scope (v1)

Must implement:

* load HF model
* FP16 perplexity eval
* QLIP-backed PTQ (W4A8)
* eval with:

  * perplexity
  * activation dump
* activation_match metric

Must validate:

* FP16 baseline reproducibility
* PTQ degradation vs baseline
* QLIP integration correctness

---

## 16. Next Step (v2)

* introduce `prepare` + `train`
* implement SpinQuant (non-QLIP path or hybrid)
* extend quantization backend abstraction
* integrate with layer_research
