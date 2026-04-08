# Model Research - Stage 2.5 Cleanup Spec

## 1. Goal

Stage 2.5 is a focused cleanup pass between the structural stage-2 refactor and the next algorithmic work.

The goal is not to add a new compression method. The goal is to simplify the runtime contract around:

- model loading
- text preprocessing
- evaluation semantics
- quantization-specific model mutation

This cleanup is driven by two observations:

1. The current `load/eval` flow still contains too much hidden behavior.
2. Perplexity is now a secondary metric for most modern model families; the primary evaluation path is moving toward task metrics such as `MMLU` and `HellaSwag`.

Stage 2.5 should make the pipeline easier to reason about before adding more models such as future `Gemma` and `Qwen` variants.

---

## 2. High-Level Outcome

After Stage 2.5:

- `load` should be close to pure object loading.
- downstream steps should use `tokenizer` directly — no processor abstraction layer needed.
- hidden model mutation should be removed from `load`.
- `eval` should distinguish clearly between:
  - task evaluation (`lm_eval`)
  - debug / research perplexity
- perplexity should remain available, but should no longer drive the overall design.

This is a cleanup stage, not a benchmarking stage.

---

## 3. Key Observations

### 3.1 `load` currently does more than loading

Today `load` is responsible for more than one concern:

- loading the model and tokenizer
- mutating tied embeddings / `lm_head`
- storing derived runtime behavior in state

This makes it hard to tell from YAML what "load" actually means.

### 3.2 Image inputs are not needed

The pipeline targets text-only compression and evaluation.
`AutoProcessor` and processor-based text encoding are not needed.

`AutoTokenizer` is sufficient for all currently targeted model families including Gemma 3, which accepts plain `input_ids` from a tokenizer for text-only forward passes.

This means the `profile` concept can be removed entirely. There is no meaningful distinction between "causal_lm" and "multimodal_text" loading for this use case.

### 3.3 Tokenizer settings do not need to be configured per-model

Explicit tokenizer settings such as `add_bos_token`, `add_eos_token`, and `pad_token` in config were needed under `joined_chunks` evaluation because text was tokenized in chunks.

Under sliding-window evaluation, the full text is tokenized once as a single string. Default tokenizer behavior produces correct results without any overrides.

These settings can be removed from all configs.

### 3.4 Perplexity results depend strongly on protocol

There are two meaningfully different perplexity protocols:

- `sliding_window`: overlapping windows, loss counted only on newly introduced tokens. Correct autoregressive PPL, recommended by Hugging Face as the proper evaluation strategy.
- `blockwise`: non-overlapping fixed-length chunks, loss counted on all tokens. Poor approximation of true sequence probability. Used in papers such as SpinQuant for historical comparability.

These protocols produce significantly different numbers for the same checkpoint and are not comparable with each other.

For models with limited attention span (e.g. Gemma 3 with local attention window of 1024 tokens), `blockwise` with `seq_len=2048` produces broken results and should not be used.

### 3.5 `lm_eval` is now the primary evaluation path

The main operator-facing evaluation workflow should be task-based:

- `MMLU`
- `HellaSwag`
- future `lm_eval` tasks

Perplexity should not force complex abstractions onto the whole pipeline.

### 3.6 The current `profile` concept is too implicit

A single `profile` key currently influences:

- how the model is loaded
- how text is encoded
- which object is stored in runtime state
- which perplexity protocol is used

This is too much hidden behavior for one YAML field.
Stage 2.5 removes this field.

---

## 4. Design Decisions

### 4.1 `load` becomes a pure loading step

`load` should only:

- load the model
- load the tokenizer
- move the model to device
- store runtime handles
- write metadata

`load` should not:

- untie embeddings
- clone `lm_head`
- normalize the model for quantization
- silently change model semantics for later steps

### 4.2 Always use `AutoTokenizer`

The tokenizer loading route is:

- `AutoTokenizer.from_pretrained(hf_id)`
- no custom tokenizer settings unless a model-specific issue is proven

This works correctly for all currently targeted checkpoints. No `add_bos_token`, `pad_token`, or similar overrides are needed in config.

### 4.3 Downstream code uses `tokenizer` directly

The `profile`-based branching between tokenizer and processor is removed.
The runtime contract is simply:

- `state["tokenizer"]` — always present, always an `AutoTokenizer`

No `text_processor` abstraction layer is needed. The simplification comes from removing the multimodal path, not from wrapping it.

### 4.4 Quantization-specific model mutation belongs to `quantize`

Operations such as untying tied embeddings should move out of `load` and into the specific step that requires them.

For Stage 2.5 this means:

- if quantization requires detached `lm_head` weights, `quantize` performs that preflight explicitly
- the mutation is logged as part of quantization metadata

This keeps the mutation near the algorithmic reason it exists.

A useful side effect: the `fp16` baseline run will no longer silently untie embeddings, which was an unintended behavior in stage-2.

### 4.5 Perplexity should be explicit and narrow in scope

Perplexity remains useful, but only as:

- a debugging metric
- a parity metric for academic baselines

It should not define the generic evaluation architecture for all models.

Stage 2.5 therefore treats perplexity as a specialized evaluation mode, not as the default evaluation identity.

---

## 5. Target Runtime Contract

### `load` output

After `load`, runtime state should expose:

- `model`
- `tokenizer`
- `device`
- `model_id`

### `quantize` input assumptions

`quantize` should assume:

- it receives the original loaded model state
- if algorithm-specific model normalization is needed, it performs it itself

It should not depend on earlier hidden changes performed by `load`.

### `eval` input assumptions

`eval` should assume:

- it receives `model` and `tokenizer`
- it receives an explicit evaluation method
- for perplexity, it receives an explicit protocol

It should not infer evaluation semantics from hidden model-profile state.

---

## 6. Target Evaluation Semantics

### 6.1 Two primary evaluation methods

Stage 2.5 should treat evaluation as two clearly different categories:

- `lm_eval`
- `perplexity`

These solve different operator needs and should not be blurred together.

### 6.2 `lm_eval` is the default quality path

For current operator workflow, task metrics are the main signal:

- `hellaswag`
- `mmlu`

This is the path that should remain easiest to use and best supported.

### 6.3 Perplexity uses explicit protocols

The protocol must be specified explicitly in config. The two supported protocols are:

**`sliding_window`**

- full text joined and tokenized once
- overlapping windows of `max_length` tokens
- window advances by `stride` tokens each step
- loss counted only on the `stride` newly introduced tokens (context tokens masked to `-100`)
- correct autoregressive PPL per the Hugging Face recommendation
- works correctly for all targeted model families including Gemma 3
- this is the default for debug and research use

**`blockwise`**

- full text joined and tokenized once
- non-overlapping fixed-length chunks of `seq_len` tokens
- tail discarded
- loss counted on all tokens in each chunk
- matches the evaluation protocol used in SpinQuant and similar papers
- should only be used for paper-parity comparisons on Llama-family models
- not valid for models with limited attention span (e.g. Gemma 3)

Implementation note: when accumulating loss under `sliding_window`, the correct token count to accumulate is `trg_len - 1` per window, not `trg_len`, due to the internal label shift in `CrossEntropyLoss`.

This distinction must be visible in YAML and in artifacts.

---

## 7. YAML Direction

### Load

```yaml
load:
  llama3_8b:
    kind: hf_causal_lm
    hf_id: meta-llama/Meta-Llama-3.1-8B
    dtype: float16
    device: cuda
```

```yaml
load:
  gemma3_12b:
    kind: hf_causal_lm
    hf_id: google/gemma-3-12b-pt
    model_class: Gemma3ForConditionalGeneration
    dtype: bfloat16
    device: cuda
```

No `profile`, no `tokenizer` block, no processor settings.
`model_class` remains for models that require a non-default architecture class.

### Eval — primary path

```yaml
eval:
  benchmark:
    method: lm_eval
    tasks:
      - hellaswag
      - mmlu
```

### Eval — debug / research perplexity

```yaml
eval:
  wiki_ppl:
    method: perplexity
    protocol: sliding_window
    data:
      dataset: wikitext2-raw
      split: test
      max_length: 2048
      stride: 512
```

```yaml
eval:
  wiki_ppl_paper:
    method: perplexity
    protocol: blockwise
    data:
      dataset: wikitext2-raw
      split: test
      seq_len: 2048
```

---

## 8. Non-Goals

Stage 2.5 should explicitly avoid:

- a model-family registry unless proven necessary
- a large adapter framework
- a universal multimodal abstraction layer
- making perplexity perfectly comparable across all new model families

This stage is about removing obvious hidden behavior, not building a full general-purpose evaluation system.

---

## 9. Open Questions

The following points should remain open until the next pass:

- whether `lm_eval` should continue to receive the already-loaded model object or whether some model families require a more specialized wrapper path
- whether `blockwise` should be renamed in YAML to something more explicit such as `paper_parity` to prevent accidental misuse on non-Llama models

---

## 10. Summary

Stage 2.5 is a simplification pass.

It should:

- make `load` pure
- remove the `profile` field and processor path entirely
- use `AutoTokenizer` for all models, with no per-model tokenizer overrides in config
- move tied-embedding mutation into `quantize`
- treat `lm_eval` as the main evaluation path
- keep perplexity as an explicit, narrow, debug/research metric with two clearly defined protocols

If this cleanup is done well, later support for newer checkpoints should require less hidden logic and far less reasoning about what the pipeline is doing under the hood.
