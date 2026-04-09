---
name: project_context
description: TorsionQuant research pipeline context - QLIP backend, TheStage execution, stage-1 scope
type: project
---

YAML-driven pipeline for quantization experiments: load -> prepare -> train -> quantize -> eval.
Stage 1 scope: FP16 baseline + plain PTQ via QLIP on Llama-3.2-1B, WikiText-2 perplexity.
QLIP is PyArmor-protected, Linux-only, installed from TheStage's JFrog index.
Execution happens on TheStage containers (GPU). Local macOS dev cannot run QLIP/CUDA code.
**Why:** Reproducible experiment framework for SpinQuant research extension.
**How to apply:** Keep QLIP-specific code isolated behind adapters. Design for local testability where possible.
