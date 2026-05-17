# MaskLLM-lite 4:8

Standalone experiment for training legal 4:8 pruning masks with frozen weights.

This intentionally avoids OBR, PCG, Schur pruning, quantization, and active-weight
updates. The only trainable tensors are per-weight mask logits inside selected
`torch.nn.Linear` modules.

Run inside TheStage:

```bash
bash experiments/maskllm_lite_4x8/run_e2b_maskllm_lite_night.sh --all --force
```

Useful narrower runs:

```bash
bash experiments/maskllm_lite_4x8/run_e2b_maskllm_lite_night.sh --smoke --force
bash experiments/maskllm_lite_4x8/run_e2b_maskllm_lite_night.sh --aggressive-smoke --force
bash experiments/maskllm_lite_4x8/run_e2b_maskllm_lite_night.sh --run-a --force
bash experiments/maskllm_lite_4x8/run_e2b_maskllm_lite_night.sh --run-b --force
bash experiments/maskllm_lite_4x8/run_e2b_maskllm_lite_night.sh --aggressive --force
```

Artifacts are written under `TORSIONQUANT_RUNS_ROOT`, usually `/workspace/logs`
or `/mount/mikhail/logs`.
