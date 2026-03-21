# TorsionQuant Research Pipeline

Container-oriented research runner for model transformations and quantization experiments on TheStage.

## What this repo contains

- A YAML-driven pipeline runner matching the `stage-1.md` design.
- Step types: `load`, `quantize`, `eval`.
- Reusable `eval` step that can be inserted anywhere in the pipeline.
- Run artifacts under `runs/<run_name>/`.
- Activation dumping and `activations_match` metric for algebraic equivalence checks.
- QLIP-backed PTQ adapter, with an explicit extension point for future SpinQuant work.

## Layout

- `configs/`: run configs
- `pipeline/`: pipeline core and step implementations
- `scripts/run_pipeline.py`: main entrypoint
- `scripts/run_stage1.sh`: convenience wrapper for the baseline config

## Local container usage

Build:

```bash
docker build -t torsionquant-research .
```

Run:

```bash
docker run --gpus all --rm -it \
  -v "$PWD:/workspace" \
  torsionquant-research \
  python scripts/run_pipeline.py --config configs/stage1/llama1b_ptq.yaml
```

## TheStage usage

TheStage project tasks are just commands executed in a chosen project container, so the important part is the command you submit.

If your model is gated on Hugging Face, set one of these environment variables inside the container before running:

- `HF_TOKEN`
- `HUGGINGFACE_TOKEN`
- `HUGGING_FACE_HUB_TOKEN`

The stage-1 preset uses `meta-llama/Llama-3.2-1B`, so the token must have access to that repo.

Example:

```bash
thestage project run \
  --container-id <container_id> \
  --working-directory "$PWD" \
  --title "PTQ baseline" \
  python scripts/run_pipeline.py --config configs/stage1/llama1b_ptq.yaml
```

If you want to pass a different config:

```bash
thestage project run \
  --container-id <container_id> \
  --working-directory "$PWD" \
  --title "Custom research run" \
  python scripts/run_pipeline.py --config configs/my_run.yaml
```

Docs used while shaping this layout:

- TheStage CLI: https://docs.thestage.ai/platform/src/thestage-ai-cli.html
- QLIP Quantization API: https://docs.thestage.ai/qlip/docs/source/qlip.quantization_api.html
- QLIP Algorithms API: https://docs.thestage.ai/qlip/docs/source/qlip_algorithms_api.html
