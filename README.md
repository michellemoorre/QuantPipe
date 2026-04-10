# TorsionQuant Research Pipeline

Container-oriented research runner for model transformations and quantization experiments on TheStage.

The repo is now `uv`-managed. Dependency installation belongs in the container image build, not in each task run.

## What this repo contains

- A YAML-driven pipeline runner matching the `docs/specs/stage-1.md` design.
- Step types: `load`, `quantize`, `eval`.
- Reusable `eval` step that can be inserted anywhere in the pipeline.
- Run artifacts under `runs/<run_name>/`.
- Activation dumping and thresholded `activations_match` checks for algebraic equivalence.
- QLIP-backed PTQ adapter, with an explicit extension point for future SpinQuant work.

## Layout

- `configs/`: run configs
- `pipeline/`: pipeline core and step implementations
- `scripts/run_pipeline.py`: main entrypoint
- `scripts/setup_thestage_container.sh`: one-time bootstrap for a clean TheStage container
- `scripts/run_stage1.sh`: convenience wrapper for the baseline config
- `pyproject.toml`: Python dependencies managed by `uv`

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
  uv run python scripts/run_pipeline.py --config configs/stage1/mistral7b_ptq.yaml
```

Quick verification inside the container:

```bash
uv run python -c "import torch, transformers, datasets, sentencepiece; print(torch.__version__, transformers.__version__)"
```

## TheStage usage

TheStage project tasks are just commands executed in a chosen project container, so the important part is the command you submit.

For a clean container, run a one-time bootstrap first. It:
- adds `github.com` to `/root/.ssh/known_hosts`
- installs `/root/.ssh/id_ed25519` and `/root/.env` from uploaded bootstrap files when present
- creates `/workspace/logs`
- installs `uv` if needed
- creates `/workspace/.venv`
- installs the project into that venv with `uv sync`

Example bootstrap:

```bash
thestage project run \
  --container-id <container_id> \
  --title "Container bootstrap" \
  "bash scripts/setup_thestage_container.sh"
```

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
  "bash scripts/run_thestage_pipeline.sh configs/stage1/mistral7b_ptq.yaml"
```

If you want to pass a different config:

```bash
thestage project run \
  --container-id <container_id> \
  --working-directory "$PWD" \
  --title "Custom research run" \
  "bash scripts/run_thestage_pipeline.sh configs/my_run.yaml --force"
```

## Dependency model

- PyTorch comes from the base container image.
- Project Python dependencies come from `pyproject.toml` and are installed into `/workspace/.venv` with `uv sync`.
- `requirements.txt` is intentionally not used in the TheStage flow.
- Task commands should run the project venv, not the system Python.
- `qlip-algorithms` is resolved from the `develop` branch via the `tool.uv.sources` entry in `pyproject.toml`.

Example QLIP install during image build:

```bash
uv pip install \
  --python /workspace/.venv/bin/python \
  qlip.core qlip.algorithms \
  --extra-index-url https://thestage.jfrog.io/artifactory/api/pypi/pypi-thestage-ai-production/simple
```

Docs used while shaping this layout:

- TheStage CLI: https://docs.thestage.ai/platform/src/thestage-ai-cli.html
- QLIP Quantization API: https://docs.thestage.ai/qlip/docs/source/qlip.quantization_api.html
- QLIP Algorithms API: https://docs.thestage.ai/qlip/docs/source/qlip_algorithms_api.html
