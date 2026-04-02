# Repository Guidelines

## Project Structure & Module Organization
Core pipeline code lives in `pipeline/`: `runner.py` orchestrates execution, `steps/` package defines step handlers (`load.py`, `quantize.py`, `eval.py`), `activations.py` handles activation capture/dump/compare, and supporting config/context utilities sit alongside it. Entry points are in `scripts/`, especially `scripts/run_pipeline.py` and `scripts/run_stage1.sh`. YAML experiment configs live under `configs/stage1/`. Human-facing project docs live in `README.md` and `docs/`, including specs under `docs/specs/`. Agent scratch notes belong under `.agents/` and should not be committed. Runtime artifacts are written to `runs/<run_name>/` and should not be committed.

## Build, Test, and Development Commands
Install project dependencies with `uv sync`; this repo is `uv`-managed and expects Python 3.10-3.12. Use `uv` for Python entrypoints, tests, and ad hoc checks by default: `uv run python ...`, `uv run pytest ...`, `uv run python -c ...`. Run the default stage-1 preset with `./scripts/run_stage1.sh`. Run a specific experiment with `uv run python scripts/run_pipeline.py --config configs/stage1/mistral7b_ptq.yaml`. Build the container with `docker build -t torsionquant-research .` when reproducing the intended runtime environment. For containerized execution, use the pattern documented in `README.md` and mount the repo at `/workspace`.

## Remote Workflow
Use the helper in `.local/sync.sh` for all remote work.

- Push local code to the remote machine with `./.local/sync.sh push`.
- Run a remote command with `./.local/sync.sh ssh "<command>"`.
- Connect interactively with `./.local/sync.sh ssh`.
- Remote auth/env vars live in `.local/.env.local` on the remote machine.
- When a remote command needs env vars from that file, export them into the process environment with `set -a && source .local/.env.local && set +a && <command>`.
- Prefer `uv` on the remote machine as well: `./.local/sync.sh ssh "set -a && source .local/.env.local && set +a && uv run python ..."` or `uv run pytest ...`.
- If the remote machine already has a project `.venv` but `uv` is missing from `PATH`, treat direct `.venv/bin/python` usage as a debugging fallback, not the default workflow.

## Coding Style & Naming Conventions
Follow the existing Python style: 4-space indentation, type hints on public functions, `Path` for filesystem paths, and small focused helpers. Prefer `snake_case` for functions, variables, YAML keys, and step names. Keep modules flat and descriptive, matching the current layout (`context.py`, `datasets.py`, `steps.py`). There is no formatter or linter configured in `pyproject.toml`, so keep changes consistent with nearby code and avoid introducing new tooling without discussion.

## Testing Guidelines
There is no dedicated automated test suite yet. Validate changes by running a representative pipeline config and checking outputs under `runs/`. For quick smoke checks, use `uv run python -c "import transformers, datasets, sentencepiece"` or rerun the command you changed. Prefer `uv run pytest ...` for tests. If you add tests, place them in a top-level `tests/` package and name files `test_<feature>.py`.

## Commit & Pull Request Guidelines
Recent commits use short imperative subjects such as `Pin numpy below 2 and add status notes`. Keep commit messages concise, descriptive, and focused on one change. Pull requests should include the config or command used for validation, note any container or Hugging Face token requirements, and attach artifacts or screenshots only when they clarify behavior changes.

## Configuration & Runtime Notes
Do not hardcode secrets. Use `HF_TOKEN`, `HUGGINGFACE_TOKEN`, or `HUGGING_FACE_HUB_TOKEN` for gated models. TheStage/QLIP auth is expected via `THESTAGE_AUTH_TOKEN`, typically sourced from remote `.local/.env.local` with `set -a`. Prefer updating `configs/` over embedding experiment settings in code, and document new pipeline behavior in `README.md` or `docs/` when the operator workflow changes.

## Agent Working Files
Keep persistent, human-reviewed documentation in `docs/`. Keep ephemeral planning, status tracking, and agent-generated scratch notes in `.agents/`. Do not create new ad hoc markdown status files in the repository root.
