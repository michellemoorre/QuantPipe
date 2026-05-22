# Repository Guidelines

## Project Structure & Module Organization
Core pipeline code lives in `pipeline/`: `runner.py` orchestrates execution, `steps/` package defines step handlers (`load.py`, `quantize.py`, `eval.py`), `activations.py` handles activation capture/dump/compare, and supporting config/context utilities sit alongside it. Entry points are in `scripts/`, especially `scripts/run_pipeline.py` and `scripts/run_stage1.sh`. YAML experiment configs live under `configs/stage1/`. Human-facing project docs live in `README.md` and `docs/`, including specs under `docs/specs/`. Agent scratch notes belong under `.agents/` and should not be committed. Runtime artifacts are written to `runs/<run_name>/` and should not be committed.

## Build, Test, and Development Commands
Do not run project code, tests, `uv sync`, or ad hoc Python commands locally on the laptop. The execution baseline for this repository is the long-lived TheStage container with persistent state under `/workspace`. Bootstrap the container once, then reuse the existing `/workspace/misc/.venv`, `/workspace/misc/cache`, `/workspace/logs`, and `/workspace/misc/qlip-algorithms` across tasks. Use local shell commands only for repository inspection and editing, not for executing the research stack.

The intended TheStage flow is:
- one-time bootstrap: `bash scripts/bootstrap_thestage_container.sh <container_id>`
- run a pipeline config: `thestage project run -cid <container_id> -t "<title>" "bash scripts/run_thestage_pipeline.sh <config> --force"`
- run other project commands in the container via `thestage project run`, not via local `uv run ...`

Keep TheStage remote commands quote-simple. Prefer `bash scripts/... <config> --force` or `KEY=value bash scripts/...` over `bash -lc '...'`. If a command needs nested quotes, heredocs, JSON/YAML literals, Python one-liners with quotes, loops, or command substitutions, put that logic in a script or config file first and run the script/config through TheStage. Before important runs, inspect generated configs and treat quote errors like `unexpected EOF while looking for matching quote` as orchestration failures, not experiment results.

For experiment batches, submit each independent config/run as its own queued TheStage task, usually with `-nl`. Do not wrap a sweep in one remote shell loop like `while read config; do bash scripts/run_thestage_pipeline.sh "$config"; done` inside a single `thestage project run`: one failure will stop the whole batch, hide unscheduled variants, and make result attribution ambiguous. Generate or inspect the config list first, then queue one task per variant with a title that identifies the variant and eval mode.

`scripts/setup_thestage_container.sh` is a one-time container bootstrap. It sets up `/workspace/misc/.local/.env`, `/root/.env`, `/root/.ssh`, `/workspace/misc/.venv`, persistent caches, and clones `qlip-algorithms` from `develop` into `/workspace/misc/qlip-algorithms`. Do not reintroduce per-command bootstrap wrappers or shell hacks.

For a fresh container, assemble the environment like this:
- mount a persistent host directory into `/workspace/logs`
- mount a persistent host directory into `/workspace/misc`
- ensure `/workspace/misc/.local/` exists
- upload or copy the bootstrap inputs into `/workspace/misc/.local/.env` and `/workspace/misc/.local/github_id_ed25519`
- run `bash scripts/bootstrap_thestage_container.sh <container_id>` once
- after bootstrap, reuse the same mounted `/workspace/logs` and `/workspace/misc` for all future containers so models, caches, the venv, and cloned dependencies survive container recreation

## Remote Workflow
Use TheStage as the default and only execution path for project work.

- Prefer `thestage project run` for all project execution.
- Use `thestage connect` for inspecting container state and browsing logs under `/workspace/logs`.
- Do not use `thestage project run` just to look at existing logs or artifacts; reserve it for full task execution and validation runs.
- `thestage connect` is allowed for debugging an existing container or instance, but do not use direct SSH workflows as the primary operating mode.
- Do not use `.local/sync.sh ssh`, ad hoc remote shells, or direct remote `uv run ...` as the normal workflow.
- Keep the long-lived container state in `/workspace/logs` and `/workspace/misc`. Treat `/workspace/misc` as the source of truth for runtime state, caches, secrets, and cloned dependencies.
- Do not create additional TheStage containers without explicit user approval. If a new container is truly needed, stop and ask first rather than improvising a second container on the same instance.
- `.local/.env` and `.local/github_id_ed25519` are bootstrap inputs for TheStage. They are uploaded into the container and normalized by the bootstrap script.
- The bootstrap script must remain idempotent and safe to rerun, but operationally it should be treated as one-time setup for a given container.
- The recommended persistence model is two mounts: host logs into `/workspace/logs` and host misc state into `/workspace/misc`.

## Coding Style & Naming Conventions
Follow the existing Python style: 4-space indentation, type hints on public functions, `Path` for filesystem paths, and small focused helpers. Prefer `snake_case` for functions, variables, YAML keys, and step names. Keep modules flat and descriptive, matching the current layout (`context.py`, `datasets.py`, `steps.py`). There is no formatter or linter configured in `pyproject.toml`, so keep changes consistent with nearby code and avoid introducing new tooling without discussion.

## Testing Guidelines
Do not run project tests locally. Validate changes on TheStage with `thestage project run` against the container environment, because local macOS execution can diverge from the Linux/CUDA runtime and can fail on dependencies such as TensorRT. Prefer validating with the exact pipeline config or container command affected by the change. If tests are added, place them in a top-level `tests/` package and name files `test_<feature>.py`, but run them in the container rather than locally.

## Commit & Pull Request Guidelines
Never run `git commit` manually in the local checkout for normal task flow. Use TheStage autocommit through `thestage project run`, and if the CLI prompts for confirmation, answer the prompt there rather than creating a local commit. When using TheStage autocommit, restrict the scope with `--files-add` whenever only a subset of local changes should be included. Keep commit messages short, imperative, and focused on one change. Pull requests should include the exact TheStage config or command used for validation, note any container or Hugging Face token requirements, and attach artifacts only when they clarify behavior changes.

## Configuration & Runtime Notes
Do not hardcode secrets. Use `HF_TOKEN`, `HUGGINGFACE_TOKEN`, or `HUGGING_FACE_HUB_TOKEN` for gated models. TheStage/QLIP auth is expected via `THESTAGE_AUTH_TOKEN`, sourced from `.local/.env` and installed into the container during bootstrap. Prefer updating `configs/` over embedding experiment settings in code, and document new pipeline behavior in `README.md` or `docs/` when the operator workflow changes.

Do not modify container shell binaries or install shell-level hacks to auto-source env on every command. If a command needs the environment, solve it at the script or TheStage workflow level, not by patching `/bin/bash`. The persistent environment base is:
- `/workspace/misc/.local/.env`
- `/workspace/misc/.local/github_id_ed25519`
- `/workspace/misc/.venv`
- `/workspace/misc/cache`
- `/workspace/misc/cache/huggingface`
- `/workspace/misc/cache/huggingface/hub`
- `/workspace/misc/cache/huggingface/datasets`
- `/workspace/misc/cache/huggingface/transformers`
- `/workspace/misc/cache/uv`
- `/workspace/logs`
- `/workspace/misc/qlip-algorithms`

## Agent Working Files
Keep persistent, human-reviewed documentation in `docs/`. Keep ephemeral planning, status tracking, and agent-generated scratch notes in `.agents/`. Do not create new ad hoc markdown status files in the repository root.
