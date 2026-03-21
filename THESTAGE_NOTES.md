# TheStage Notes

## Core Model

`thestage project run` submits a command to run inside a project container. It does not define your application structure for you.

Practical implication:

- keep code in the repo
- keep environment in the container or project venv
- task command should be as small and deterministic as possible

## Useful Commands

Connect to container:

```bash
thestage container connect container-ud649e7aofcls105
```

List recent tasks:

```bash
thestage project task ls -r 20
```

Show latest log tail for a task:

```bash
thestage project task logs -n 200 <task_id>
```

Submit a task:

```bash
thestage project run \
  --skip-autocommit \
  --container-id <container_id> \
  --working-directory "$PWD" \
  --title "Some title" \
  "<command>"
```

## Important CLI Behavior

- If local changes are uncommitted and you do not pass `--skip-autocommit`, TheStage may ask interactively whether to commit changes.
- Task commands with their own flags are safest when passed as one quoted command string.
- The task code is cloned under:

```bash
/var/lib/thestage_daemon/tasks/<task_id>/code
```

Example:

```bash
/var/lib/thestage_daemon/tasks/task-2aial1syah3ovm77/code
```

## Current Recommended Task Command

For the `uv` flow currently under test:

```bash
thestage project run \
  --skip-autocommit \
  --container-id container-ud649e7aofcls105 \
  --working-directory "$PWD" \
  --title "Mistral PTQ baseline" \
  "bash -lc 'uv venv --system-site-packages .venv && source .venv/bin/activate && uv sync && uv run python scripts/run_pipeline.py --config configs/stage1/mistral7b_ptq.yaml'"
```

## Current Caveat

Because the current flow uses `--system-site-packages`, the project venv can still see old system packages from the base container. That is the reason the current blocker is a `numpy` / `scipy` compatibility issue.

The repo no longer hard-pins generated dependency versions in `pyproject.toml`. If package resolution needs to be adjusted for a specific container, prefer doing it interactively on the instance with `uv add` / `uv remove` instead of committing another generated lock-style dependency set.

Short version:

- `uv` itself is working
- TheStage command wiring is working
- recent blockers have been inside the project/runtime logic, not task submission

## Latest Task IDs

- Latest submitted task:
  - `task-joeo5gafa5b6d2pa`
- Latest task that exposed the NumPy/SciPy issue:
  - `task-2aial1syah3ovm77`
- Latest task that exposed the activation dump shape issue:
  - `task-qngy4c3sis0ns4ax`
