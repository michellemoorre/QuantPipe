#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
MISC_ROOT="${MISC_ROOT:-${WORKSPACE_ROOT}/misc}"
WORKSPACE_ENV_PATH="${WORKSPACE_ENV_PATH:-${MISC_ROOT}/.local/.env}"
WORKSPACE_VENV="${WORKSPACE_VENV:-${MISC_ROOT}/.venv}"
DEFAULT_RUNS_ROOT="${WORKSPACE_ROOT}/logs"

if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
fi

if [ -z "${REPO_ROOT}" ]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

if [ -f /etc/profile.d/torsionquant_workspace.sh ]; then
  # shellcheck disable=SC1091
  . /etc/profile.d/torsionquant_workspace.sh
elif [ -f "${WORKSPACE_ENV_PATH}" ]; then
  set -a
  # shellcheck disable=SC1090
  source "${WORKSPACE_ENV_PATH}"
  set +a
fi

export WORKSPACE_VENV="${WORKSPACE_VENV}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${MISC_ROOT}/cache/uv}"

if [ ! -x "${WORKSPACE_VENV}/bin/python" ]; then
  echo "Missing ${WORKSPACE_VENV}/bin/python"
  echo "Run bash scripts/setup_thestage_container.sh once on this container first."
  exit 1
fi

cd "${REPO_ROOT}"

PYTHON="${WORKSPACE_VENV}/bin/python"
OUTPUT_ROOT="${OUTPUT_ROOT:-${DEFAULT_RUNS_ROOT}/gemma4_schedule_selector_checkpoint_farm_v0}"
VIEW_DIR="${VIEW_DIR:-${DEFAULT_RUNS_ROOT}/calibration-data/gemma4_ultimate_v0/views}"
VARIANT="${VARIANT:-U_random256_5120}"
CTX_LEN="${CTX_LEN:-5120}"
MIN_FREE_GB="${MIN_FREE_GB:-220}"
FORCE="${FORCE:-0}"

mkdir -p "${OUTPUT_ROOT}" "${OUTPUT_ROOT}/tmp"
export TMPDIR="${OUTPUT_ROOT}/tmp"

"${PYTHON}" - <<PY
from pathlib import Path
import shutil
import sys

output = Path("${OUTPUT_ROOT}")
usage = shutil.disk_usage(output)
free_gb = usage.free / (1024 ** 3)
print(f"[space] output_root={output} free_gb={free_gb:.1f} total_gb={usage.total / (1024 ** 3):.1f}")
if free_gb < float("${MIN_FREE_GB}"):
    print(f"Need at least ${MIN_FREE_GB} GiB free for checkpoint farm.", file=sys.stderr)
    raise SystemExit(1)
PY

"${PYTHON}" scripts/build_gemma4_schedule_selector_checkpoint_configs.py \
  --output-root "${OUTPUT_ROOT}" \
  --view-dir "${VIEW_DIR}" \
  --variant "${VARIANT}" \
  --ctx-len "${CTX_LEN}"

MANIFEST="${OUTPUT_ROOT}/checkpoint_manifest.json"
RUNS_ROOT="${OUTPUT_ROOT}/runs"

mapfile -t CONFIGS < <(
  "${PYTHON}" - <<PY
import json
manifest = json.load(open("${MANIFEST}", "r", encoding="utf-8"))
for entry in manifest["entries"]:
    print(entry["config_path"])
PY
)

if [ "${#CONFIGS[@]}" -eq 0 ]; then
  echo "No configs generated."
  exit 1
fi

echo "[farm] configs=${#CONFIGS[@]} manifest=${MANIFEST}"
for config_path in "${CONFIGS[@]}"; do
  echo "[farm] running ${config_path}"
  if [ "${FORCE}" = "1" ]; then
    bash scripts/run_thestage_pipeline.sh "${config_path}" --runs-root "${RUNS_ROOT}" --force
  else
    bash scripts/run_thestage_pipeline.sh "${config_path}" --runs-root "${RUNS_ROOT}"
  fi
done

"${PYTHON}" - <<PY
import json
from pathlib import Path

manifest_path = Path("${MANIFEST}")
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
for entry in manifest["entries"]:
    path = Path(entry["checkpoint_path"])
    entry["checkpoint_exists"] = path.is_file()
    entry["checkpoint_size_gb"] = round(path.stat().st_size / (1024 ** 3), 3) if path.is_file() else None
manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps({
    "manifest": str(manifest_path),
    "completed": sum(1 for entry in manifest["entries"] if entry["checkpoint_exists"]),
    "total": len(manifest["entries"]),
}, indent=2))
PY
