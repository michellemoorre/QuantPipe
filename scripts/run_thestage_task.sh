#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: bash scripts/run_thestage_task.sh <container_id> <title> <command...>"
  exit 1
fi

CONTAINER_ID="$1"
TITLE="$2"
shift 2

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LOCAL_DIR="${REPO_ROOT}/.local"

if [ ! -f "${LOCAL_DIR}/.env" ]; then
  echo "Missing ${LOCAL_DIR}/.env"
  exit 1
fi

if [ ! -f "${LOCAL_DIR}/id_ed25519" ]; then
  echo "Missing ${LOCAL_DIR}/id_ed25519"
  exit 1
fi

thestage container upload "${LOCAL_DIR}/.env" "${CONTAINER_ID}:/workspace/.local/.env"
thestage container upload "${LOCAL_DIR}/id_ed25519" "${CONTAINER_ID}:/workspace/.local/id_ed25519"

thestage project run -cid "${CONTAINER_ID}" -t "${TITLE}" "$@"
