#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: bash scripts/bootstrap_thestage_container.sh <container_id> [title]"
  exit 1
fi

CONTAINER_ID="$1"
TITLE="${2:-Container bootstrap}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LOCAL_DIR="${REPO_ROOT}/.local"
LOCAL_ENV_PATH="${LOCAL_DIR}/.env"
LOCAL_KEY_PATH="${LOCAL_DIR}/github_id_ed25519"

if [ ! -f "${LOCAL_ENV_PATH}" ]; then
  echo "Missing ${LOCAL_ENV_PATH}"
  exit 1
fi

if [ ! -f "${LOCAL_KEY_PATH}" ]; then
  echo "Missing ${LOCAL_KEY_PATH}"
  exit 1
fi

thestage container upload "${LOCAL_ENV_PATH}" "${CONTAINER_ID}:/workspace/misc/.local/.env"
thestage container upload "${LOCAL_KEY_PATH}" "${CONTAINER_ID}:/workspace/misc/.local/github_id_ed25519"

thestage project run -cid "${CONTAINER_ID}" -t "${TITLE}" "bash scripts/setup_thestage_container.sh"
