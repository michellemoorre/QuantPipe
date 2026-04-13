#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: bash scripts/run_thestage_task.sh <container_id> <title> <command...>"
  exit 1
fi

CONTAINER_ID="$1"
TITLE="$2"
shift 2

thestage project run -cid "${CONTAINER_ID}" -t "${TITLE}" "$@"
