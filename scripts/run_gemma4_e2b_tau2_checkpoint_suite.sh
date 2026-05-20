#!/usr/bin/env bash
set -euo pipefail

MANIFEST="${1:?usage: $0 <manifest.tsv> [tau2 extra args...]}"
shift

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -f "${MANIFEST}" ]; then
  echo "Missing manifest: ${MANIFEST}"
  exit 1
fi

while IFS=$'\t' read -r run_name checkpoint_path; do
  case "${run_name}" in
    ""|\#*) continue ;;
  esac
  if [ -z "${checkpoint_path}" ]; then
    echo "Bad manifest row: ${run_name}"
    exit 1
  fi
  echo "Running tau2 checkpoint eval: ${run_name} -> ${checkpoint_path}"
  "${SCRIPT_DIR}/run_gemma4_e2b_checkpoint_tau2_eval.sh" "${checkpoint_path}" "${run_name}" "$@"
done < "${MANIFEST}"
