#!/usr/bin/env bash
set -euo pipefail

ROOT_ENV_PATH="${ROOT_ENV_PATH:-/root/.env}"
RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-/workspace/runs}"
BOOTSTRAP_DIR="${BOOTSTRAP_DIR:-/tmp/torsionquant-bootstrap}"
BOOTSTRAP_ENV_PATH="${BOOTSTRAP_ENV_PATH:-${BOOTSTRAP_DIR}/.env}"
BOOTSTRAP_GITHUB_KEY_PATH="${BOOTSTRAP_GITHUB_KEY_PATH:-${BOOTSTRAP_DIR}/github_id_ed25519}"

mkdir -p /root/.ssh
touch /root/.ssh/known_hosts
chmod 600 /root/.ssh/known_hosts

if ! ssh-keygen -F github.com >/dev/null 2>&1; then
  ssh-keyscan github.com >> /root/.ssh/known_hosts
fi

mkdir -p "${RUNS_ROOT}"

if [ -f "${BOOTSTRAP_ENV_PATH}" ]; then
  cp "${BOOTSTRAP_ENV_PATH}" "${ROOT_ENV_PATH}"
  chmod 600 "${ROOT_ENV_PATH}"
fi

if [ -f "${BOOTSTRAP_GITHUB_KEY_PATH}" ]; then
  cp "${BOOTSTRAP_GITHUB_KEY_PATH}" /root/.ssh/id_ed25519
  chmod 600 /root/.ssh/id_ed25519
fi

if [ ! -f "${ROOT_ENV_PATH}" ]; then
  touch "${ROOT_ENV_PATH}"
  chmod 600 "${ROOT_ENV_PATH}"
  for var_name in \
    HF_TOKEN \
    HF_TOKEN_FALLBACK_1 \
    HF_TOKEN_FALLBACK_2 \
    HUGGINGFACE_TOKEN \
    HUGGING_FACE_HUB_TOKEN \
    THESTAGE_AUTH_TOKEN \
    TORSIONQUANT_RUNS_ROOT
  do
    value="${!var_name:-}"
    if [ -n "${value}" ]; then
      printf 'export %s=%q\n' "${var_name}" "${value}" >> "${ROOT_ENV_PATH}"
    fi
  done
fi

echo "Bootstrap complete."
echo "known_hosts: /root/.ssh/known_hosts"
if [ -f /root/.ssh/id_ed25519 ]; then
  echo "github key: /root/.ssh/id_ed25519"
fi
echo "env file: ${ROOT_ENV_PATH}"
echo "runs root: ${RUNS_ROOT}"
