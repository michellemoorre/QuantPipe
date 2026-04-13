#!/usr/bin/env bash
set -euo pipefail

ROOT_ENV_PATH="${ROOT_ENV_PATH:-/root/.env}"
RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-/workspace/logs}"
BOOTSTRAP_DIR="${BOOTSTRAP_DIR:-/tmp/torsionquant-bootstrap}"
BOOTSTRAP_ENV_PATH="${BOOTSTRAP_ENV_PATH:-}"
BOOTSTRAP_GITHUB_KEY_PATH="${BOOTSTRAP_GITHUB_KEY_PATH:-}"
INSTALL_PYTHON_RUNTIME="${INSTALL_PYTHON_RUNTIME:-1}"
WORKSPACE_VENV="${WORKSPACE_VENV:-/workspace/.venv}"
UV_BIN_DIR="${UV_BIN_DIR:-/root/.local/bin}"
UV_BIN="${UV_BIN:-${UV_BIN_DIR}/uv}"
CACHE_ROOT="${CACHE_ROOT:-/workspace/cache}"
DEFAULT_HF_HOME="${DEFAULT_HF_HOME:-${CACHE_ROOT}/huggingface}"
DEFAULT_HUB_CACHE="${DEFAULT_HUB_CACHE:-${DEFAULT_HF_HOME}/hub}"
DEFAULT_DATASETS_CACHE="${DEFAULT_DATASETS_CACHE:-${DEFAULT_HF_HOME}/datasets}"
DEFAULT_TRANSFORMERS_CACHE="${DEFAULT_TRANSFORMERS_CACHE:-${DEFAULT_HF_HOME}/transformers}"
DEFAULT_UV_CACHE_DIR="${DEFAULT_UV_CACHE_DIR:-${CACHE_ROOT}/uv}"

find_first_existing_path() {
  for candidate in "$@"; do
    if [ -n "${candidate}" ] && [ -f "${candidate}" ]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  return 1
}

append_export_if_missing() {
  local var_name="$1"
  local default_value="$2"
  if [ -z "${!var_name:-}" ]; then
    export "${var_name}=${default_value}"
    if ! grep -q "^export ${var_name}=" "${ROOT_ENV_PATH}" 2>/dev/null; then
      printf 'export %s=%q\n' "${var_name}" "${default_value}" >> "${ROOT_ENV_PATH}"
    fi
  fi
}

mkdir -p /root/.ssh
touch /root/.ssh/known_hosts
chmod 600 /root/.ssh/known_hosts

if ! ssh-keygen -F github.com >/dev/null 2>&1; then
  ssh-keyscan github.com >> /root/.ssh/known_hosts
fi

resolved_env_path="${BOOTSTRAP_ENV_PATH}"
if [ -z "${resolved_env_path}" ]; then
  resolved_env_path="$(
    find_first_existing_path \
      /workspace/.local/.env \
      /workspace/.local/.env.local \
      /workspace/bootstrap/.env \
      "${BOOTSTRAP_DIR}/.env" || true
  )"
fi

resolved_github_key_path="${BOOTSTRAP_GITHUB_KEY_PATH}"
if [ -z "${resolved_github_key_path}" ]; then
  resolved_github_key_path="$(
    find_first_existing_path \
      /workspace/.local/id_ed25519 \
      /workspace/.local/github_id_ed25519 \
      /workspace/bootstrap/id_ed25519 \
      /workspace/bootstrap/github_id_ed25519 \
      /workspace/id_ed25519/id_ed25519 \
      /workspace/github_id_ed25519/github_id_ed25519 \
      /workspace/id_ed25519 \
      /workspace/github_id_ed25519 \
      "${BOOTSTRAP_DIR}/id_ed25519" \
      "${BOOTSTRAP_DIR}/github_id_ed25519" || true
  )"
fi

if [ -n "${resolved_env_path}" ] && [ -f "${resolved_env_path}" ]; then
  cp "${resolved_env_path}" "${ROOT_ENV_PATH}"
  chmod 600 "${ROOT_ENV_PATH}"
fi

if [ -n "${resolved_github_key_path}" ] && [ -f "${resolved_github_key_path}" ]; then
  cp "${resolved_github_key_path}" /root/.ssh/id_ed25519
  chmod 600 /root/.ssh/id_ed25519
fi

if [ -f /root/.ssh/id_ed25519 ]; then
  cat > /root/.ssh/config <<'EOF'
Host github.com
  HostName github.com
  User git
  IdentityFile /root/.ssh/id_ed25519
  IdentitiesOnly yes
  StrictHostKeyChecking yes
EOF
  chmod 600 /root/.ssh/config
  export GIT_SSH_COMMAND="ssh -F /root/.ssh/config"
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

if [ -f "${ROOT_ENV_PATH}" ]; then
  set -a
  # shellcheck disable=SC1090
  source "${ROOT_ENV_PATH}"
  set +a
fi

append_export_if_missing TORSIONQUANT_RUNS_ROOT "${RUNS_ROOT}"
append_export_if_missing HF_HOME "${DEFAULT_HF_HOME}"
append_export_if_missing HUGGINGFACE_HUB_CACHE "${DEFAULT_HUB_CACHE}"
append_export_if_missing HF_DATASETS_CACHE "${DEFAULT_DATASETS_CACHE}"
append_export_if_missing TRANSFORMERS_CACHE "${DEFAULT_TRANSFORMERS_CACHE}"
append_export_if_missing UV_CACHE_DIR "${DEFAULT_UV_CACHE_DIR}"

RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${RUNS_ROOT}}"
mkdir -p "${HF_HOME}" "${HUGGINGFACE_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}" "${UV_CACHE_DIR}"
mkdir -p "${RUNS_ROOT}"

if [ "${INSTALL_PYTHON_RUNTIME}" = "1" ]; then
  export PATH="${UV_BIN_DIR}:${PATH}"
  export UV_PROJECT_ENVIRONMENT="${WORKSPACE_VENV}"
  if [ ! -x "${UV_BIN}" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  if [ ! -x "${WORKSPACE_VENV}/bin/python" ]; then
    "${UV_BIN}" venv "${WORKSPACE_VENV}"
  fi
  "${UV_BIN}" sync
fi

echo "Bootstrap complete."
echo "known_hosts: /root/.ssh/known_hosts"
if [ -f /root/.ssh/id_ed25519 ]; then
  echo "github key: /root/.ssh/id_ed25519"
fi
echo "env file: ${ROOT_ENV_PATH}"
if [ -n "${resolved_env_path}" ]; then
  echo "resolved env source: ${resolved_env_path}"
fi
if [ -n "${resolved_github_key_path}" ]; then
  echo "resolved github key source: ${resolved_github_key_path}"
fi
echo "runs root: ${RUNS_ROOT}"
echo "install python runtime: ${INSTALL_PYTHON_RUNTIME}"
if [ "${INSTALL_PYTHON_RUNTIME}" = "1" ]; then
  echo "workspace venv: ${WORKSPACE_VENV}"
  echo "uv: ${UV_BIN}"
fi
