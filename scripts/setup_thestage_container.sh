#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
MISC_ROOT="${MISC_ROOT:-${WORKSPACE_ROOT}/misc}"
BOOTSTRAP_DIR="${BOOTSTRAP_DIR:-${MISC_ROOT}/.local}"
WORKSPACE_ENV_PATH="${WORKSPACE_ENV_PATH:-${BOOTSTRAP_DIR}/.env}"
WORKSPACE_KEY_DIR="${WORKSPACE_KEY_DIR:-${BOOTSTRAP_DIR}/github_id_ed25519}"
WORKSPACE_KEY_PATH="${WORKSPACE_KEY_PATH:-${WORKSPACE_KEY_DIR}/github_id_ed25519}"
ROOT_ENV_PATH="${ROOT_ENV_PATH:-/root/.env}"
ROOT_SSH_DIR="${ROOT_SSH_DIR:-/root/.ssh}"
ROOT_KEY_PATH="${ROOT_KEY_PATH:-${ROOT_SSH_DIR}/id_ed25519}"
ROOT_SSH_CONFIG_PATH="${ROOT_SSH_CONFIG_PATH:-${ROOT_SSH_DIR}/config}"
WORKSPACE_VENV="${WORKSPACE_VENV:-${MISC_ROOT}/.venv}"
UV_BIN_DIR="${UV_BIN_DIR:-/root/.local/bin}"
UV_BIN="${UV_BIN:-${UV_BIN_DIR}/uv}"
CACHE_ROOT="${CACHE_ROOT:-${MISC_ROOT}/cache}"
DEFAULT_HF_HOME="${DEFAULT_HF_HOME:-${CACHE_ROOT}/huggingface}"
DEFAULT_HUB_CACHE="${DEFAULT_HUB_CACHE:-${DEFAULT_HF_HOME}/hub}"
DEFAULT_DATASETS_CACHE="${DEFAULT_DATASETS_CACHE:-${DEFAULT_HF_HOME}/datasets}"
DEFAULT_TRANSFORMERS_CACHE="${DEFAULT_TRANSFORMERS_CACHE:-${DEFAULT_HF_HOME}/transformers}"
DEFAULT_UV_CACHE_DIR="${DEFAULT_UV_CACHE_DIR:-${CACHE_ROOT}/uv}"
DEFAULT_RUNS_ROOT="${DEFAULT_RUNS_ROOT:-}"
INSTALL_PYTHON_RUNTIME="${INSTALL_PYTHON_RUNTIME:-1}"
QLIP_ALGORITHMS_DIR="${QLIP_ALGORITHMS_DIR:-${MISC_ROOT}/qlip-algorithms}"
QLIP_ALGORITHMS_BRANCH="${QLIP_ALGORITHMS_BRANCH:-develop}"
QLIP_ALGORITHMS_GIT_URL="${QLIP_ALGORITHMS_GIT_URL:-ssh://git@github.com/TheStageAI/Qlip.Algorithms.git}"
PROFILE_HOOK_PATH="${PROFILE_HOOK_PATH:-/etc/profile.d/torsionquant_workspace.sh}"
REPO_ROOT="${REPO_ROOT:-}"

if [ -z "${DEFAULT_RUNS_ROOT}" ]; then
  if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
    DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
  else
    DEFAULT_RUNS_ROOT="${WORKSPACE_ROOT}/logs"
  fi
fi

find_first_existing_path() {
  local candidate
  for candidate in "$@"; do
    if [ -n "${candidate}" ] && [ -f "${candidate}" ]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  return 1
}

append_export_if_missing() {
  local env_path="$1"
  local var_name="$2"
  local default_value="$3"

  if [ -z "${!var_name:-}" ]; then
    export "${var_name}=${default_value}"
  fi

  if ! grep -Eq "^export ${var_name}=" "${env_path}" 2>/dev/null; then
    printf 'export %s=%q\n' "${var_name}" "${!var_name}" >> "${env_path}"
  fi
}

ensure_source_line() {
  local target_path="$1"
  local source_line="$2"

  touch "${target_path}"
  if ! grep -Fqx "${source_line}" "${target_path}" 2>/dev/null; then
    printf '%s\n' "${source_line}" >> "${target_path}"
  fi
}

ensure_bootstrap_system_tools() {
  local missing=0
  if ! command -v git >/dev/null 2>&1; then
    missing=1
  fi
  if ! command -v ssh >/dev/null 2>&1; then
    missing=1
  fi
  if ! command -v ssh-keygen >/dev/null 2>&1; then
    missing=1
  fi
  if ! command -v ssh-keyscan >/dev/null 2>&1; then
    missing=1
  fi

  if [ "${missing}" = "0" ]; then
    return 0
  fi

  if command -v apt-get >/dev/null 2>&1; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get update
    apt-get install -y git openssh-client
    return 0
  fi

  echo "Missing required bootstrap tools (git/ssh) and no supported package manager was found."
  return 1
}

ensure_bootstrap_system_tools
mkdir -p "${BOOTSTRAP_DIR}" "${ROOT_SSH_DIR}"
touch "${ROOT_SSH_DIR}/known_hosts"
chmod 700 "${ROOT_SSH_DIR}"
chmod 600 "${ROOT_SSH_DIR}/known_hosts"

if ! ssh-keygen -F github.com >/dev/null 2>&1; then
  if command -v ssh-keyscan >/dev/null 2>&1; then
    ssh-keyscan github.com >> "${ROOT_SSH_DIR}/known_hosts"
  else
    echo "ssh-keyscan not found; will rely on StrictHostKeyChecking=accept-new for github.com"
  fi
fi

resolved_env_path="$(
  find_first_existing_path \
    "${WORKSPACE_ENV_PATH}" \
    "${BOOTSTRAP_DIR}/.env.local" \
    "${WORKSPACE_ROOT}/.local/.env" \
    "${WORKSPACE_ROOT}/.local/.env.local" || true
)"

resolved_key_path="$(
  find_first_existing_path \
    "${WORKSPACE_KEY_PATH}" \
    "${BOOTSTRAP_DIR}/github_id_ed25519" \
    "${BOOTSTRAP_DIR}/id_ed25519" \
    "${BOOTSTRAP_DIR}/id_ed25519/id_ed25519" \
    "${WORKSPACE_ROOT}/.local/github_id_ed25519" \
    "${WORKSPACE_ROOT}/.local/github_id_ed25519/github_id_ed25519" \
    "${WORKSPACE_ROOT}/.local/id_ed25519" \
    "${WORKSPACE_ROOT}/.local/id_ed25519/id_ed25519" \
    "${WORKSPACE_ROOT}/bootstrap/github_id_ed25519" \
    "${WORKSPACE_ROOT}/github_id_ed25519/github_id_ed25519" || true
)"

if [ -z "${resolved_env_path}" ]; then
  touch "${WORKSPACE_ENV_PATH}"
  chmod 600 "${WORKSPACE_ENV_PATH}"
  resolved_env_path="${WORKSPACE_ENV_PATH}"
elif [ "${resolved_env_path}" != "${WORKSPACE_ENV_PATH}" ]; then
  cp "${resolved_env_path}" "${WORKSPACE_ENV_PATH}"
  chmod 600 "${WORKSPACE_ENV_PATH}"
  resolved_env_path="${WORKSPACE_ENV_PATH}"
else
  chmod 600 "${WORKSPACE_ENV_PATH}"
fi

if [ -n "${resolved_key_path}" ] && [ "${resolved_key_path}" != "${WORKSPACE_KEY_PATH}" ]; then
  if [ "${resolved_key_path}" = "${BOOTSTRAP_DIR}/github_id_ed25519" ] || [ "${resolved_key_path}" = "${WORKSPACE_ROOT}/.local/github_id_ed25519" ]; then
    WORKSPACE_KEY_PATH="${resolved_key_path}"
    chmod 600 "${WORKSPACE_KEY_PATH}"
  else
    mkdir -p "$(dirname "${WORKSPACE_KEY_PATH}")"
    cp "${resolved_key_path}" "${WORKSPACE_KEY_PATH}"
    chmod 600 "${WORKSPACE_KEY_PATH}"
    resolved_key_path="${WORKSPACE_KEY_PATH}"
  fi
elif [ -n "${resolved_key_path}" ]; then
  WORKSPACE_KEY_PATH="${resolved_key_path}"
  chmod 600 "${WORKSPACE_KEY_PATH}"
fi

if [ -f "${WORKSPACE_ENV_PATH}" ]; then
  set -a
  # shellcheck disable=SC1090
  source "${WORKSPACE_ENV_PATH}"
  set +a
fi

for var_name in \
  HF_TOKEN \
  HF_TOKEN_FALLBACK_1 \
  HF_TOKEN_FALLBACK_2 \
  HUGGINGFACE_TOKEN \
  HUGGING_FACE_HUB_TOKEN \
  THESTAGE_AUTH_TOKEN
do
  value="${!var_name:-}"
  if [ -n "${value}" ] && ! grep -Eq "^${var_name}=|^export ${var_name}=" "${WORKSPACE_ENV_PATH}" 2>/dev/null; then
    printf 'export %s=%q\n' "${var_name}" "${value}" >> "${WORKSPACE_ENV_PATH}"
  fi
done

append_export_if_missing "${WORKSPACE_ENV_PATH}" TORSIONQUANT_RUNS_ROOT "${DEFAULT_RUNS_ROOT}"
append_export_if_missing "${WORKSPACE_ENV_PATH}" HF_HOME "${DEFAULT_HF_HOME}"
append_export_if_missing "${WORKSPACE_ENV_PATH}" HUGGINGFACE_HUB_CACHE "${DEFAULT_HUB_CACHE}"
append_export_if_missing "${WORKSPACE_ENV_PATH}" HF_DATASETS_CACHE "${DEFAULT_DATASETS_CACHE}"
append_export_if_missing "${WORKSPACE_ENV_PATH}" TRANSFORMERS_CACHE "${DEFAULT_TRANSFORMERS_CACHE}"
append_export_if_missing "${WORKSPACE_ENV_PATH}" UV_CACHE_DIR "${DEFAULT_UV_CACHE_DIR}"
append_export_if_missing "${WORKSPACE_ENV_PATH}" UV_PROJECT_ENVIRONMENT "${WORKSPACE_VENV}"

cp "${WORKSPACE_ENV_PATH}" "${ROOT_ENV_PATH}"
chmod 600 "${ROOT_ENV_PATH}"

if [ -f "${WORKSPACE_KEY_PATH}" ]; then
  cp "${WORKSPACE_KEY_PATH}" "${ROOT_KEY_PATH}"
  chmod 600 "${ROOT_KEY_PATH}"
fi

if [ -f "${ROOT_KEY_PATH}" ]; then
  cat > "${ROOT_SSH_CONFIG_PATH}" <<EOF
Host github.com
  HostName github.com
  User git
  IdentityFile ${ROOT_KEY_PATH}
  IdentitiesOnly yes
  StrictHostKeyChecking accept-new
EOF
  chmod 600 "${ROOT_SSH_CONFIG_PATH}"
  export GIT_SSH_COMMAND="ssh -F ${ROOT_SSH_CONFIG_PATH}"
fi

cat > "${PROFILE_HOOK_PATH}" <<EOF
if [ -f "${WORKSPACE_ENV_PATH}" ]; then
  set -a
  . "${WORKSPACE_ENV_PATH}"
  set +a
fi
export PATH="${WORKSPACE_VENV}/bin:${UV_BIN_DIR}:\${PATH}"
if [ -f "${ROOT_SSH_CONFIG_PATH}" ]; then
  export GIT_SSH_COMMAND="ssh -F ${ROOT_SSH_CONFIG_PATH}"
fi
EOF
chmod 644 "${PROFILE_HOOK_PATH}"

ensure_source_line /root/.bashrc ". ${PROFILE_HOOK_PATH}"
ensure_source_line /root/.bash_profile ". ${PROFILE_HOOK_PATH}"
ensure_source_line /root/.profile ". ${PROFILE_HOOK_PATH}"

mkdir -p \
  "${TORSIONQUANT_RUNS_ROOT}" \
  "${HF_HOME}" \
  "${HUGGINGFACE_HUB_CACHE}" \
  "${HF_DATASETS_CACHE}" \
  "${TRANSFORMERS_CACHE}" \
  "${UV_CACHE_DIR}"

if [ -f "${PROFILE_HOOK_PATH}" ]; then
  # shellcheck disable=SC1090
  . "${PROFILE_HOOK_PATH}"
fi

if [ -z "${REPO_ROOT}" ]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

mkdir -p "${WORKSPACE_ROOT}" "${MISC_ROOT}"
if [ -d "${QLIP_ALGORITHMS_DIR}/.git" ]; then
  git -C "${QLIP_ALGORITHMS_DIR}" fetch origin "${QLIP_ALGORITHMS_BRANCH}"
  git -C "${QLIP_ALGORITHMS_DIR}" checkout "${QLIP_ALGORITHMS_BRANCH}"
  git -C "${QLIP_ALGORITHMS_DIR}" pull --ff-only origin "${QLIP_ALGORITHMS_BRANCH}"
else
  git clone --branch "${QLIP_ALGORITHMS_BRANCH}" "${QLIP_ALGORITHMS_GIT_URL}" "${QLIP_ALGORITHMS_DIR}"
fi

if [ "${INSTALL_PYTHON_RUNTIME}" = "1" ]; then
  export PATH="${UV_BIN_DIR}:${PATH}"
  if [ ! -x "${UV_BIN}" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  if [ ! -x "${WORKSPACE_VENV}/bin/python" ]; then
    "${UV_BIN}" venv "${WORKSPACE_VENV}"
  fi
  cd "${REPO_ROOT}"
  "${UV_BIN}" sync
fi

echo "Bootstrap complete."
echo "workspace root: ${WORKSPACE_ROOT}"
echo "misc root: ${MISC_ROOT}"
echo "repo root: ${REPO_ROOT}"
echo "env file: ${WORKSPACE_ENV_PATH}"
echo "root env mirror: ${ROOT_ENV_PATH}"
if [ -n "${resolved_key_path}" ]; then
  echo "github key: ${WORKSPACE_KEY_PATH}"
fi
echo "qlip algorithms dir: ${QLIP_ALGORITHMS_DIR}"
echo "runs root: ${TORSIONQUANT_RUNS_ROOT}"
echo "workspace venv: ${WORKSPACE_VENV}"
