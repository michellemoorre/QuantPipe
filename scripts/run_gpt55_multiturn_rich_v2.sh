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

export TORSIONQUANT_RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"
export WORKSPACE_VENV="${WORKSPACE_VENV}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${MISC_ROOT}/cache/uv}"

if [ ! -x "${WORKSPACE_VENV}/bin/python" ]; then
  echo "Missing ${WORKSPACE_VENV}/bin/python"
  echo "Run bash scripts/setup_thestage_container.sh once on this container first."
  exit 1
fi

cd "${REPO_ROOT}"

PYTHON="${WORKSPACE_VENV}/bin/python"
log() {
  printf '[%s] [gpt55-multiturn] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*" >&2
}

GEMMA_MODEL="${GEMMA_MODEL:-google/gemma-4-E2B-it}"
TOKENIZER="${TOKENIZER:-${GEMMA_MODEL}}"
OPENAI_ENV_FILE="${OPENAI_ENV_FILE:-${WORKSPACE_ENV_PATH}}"
EXP_DIR="${EXP_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gpt55_gemma4_multiturn/e2b_v3_rich}"
CARDS_DIR="${CARDS_DIR:-${EXP_DIR}/cards}"
CANDIDATE_DIR="${CANDIDATE_DIR:-${EXP_DIR}/candidates}"
SELECTED_DIR="${SELECTED_DIR:-${EXP_DIR}/selected}"
VIEW_DIR="${VIEW_DIR:-${EXP_DIR}/views}"
BASE_VIEW_FILE="${BASE_VIEW_FILE:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/views_smoke/A4_merged_source_balanced_5120.jsonl}"

N_CANDIDATES="${N_CANDIDATES:-96}"
CANDIDATES_PER_BUCKET="${CANDIDATES_PER_BUCKET:-8}"
THINKING_PER_BUCKET="${THINKING_PER_BUCKET:-2}"
SELECT_PER_BUCKET="${SELECT_PER_BUCKET:-6}"
SELECT_THINKING_PER_BUCKET="${SELECT_THINKING_PER_BUCKET:-1}"
CONVERSATION_TURNS="${CONVERSATION_TURNS:-3}"
OPENAI_MAX_OUTPUT_TOKENS="${OPENAI_MAX_OUTPUT_TOKENS:-1600}"
GEMMA_MAX_NEW_TOKENS="${GEMMA_MAX_NEW_TOKENS:-1024}"
GEMMA_TEMPERATURE="${GEMMA_TEMPERATURE:-1.0}"
GEMMA_TOP_P="${GEMMA_TOP_P:-0.95}"
GEMMA_TOP_K="${GEMMA_TOP_K:-64}"
GEMMA_REPETITION_PENALTY="${GEMMA_REPETITION_PENALTY:-1.03}"
MIN_TRACE_CHARS="${MIN_TRACE_CHARS:-4500}"
CTX_LEN="${CTX_LEN:-5120}"
MIXED_TOTAL_WINDOWS="${MIXED_TOTAL_WINDOWS:-64}"
TRACE_PACKING_POLICY="${TRACE_PACKING_POLICY:-unpacked}"
MULTISCALE_SPEC="${MULTISCALE_SPEC:-none}"
SEED="${SEED:-4242}"

mkdir -p "${CARDS_DIR}" "${CANDIDATE_DIR}" "${SELECTED_DIR}" "${VIEW_DIR}"

log "start model=${GEMMA_MODEL} tokenizer=${TOKENIZER} output=${EXP_DIR} multiscale=${MULTISCALE_SPEC}"
log "stage=cards start n_candidates=${N_CANDIDATES} candidates_per_bucket=${CANDIDATES_PER_BUCKET}"

"${PYTHON}" scripts/build_gemma4_multiturn_trace_cards.py \
  --output-dir "${CARDS_DIR}" \
  --profile rich \
  --trace-id-prefix "mt_rich_v2" \
  --n-candidates "${N_CANDIDATES}" \
  --candidates-per-bucket "${CANDIDATES_PER_BUCKET}" \
  --thinking-per-bucket "${THINKING_PER_BUCKET}" \
  --conversation-turns "${CONVERSATION_TURNS}" \
  --seed "${SEED}"
log "stage=cards done path=${CARDS_DIR}/gemma4_multiturn_trace_cards.jsonl"

log "stage=trace_farm start openai_model=gpt-5.5 conversation_turns=${CONVERSATION_TURNS} min_trace_chars=${MIN_TRACE_CHARS}"
"${PYTHON}" scripts/run_gemma4_multiturn_trace_farm.py \
  --trace-cards "${CARDS_DIR}/gemma4_multiturn_trace_cards.jsonl" \
  --output-dir "${CANDIDATE_DIR}" \
  --env-file "${OPENAI_ENV_FILE}" \
  --gemma-model "${GEMMA_MODEL}" \
  --openai-max-output-tokens "${OPENAI_MAX_OUTPUT_TOKENS}" \
  --gemma-max-new-tokens "${GEMMA_MAX_NEW_TOKENS}" \
  --gemma-temperature "${GEMMA_TEMPERATURE}" \
  --gemma-top-p "${GEMMA_TOP_P}" \
  --gemma-top-k "${GEMMA_TOP_K}" \
  --gemma-repetition-penalty "${GEMMA_REPETITION_PENALTY}" \
  --conversation-turns "${CONVERSATION_TURNS}" \
  --min-trace-chars "${MIN_TRACE_CHARS}" \
  --resume \
  --no-dry-run
log "stage=trace_farm done candidates=${CANDIDATE_DIR}/gemma4_multiturn_trace_candidates.jsonl"

log "stage=select start per_bucket=${SELECT_PER_BUCKET} thinking_per_bucket=${SELECT_THINKING_PER_BUCKET}"
"${PYTHON}" scripts/select_gemma4_multiturn_traces.py \
  --candidates "${CANDIDATE_DIR}/gemma4_multiturn_trace_candidates.jsonl" \
  --output-dir "${SELECTED_DIR}" \
  --per-bucket "${SELECT_PER_BUCKET}" \
  --thinking-per-bucket "${SELECT_THINKING_PER_BUCKET}" \
  --min-trace-chars "${MIN_TRACE_CHARS}"
log "stage=select done report=${SELECTED_DIR}/gemma4_multiturn_trace_selection_report.json"

SELECTED_TRACES="$("${PYTHON}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["selected_path"])' "${SELECTED_DIR}/gemma4_multiturn_trace_selection_report.json")"

VIEW_ARGS=(
  --selected-traces "${SELECTED_TRACES}"
  --output-dir "${VIEW_DIR}"
  --base-view-file "${BASE_VIEW_FILE}"
  --tokenizer "${TOKENIZER}"
  --ctx-len "${CTX_LEN}"
  --mixed-total-windows "${MIXED_TOTAL_WINDOWS}"
  --trace-packing-policy "${TRACE_PACKING_POLICY}"
)

case "$(printf '%s' "${MULTISCALE_SPEC}" | tr '[:upper:]' '[:lower:]')" in
  ""|"none"|"off"|"false"|"0") ;;
  *) VIEW_ARGS+=(--multiscale-spec "${MULTISCALE_SPEC}") ;;
esac

log "stage=views start selected=${SELECTED_TRACES} trace_packing_policy=${TRACE_PACKING_POLICY}"
"${PYTHON}" scripts/build_gemma4_multiturn_trace_calibration_views.py "${VIEW_ARGS[@]}"
log "stage=views done dir=${VIEW_DIR}"

echo "Selected traces: ${SELECTED_TRACES}"
echo "Views: ${VIEW_DIR}"
sed -n '1,220p' "${CANDIDATE_DIR}/gemma4_multiturn_trace_candidates_report.md"
sed -n '1,220p' "${SELECTED_DIR}/gemma4_multiturn_trace_selection_report.md"
sed -n '1,220p' "${VIEW_DIR}/gemma4_multiturn_trace_calibration_view_report.md"
