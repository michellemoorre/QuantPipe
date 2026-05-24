#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/workspace/logs/calibration-data/gemma4_e2b_data_v2_r4}"
OUTPUT_DIR="${TRAIN_V3_OUTPUT_DIR:-${DATA_ROOT}/train_v3}"
TOKENIZER_ID="${TOKENIZER_ID:-google/gemma-4-E2B-it}"
SEED="${SEED:-123}"
PYTHON_BIN="${PYTHON_BIN:-/workspace/misc/.venv/bin/python}"
if [ ! -x "${PYTHON_BIN}" ]; then
  PYTHON_BIN="python"
fi

SOURCE_ATOM="${SOURCE_ATOM:-${DATA_ROOT}/views/source_atoms.jsonl}"
SOURCE_ARGS=()
if [ -f "${SOURCE_ATOM}" ]; then
  SOURCE_ARGS+=(--source-atom "${SOURCE_ATOM}")
fi

SPLIT_ARGS=()
IFS=',' read -ra SPLITS <<< "${TRAIN_V3_SPLITS:-512:32768:4096,2048:16384:2048,5120:4096:512}"
for split in "${SPLITS[@]}"; do
  if [ -n "${split}" ]; then
    SPLIT_ARGS+=(--split-spec "${split}")
  fi
done

echo "Train v3 build:"
echo "  data_root=${DATA_ROOT}"
echo "  output_dir=${OUTPUT_DIR}"
echo "  source_atom=${SOURCE_ATOM}"
echo "  tokenizer=${TOKENIZER_ID}"
echo "  splits=${TRAIN_V3_SPLITS:-512:32768:4096,2048:16384:2048,5120:4096:512}"

"${PYTHON_BIN}" scripts/build_gemma4_e2b_train_v3.py \
  --output-dir "${OUTPUT_DIR}" \
  --tokenizer "${TOKENIZER_ID}" \
  --seed "${SEED}" \
  "${SOURCE_ARGS[@]}" \
  --hf-source "ultrachat=HuggingFaceH4/ultrachat_200k,train_sft,24000" \
  --hf-source "tulu3=allenai/tulu-3-sft-mixture,train,12000" \
  --hf-source "magpie=argilla/magpie-ultra-v0.1,train,12000" \
  --hf-source "sciq=allenai/sciq,train,6000" \
  --hf-source "gsm8k=openai/gsm8k:main,train,4000" \
  --hf-source "apps=codeparrot/apps,train,3000" \
  --hf-source "xlam=Salesforce/xlam-function-calling-60k,train,4000" \
  --exclude-source random_real_token_chimera \
  --group-ratio instruction_chat=0.35 \
  --group-ratio synthetic_hq=0.15 \
  --group-ratio math_science=0.15 \
  --group-ratio code=0.12 \
  --group-ratio tool_function=0.08 \
  --group-ratio self_calibration=0.08 \
  --group-ratio multilingual_general=0.05 \
  --group-ratio safety=0.02 \
  "${SPLIT_ARGS[@]}"

echo "Train v3 manifest:"
echo "  ${OUTPUT_DIR}/train_v3_manifest.json"
echo "Train v3 report:"
echo "  ${OUTPUT_DIR}/train_v3_report.md"
