#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-/tmp/ple_clean_aqlm_configs}"
mkdir -p "$OUT_DIR"

TRAIN_TOKENS_VALUE="${TRAIN_TOKENS:-0}"
KMEANS_ITERS_VALUE="${KMEANS_ITERS:-4}"
ASSIGN_CHUNK_VALUE="${ASSIGN_CHUNK:-4096}"
KMEANS_CHUNK_VALUE="${KMEANS_CHUNK:-4096}"
PROFILE_VALUE="${PROFILE:-light}"
SAVE_PAYLOAD_VALUE="${SAVE_PAYLOAD:-true}"
VERBOSE_VALUE="${VERBOSE:-false}"
AQLM_REFIT_ITERS_VALUE="${AQLM_REFIT_ITERS:-1}"
TRAIN_TOKEN_SOURCE_VALUE="${TRAIN_TOKEN_SOURCE:-positive_weight}"
ROW_WEIGHTING_VALUE="${ROW_WEIGHTING:-calibration_view}"
ROW_WEIGHT_VIEW_FILE_VALUE="${ROW_WEIGHT_VIEW_FILE:-/workspace/logs/calibration-data/gemma4_ultimate_v0/views/U_random256_5120.jsonl}"
ROW_WEIGHT_MAX_RECORDS_VALUE="${ROW_WEIGHT_MAX_RECORDS:-256}"
ROW_WEIGHT_POWER_VALUE="${ROW_WEIGHT_POWER:-1.0}"
ROW_WEIGHT_CLIP_VALUE="${ROW_WEIGHT_CLIP:-30}"
ROW_WEIGHT_SMOOTHING_VALUE="${ROW_WEIGHT_SMOOTHING:-0.0}"
OBJECTIVE_WEIGHTING_VALUE="${OBJECTIVE_WEIGHTING:-consumer_diag}"
OBJECTIVE_WEIGHT_CLIP_VALUE="${OBJECTIVE_WEIGHT_CLIP:-30}"
OBJECTIVE_WEIGHT_POWER_VALUE="${OBJECTIVE_WEIGHT_POWER:-1.0}"
OBJECTIVE_METRIC_SHRINKAGE_VALUE="${OBJECTIVE_METRIC_SHRINKAGE:-0.0}"
OBJECTIVE_METRIC_EIG_FLOOR_VALUE="${OBJECTIVE_METRIC_EIG_FLOOR:-0.0}"
OBJECTIVE_METRIC_EIG_CEIL_VALUE="${OBJECTIVE_METRIC_EIG_CEIL:-0.0}"
OBJECTIVE_METRIC_IDENTITY_MIX_VALUE="${OBJECTIVE_METRIC_IDENTITY_MIX:-0.0}"
OBJECTIVE_WEIGHT_SHARDS_VALUE="${OBJECTIVE_WEIGHT_SHARDS:-1}"
OBJECTIVE_WEIGHT_TRIM_FRACTION_VALUE="${OBJECTIVE_WEIGHT_TRIM_FRACTION:-0.0}"
OBJECTIVE_WEIGHT_TRACE_NORMALIZE_VALUE="${OBJECTIVE_WEIGHT_TRACE_NORMALIZE:-false}"
OBJECTIVE_WEIGHT_SHARD_EIG_FLOOR_VALUE="${OBJECTIVE_WEIGHT_SHARD_EIG_FLOOR:-0.0}"
OBJECTIVE_WEIGHT_SHARD_EIG_CEIL_VALUE="${OBJECTIVE_WEIGHT_SHARD_EIG_CEIL:-0.0}"
OBJECTIVE_WEIGHT_PROFILE_VALUE="${OBJECTIVE_WEIGHT_PROFILE:-light}"
OBJECTIVE_WEIGHT_MAX_RECORDS_VALUE="${OBJECTIVE_WEIGHT_MAX_RECORDS:-256}"
OBJECTIVE_WEIGHT_MAX_BATCHES_VALUE="${OBJECTIVE_WEIGHT_MAX_BATCHES:-8}"
OBJECTIVE_WEIGHT_SEQ_LEN_VALUE="${OBJECTIVE_WEIGHT_SEQ_LEN:-512}"
OBJECTIVE_WEIGHT_BATCH_SIZE_VALUE="${OBJECTIVE_WEIGHT_BATCH_SIZE:-1}"
OBJECTIVE_WEIGHT_SAMPLES_VALUE="${OBJECTIVE_WEIGHT_SAMPLES:-1}"
OBJECTIVE_WEIGHT_TEMPERATURE_VALUE="${OBJECTIVE_WEIGHT_TEMPERATURE:-1.0}"
OBJECTIVE_WEIGHT_SEED_VALUE="${OBJECTIVE_WEIGHT_SEED:-123}"
MATERIALIZE_FOR_EVAL_VALUE="${MATERIALIZE_FOR_EVAL:-true}"
MATERIALIZE_TOKEN_CHUNK_VALUE="${MATERIALIZE_TOKEN_CHUNK:-4096}"
PV_TUNE_VALUE="${PV_TUNE:-false}"
PV_TUNE_STEPS_VALUE="${PV_TUNE_STEPS:-0}"
PV_TUNE_LR_VALUE="${PV_TUNE_LR:-1e-4}"
PV_TUNE_L2_VALUE="${PV_TUNE_L2:-1e-4}"
PV_TUNE_TAU_VALUE="${PV_TUNE_TAU:-1.0}"
PV_TUNE_PROFILE_VALUE="${PV_TUNE_PROFILE:-light}"
PV_TUNE_PROMPT_FILE_VALUE="${PV_TUNE_PROMPT_FILE:-}"
PV_TUNE_TEXT_FILE_VALUE="${PV_TUNE_TEXT_FILE:-/workspace/logs/calibration-data/gemma4_ultimate_v0/views/U_random256_5120.jsonl}"
PV_TUNE_MAX_RECORDS_VALUE="${PV_TUNE_MAX_RECORDS:-256}"
PV_TUNE_MAX_BATCHES_VALUE="${PV_TUNE_MAX_BATCHES:-16}"
PV_TUNE_HELDOUT_BATCHES_VALUE="${PV_TUNE_HELDOUT_BATCHES:-4}"
PV_TUNE_SEQ_LEN_VALUE="${PV_TUNE_SEQ_LEN:-512}"
PV_TUNE_BATCH_SIZE_VALUE="${PV_TUNE_BATCH_SIZE:-1}"
PV_TUNE_EVAL_BATCHES_VALUE="${PV_TUNE_EVAL_BATCHES:-4}"
PV_TUNE_LOG_EVERY_VALUE="${PV_TUNE_LOG_EVERY:-10}"
PV_TUNE_EVAL_STORAGE_DTYPES_VALUE="${PV_TUNE_EVAL_STORAGE_DTYPES:-bfloat16,float16}"
PV_TUNE_FINAL_CODEBOOK_DTYPE_VALUE="${PV_TUNE_FINAL_CODEBOOK_DTYPE:-compute_dtype}"
CANDIDATES_VALUE="${CANDIDATES:-g8_k128_m1_greedy}"

python - "$OUT_DIR" "$TRAIN_TOKENS_VALUE" "$KMEANS_ITERS_VALUE" "$ASSIGN_CHUNK_VALUE" "$KMEANS_CHUNK_VALUE" "$PROFILE_VALUE" "$SAVE_PAYLOAD_VALUE" "$VERBOSE_VALUE" "$CANDIDATES_VALUE" "$AQLM_REFIT_ITERS_VALUE" "$TRAIN_TOKEN_SOURCE_VALUE" "$ROW_WEIGHTING_VALUE" "$ROW_WEIGHT_VIEW_FILE_VALUE" "$ROW_WEIGHT_MAX_RECORDS_VALUE" "$ROW_WEIGHT_POWER_VALUE" "$ROW_WEIGHT_CLIP_VALUE" "$ROW_WEIGHT_SMOOTHING_VALUE" "$OBJECTIVE_WEIGHTING_VALUE" "$OBJECTIVE_WEIGHT_CLIP_VALUE" "$OBJECTIVE_WEIGHT_POWER_VALUE" "$OBJECTIVE_METRIC_SHRINKAGE_VALUE" "$OBJECTIVE_METRIC_EIG_FLOOR_VALUE" "$OBJECTIVE_METRIC_EIG_CEIL_VALUE" "$OBJECTIVE_METRIC_IDENTITY_MIX_VALUE" "$OBJECTIVE_WEIGHT_SHARDS_VALUE" "$OBJECTIVE_WEIGHT_TRIM_FRACTION_VALUE" "$OBJECTIVE_WEIGHT_TRACE_NORMALIZE_VALUE" "$OBJECTIVE_WEIGHT_SHARD_EIG_FLOOR_VALUE" "$OBJECTIVE_WEIGHT_SHARD_EIG_CEIL_VALUE" "$OBJECTIVE_WEIGHT_PROFILE_VALUE" "$OBJECTIVE_WEIGHT_MAX_RECORDS_VALUE" "$OBJECTIVE_WEIGHT_MAX_BATCHES_VALUE" "$OBJECTIVE_WEIGHT_SEQ_LEN_VALUE" "$OBJECTIVE_WEIGHT_BATCH_SIZE_VALUE" "$OBJECTIVE_WEIGHT_SAMPLES_VALUE" "$OBJECTIVE_WEIGHT_TEMPERATURE_VALUE" "$OBJECTIVE_WEIGHT_SEED_VALUE" "$MATERIALIZE_FOR_EVAL_VALUE" "$MATERIALIZE_TOKEN_CHUNK_VALUE" "$PV_TUNE_VALUE" "$PV_TUNE_STEPS_VALUE" "$PV_TUNE_LR_VALUE" "$PV_TUNE_L2_VALUE" "$PV_TUNE_TAU_VALUE" "$PV_TUNE_PROFILE_VALUE" "$PV_TUNE_PROMPT_FILE_VALUE" "$PV_TUNE_TEXT_FILE_VALUE" "$PV_TUNE_MAX_RECORDS_VALUE" "$PV_TUNE_MAX_BATCHES_VALUE" "$PV_TUNE_HELDOUT_BATCHES_VALUE" "$PV_TUNE_SEQ_LEN_VALUE" "$PV_TUNE_BATCH_SIZE_VALUE" "$PV_TUNE_EVAL_BATCHES_VALUE" "$PV_TUNE_LOG_EVERY_VALUE" "$PV_TUNE_EVAL_STORAGE_DTYPES_VALUE" "$PV_TUNE_FINAL_CODEBOOK_DTYPE_VALUE" <<'PY'
from __future__ import annotations

from pathlib import Path
import sys

out_dir = Path(sys.argv[1])
train_tokens = sys.argv[2]
kmeans_iters = int(sys.argv[3])
assign_chunk = int(sys.argv[4])
kmeans_chunk = int(sys.argv[5])
profile = sys.argv[6]
save_payload = sys.argv[7].strip().lower() in {"1", "true", "yes", "y"}
verbose = sys.argv[8].strip().lower() in {"1", "true", "yes", "y"}
candidate_filter = sys.argv[9].strip()
aqlm_refit_iters = int(sys.argv[10])
train_token_source = sys.argv[11]
row_weighting = sys.argv[12]
row_weight_view_file = sys.argv[13]
row_weight_max_records = int(sys.argv[14])
row_weight_power = float(sys.argv[15])
row_weight_clip = float(sys.argv[16])
row_weight_smoothing = float(sys.argv[17])
objective_weighting = sys.argv[18]
objective_weight_clip = float(sys.argv[19])
objective_weight_power = float(sys.argv[20])
objective_metric_shrinkage = float(sys.argv[21])
objective_metric_eig_floor = float(sys.argv[22])
objective_metric_eig_ceil = float(sys.argv[23])
objective_metric_identity_mix = float(sys.argv[24])
objective_weight_shards = int(sys.argv[25])
objective_weight_trim_fraction = float(sys.argv[26])
objective_weight_trace_normalize = sys.argv[27].strip().lower() in {"1", "true", "yes", "y"}
objective_weight_shard_eig_floor = float(sys.argv[28])
objective_weight_shard_eig_ceil = float(sys.argv[29])
objective_weight_profile = sys.argv[30]
objective_weight_max_records = int(sys.argv[31])
objective_weight_max_batches = int(sys.argv[32])
objective_weight_seq_len = int(sys.argv[33])
objective_weight_batch_size = int(sys.argv[34])
objective_weight_samples = int(sys.argv[35])
objective_weight_temperature = float(sys.argv[36])
objective_weight_seed = int(sys.argv[37])
materialize_for_eval = sys.argv[38].strip().lower() in {"1", "true", "yes", "y"}
materialize_token_chunk = int(sys.argv[39])
pv_tune = sys.argv[40].strip().lower() in {"1", "true", "yes", "y"}
pv_tune_steps = int(sys.argv[41])
pv_tune_lr = float(sys.argv[42])
pv_tune_l2 = float(sys.argv[43])
pv_tune_tau = float(sys.argv[44])
pv_tune_profile = sys.argv[45]
pv_tune_prompt_file = sys.argv[46]
pv_tune_text_file = sys.argv[47]
pv_tune_max_records = int(sys.argv[48])
pv_tune_max_batches = int(sys.argv[49])
pv_tune_heldout_batches = int(sys.argv[50])
pv_tune_seq_len = int(sys.argv[51])
pv_tune_batch_size = int(sys.argv[52])
pv_tune_eval_batches = int(sys.argv[53])
pv_tune_log_every = int(sys.argv[54])
pv_tune_eval_storage_dtypes = sys.argv[55]
pv_tune_final_codebook_dtype = sys.argv[56]

candidates = [
    ("g8_k128_m1_greedy", 8, 128, 1, "greedy", 1),
    ("g8_k16_m2_beam4", 8, 16, 2, "beam", 4),
    ("g8_k16_m2_beam8", 8, 16, 2, "beam", 8),
    ("g8_k32_m2_beam4", 8, 32, 2, "beam", 4),
    ("g8_k32_m2_beam8", 8, 32, 2, "beam", 8),
    ("g16_k2048_m1_greedy", 16, 2048, 1, "greedy", 1),
    ("g32_k4096_m1_greedy", 32, 4096, 1, "greedy", 1),
    ("ref_g8_k256_m1_greedy", 8, 256, 1, "greedy", 1),
    ("ref_g8_k32_m2_beam4", 8, 32, 2, "beam", 4),
]
if candidate_filter and candidate_filter.lower() != "all":
    wanted = {item.strip() for item in candidate_filter.split(",") if item.strip()}
    candidates = [candidate for candidate in candidates if candidate[0] in wanted]
    missing = wanted.difference({candidate[0] for candidate in candidates})
    if missing:
        raise SystemExit(f"Unknown CANDIDATES entries: {sorted(missing)}")

run_list = []
for name, group_size, num_codes, stages, assignment, beam in candidates:
    objective_tag = objective_weighting.replace("/", "_").replace(".", "p").replace("-", "_")
    objective_power_tag = str(objective_weight_power).replace(".", "p").replace("-", "m")
    objective_clip_tag = str(objective_weight_clip).replace(".", "p").replace("-", "m")
    objective_shrinkage_tag = str(objective_metric_shrinkage).replace(".", "p").replace("-", "m")
    objective_floor_tag = str(objective_metric_eig_floor).replace(".", "p").replace("-", "m")
    objective_ceil_tag = str(objective_metric_eig_ceil).replace(".", "p").replace("-", "m")
    objective_identity_tag = str(objective_metric_identity_mix).replace(".", "p").replace("-", "m")
    objective_trim_tag = str(objective_weight_trim_fraction).replace(".", "p").replace("-", "m")
    objective_trace_tag = "tn1" if objective_weight_trace_normalize else "tn0"
    objective_samples_tag = str(objective_weight_samples).replace(".", "p").replace("-", "m")
    objective_temperature_tag = str(objective_weight_temperature).replace(".", "p").replace("-", "m")
    pv_tag = ""
    if pv_tune:
        pv_lr_tag = str(pv_tune_lr).replace(".", "p").replace("-", "m")
        pv_l2_tag = str(pv_tune_l2).replace(".", "p").replace("-", "m")
        pv_tau_tag = str(pv_tune_tau).replace(".", "p").replace("-", "m")
        pv_dtype_tag = pv_tune_final_codebook_dtype.replace(".", "p").replace("-", "m")
        pv_tag = f"_pv{pv_tune_steps}_lr{pv_lr_tag}_l2{pv_l2_tag}_tau{pv_tau_tag}_cb{pv_dtype_tag}"
    run_name = (
        f"gemma4_e2b_it_bf16_ple_clean_aqlm_{name}"
        f"_calibUrandom256x5120_obj{objective_tag}_op{objective_power_tag}_oc{objective_clip_tag}"
        f"_oms{objective_shrinkage_tag}_of{objective_floor_tag}_oe{objective_ceil_tag}"
        f"_omi{objective_identity_tag}_osh{objective_weight_shards}_otr{objective_trim_tag}_{objective_trace_tag}"
        f"_ob{objective_weight_max_batches}"
        f"_os{objective_samples_tag}_ot{objective_temperature_tag}"
        f"_refit{aqlm_refit_iters}{pv_tag}_dist_proxy_{profile}"
    )
    step_name = f"ple_clean_aqlm_{name}_refit{aqlm_refit_iters}"
    path = out_dir / f"{run_name}.yaml"
    run_list.append(path)
    path.write_text(
        f"""run:
  name: {run_name}
  seed: 123

pipeline:
  - step: load
    name: load_model
    use: gemma4_e2b_it_bf16
  - step: ple_aqlm_coding
    name: {step_name}
    use: {step_name}
  - step: eval
    name: eval_dist_proxy
    use: dist_proxy_{profile}

load:
  gemma4_e2b_it_bf16:
    kind: hf_causal_lm
    hf_id: google/gemma-4-E2B-it
    dtype: bfloat16
    device: cuda
    processor: auto

ple_aqlm_coding:
  {step_name}:
    target: model.language_model.embed_tokens_per_layer
    group_size: {group_size}
    num_codes: {num_codes}
    stages: {stages}
    assignment: {assignment}
    beam_size: {beam}
    train_tokens: {train_tokens}
    train_token_source: {train_token_source}
    aqlm_refit_iters: {aqlm_refit_iters}
    kmeans_iters: {kmeans_iters}
    kmeans_chunk: {kmeans_chunk}
    assign_chunk: {assign_chunk}
    row_weighting: {row_weighting}
    row_weight_view_file: {row_weight_view_file}
    row_weight_max_records: {row_weight_max_records}
    row_weight_power: {row_weight_power}
    row_weight_clip: {row_weight_clip}
    row_weight_smoothing: {row_weight_smoothing}
    objective_weighting: {objective_weighting}
    objective_weight_clip: {objective_weight_clip}
    objective_weight_power: {objective_weight_power}
    objective_metric_shrinkage: {objective_metric_shrinkage}
    objective_metric_eig_floor: {objective_metric_eig_floor}
    objective_metric_eig_ceil: {objective_metric_eig_ceil}
    objective_metric_identity_mix: {objective_metric_identity_mix}
    objective_weight_shards: {objective_weight_shards}
    objective_weight_trim_fraction: {objective_weight_trim_fraction}
    objective_weight_trace_normalize: {str(objective_weight_trace_normalize).lower()}
    objective_weight_shard_eig_floor: {objective_weight_shard_eig_floor}
    objective_weight_shard_eig_ceil: {objective_weight_shard_eig_ceil}
    objective_weight_profile: {objective_weight_profile}
    objective_weight_max_records: {objective_weight_max_records}
    objective_weight_max_batches: {objective_weight_max_batches}
    objective_weight_seq_len: {objective_weight_seq_len}
    objective_weight_batch_size: {objective_weight_batch_size}
    objective_weight_samples: {objective_weight_samples}
    objective_weight_temperature: {objective_weight_temperature}
    objective_weight_seed: {objective_weight_seed}
    materialize_for_eval: {str(materialize_for_eval).lower()}
    materialize_token_chunk: {materialize_token_chunk}
    pv_tune: {str(pv_tune).lower()}
    pv_tune_steps: {pv_tune_steps}
    pv_tune_lr: {pv_tune_lr}
    pv_tune_l2: {pv_tune_l2}
    pv_tune_tau: {pv_tune_tau}
    pv_tune_profile: {pv_tune_profile}
    pv_tune_prompt_file: {pv_tune_prompt_file}
    pv_tune_text_file: {pv_tune_text_file}
    pv_tune_max_records: {pv_tune_max_records}
    pv_tune_max_batches: {pv_tune_max_batches}
    pv_tune_heldout_batches: {pv_tune_heldout_batches}
    pv_tune_seq_len: {pv_tune_seq_len}
    pv_tune_batch_size: {pv_tune_batch_size}
    pv_tune_eval_batches: {pv_tune_eval_batches}
    pv_tune_log_every: {pv_tune_log_every}
    pv_tune_eval_storage_dtypes: {pv_tune_eval_storage_dtypes}
    pv_tune_final_codebook_dtype: {pv_tune_final_codebook_dtype}
    reconstruction_sample_tokens: 2048
    save_payload: {str(save_payload).lower()}
    verbose: {str(verbose).lower()}

eval:
  dist_proxy_{profile}:
    method: distribution_proxy
    profile: {profile}
    teacher:
      hf_id: google/gemma-4-E2B-it
      dtype: bfloat16
      device: cuda
""",
        encoding="utf-8",
    )

(out_dir / "run_order.txt").write_text("\n".join(str(path) for path in run_list) + "\n", encoding="utf-8")
print(f"Generated {len(run_list)} configs in {out_dir}")
PY

while IFS= read -r config; do
  bash scripts/run_thestage_pipeline.sh "$config" --force
done < "$OUT_DIR/run_order.txt"
