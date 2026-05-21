#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-/tmp/ple_clean_aqlm_configs}"
mkdir -p "$OUT_DIR"

TRAIN_TOKENS_VALUE="${TRAIN_TOKENS:-65536}"
KMEANS_ITERS_VALUE="${KMEANS_ITERS:-4}"
ASSIGN_CHUNK_VALUE="${ASSIGN_CHUNK:-4096}"
KMEANS_CHUNK_VALUE="${KMEANS_CHUNK:-4096}"
PROFILE_VALUE="${PROFILE:-light}"
SAVE_PAYLOAD_VALUE="${SAVE_PAYLOAD:-true}"
VERBOSE_VALUE="${VERBOSE:-false}"
CANDIDATES_VALUE="${CANDIDATES:-all}"

python - "$OUT_DIR" "$TRAIN_TOKENS_VALUE" "$KMEANS_ITERS_VALUE" "$ASSIGN_CHUNK_VALUE" "$KMEANS_CHUNK_VALUE" "$PROFILE_VALUE" "$SAVE_PAYLOAD_VALUE" "$VERBOSE_VALUE" "$CANDIDATES_VALUE" <<'PY'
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

candidates = [
    ("g8_k128_m1_greedy", 128, 1, "greedy", 1),
    ("g8_k256_m1_greedy", 256, 1, "greedy", 1),
    ("g8_k16_m2_beam4", 16, 2, "beam", 4),
    ("g8_k32_m2_beam4", 32, 2, "beam", 4),
]
if candidate_filter and candidate_filter.lower() != "all":
    wanted = {item.strip() for item in candidate_filter.split(",") if item.strip()}
    candidates = [candidate for candidate in candidates if candidate[0] in wanted]
    missing = wanted.difference({candidate[0] for candidate in candidates})
    if missing:
        raise SystemExit(f"Unknown CANDIDATES entries: {sorted(missing)}")

run_list = []
for name, num_codes, stages, assignment, beam in candidates:
    run_name = f"gemma4_e2b_it_bf16_ple_clean_aqlm_{name}_train{train_tokens}_dist_proxy_{profile}"
    step_name = f"ple_clean_aqlm_{name}_train{train_tokens}"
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
    group_size: 8
    num_codes: {num_codes}
    stages: {stages}
    assignment: {assignment}
    beam_size: {beam}
    train_tokens: {train_tokens}
    kmeans_iters: {kmeans_iters}
    kmeans_chunk: {kmeans_chunk}
    assign_chunk: {assign_chunk}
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
