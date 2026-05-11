# Calibration Data Notes

This note tracks the current calibration-data issue for Gemma compression
experiments. It is intentionally about data shape and preprocessing, not model
quality.

## Sources

### Bartowski v5

- Config path today: `dataset: text` with `data_files` pointing to
  `calibration_datav5.txt`.
- Source URL:
  `https://gist.githubusercontent.com/bartowski1182/82ae9b520227f57d79ba04add13d0d0d/raw/ce111d8971a07caebd8234ef336b2102d6c5fb85/calibration_datav5.txt`
- Measured raw file shape, downloaded 2026-05-11:
  - `6033` lines
  - `1,715,463` UTF-8 bytes
  - `246,146` whitespace-delimited words
  - `873` blank lines
- Structure observed locally:
  - first section is normal text/code/markdown-like material with blank-line
    boundaries;
  - in 1-based line numbers, line `2482` starts the huge nonblank block; in
    0-based JSON metadata, this is line `2481`;
  - 0-based line `2481` is a boundary-glue record combining unrelated text,
    so the current atomic splitter uses head `0..2480`, skips line `2481`,
    and starts the line-oriented tail at `2482`;
  - the tail block is about `1,449,265` bytes and `3552` physical lines;
  - treating every physical line as a document is not correct for the first
    section, but treating the huge tail as one document is also not useful.

### MLX calibration v5

- Config path today: `dataset: mlx_lm_calibration_v5`.
- Hugging Face dataset: `mlx-community/mlx_lm_calibration_v5`.
- The HF dataset has one `train` row and one `text` column. The dataset card
  says it was created from Tristan Druyen's
  `calibration_data_v5_rc.txt`.
- Source URL used by the dataset card:
  `https://gist.githubusercontent.com/tristandruyen/9e207a95c7d75ddf37525d353e00659c/raw/571fda718462de863e5a0171078c175420c7649a/calibration_data_v5_rc.txt`
- Measured raw source file shape, downloaded 2026-05-11:
  - `4801` newline-terminated lines, plus one final unterminated record under
    line-oriented tools;
  - `437,065` UTF-8 bytes;
  - `56,827` whitespace-delimited words;
  - `1198` blank lines.
- Structure observed locally:
  - the HF dataset preserves the whole source text in one row;
  - blank-line splitting produces `1152` blocks;
  - the largest blank-line block is about `22,132` bytes.

## Current Pipeline Problem

The existing `pipeline.datasets` path treats `dataset: text` through
Hugging Face's text loader. For Bartowski, this makes each physical line a row.
Then `_load_joined_text_encoding` and `load_token_batches` drop blank rows and
join all remaining rows with `"\n\n"`.

For Bartowski this means:

- document boundaries from blank lines are lost;
- every physical line receives an artificial paragraph break;
- the huge line-oriented tail and the paragraph-like head are handled with the
  same rule;
- the resolved `calib141x5120` configs request `721,920` tokens, but the
  previously measured effective Bartowski run was only `82 x 5120 = 419,840`
  tokens.

For MLX, the same code path is less destructive because the HF dataset exposes
the entire calibration text as one row. The current behavior difference is
therefore accidental, not a deliberate data contract.

## New Submodule Direction

The initial data submodule is `pipeline.data`.

Current first pieces:

- `CalibrationDocument`: source-tagged text unit with boundary metadata.
- `build_calibration_documents(...)`: pure text normalization/splitting.
- `merge_calibration_documents(...)`: source-order merge with exact-text
  dedupe.
- `profile_calibration_documents(...)`: lightweight profile for documents.

Initial document modes:

- `whole`: keep one source as one document.
- `nonempty_lines`: explicit line-document mode for comparison and legacy
  behavior.
- `blank_blocks`: split on blank-line boundaries.
- `v5_hybrid`: split on blank-line boundaries, but if a blank block is very
  large, split that block into nonempty lines.

The next data-prep layer is `pipeline.data.atomic` plus
`scripts/build_calibration_atomic.py`. It reads raw text files as whole blobs and
writes atomic JSONL rows before any tokenizer/window packing:

- Bartowski head uses markdown-aware blank-block splitting and preserves fenced
  code blocks.
- Bartowski tail uses one non-empty physical line per atomic sample.
- MLX uses a hybrid blank-block splitter, then line-splits coarse blocks that
  look like many independent records.
- Hygiene filtering is intentionally minimal: empty rows, tiny non-code rows,
  repeated-line garbage, mojibake, whitespace garbage, and exact normalized
  duplicates.
- Long-record repair is explicit and reported separately. It currently handles
  two narrow cases: generated prompt/answer line groups inside one blank block,
  and long multi-line blocks that are better treated as physical line records.
  Known boundary-glue artifacts are dropped with a dedicated `boundary_glue`
  reason instead of being silently merged into neighboring samples.

The view layer is `pipeline.data.views` plus
`scripts/build_calibration_views.py`. Atomic samples are not final context
windows: the view builder slices atoms longer than the target context and packs
short atoms with explicit `atomic_ids` and `source_counts` metadata. Smoke
artifacts currently use `ctx_len=5120` and deterministic first-fit decreasing
packing:

- `A0_old_bartowski`: old production Bartowski raw text-loader path, capped to
  the same smoke budget.
- `A1_bartowski_atomic_5120`: Bartowski atomic splitter only.
- `A2_mlx_atomic_5120`: MLX atomic splitter only.
- `A3_merged_exact_5120`: exact-dedup merged atomic pool.
- `A4_merged_source_balanced_5120`: merged pool packed separately by source and
  sampled with strict source-balance targets.

Pipeline configs should read A1-A4 with `dataset: json` and
`sample_mode: row_views`; this keeps each JSONL view row as one calibration
batch and avoids rejoining neighboring view rows as if they were one document.

Current generated artifacts live under the workspace-level results folder:

- `result-docs/gemma4/calibration-data/bartowski_atomic.jsonl`
- `result-docs/gemma4/calibration-data/mlx_atomic.jsonl`
- `result-docs/gemma4/calibration-data/merged_dedup_atomic.jsonl`
- `result-docs/gemma4/calibration-data/atomization_report.md`
- `result-docs/gemma4/calibration-data/overlap_report.json`
- `result-docs/gemma4/calibration-data/overlap_near_duplicates.jsonl`

The first generation pass used no tokenizer, so `token_len` is `null` and the
Gemma token histogram is intentionally absent. Cross-source merge currently
dedupes exact normalized hashes; near duplicates are reported for review and
are not removed from `merged_dedup_atomic.jsonl`.

The important rule is that data shape becomes explicit before tokenization.
Token-based packing into `seq_len` windows should happen after source merge and
after document-boundary decisions are visible in metadata.
