from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any


DATASET_ALIASES = {
    "wikitext2": ("wikitext", "wikitext-2-v1"),
    "wikitext2-raw": ("wikitext", "wikitext-2-raw-v1"),
}


@dataclass(frozen=True)
class BatchSpec:
    dataset: str
    split: str
    n_samples: int | None
    seq_len: int
    sample_mode: str
    join_texts_with: str


def resolve_dataset_name(name: str) -> tuple[str, str | None]:
    return DATASET_ALIASES.get(name, (name, None))


def load_token_batches(
    data_cfg: dict[str, Any],
    tokenizer: Any,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "datasets is required for loading calibration/eval data. Install requirements.txt."
        ) from exc

    spec = BatchSpec(
        dataset=data_cfg["dataset"],
        split=data_cfg["split"],
        n_samples=int(data_cfg["n_samples"]) if data_cfg.get("n_samples") is not None else None,
        seq_len=int(data_cfg["seq_len"]),
        sample_mode=data_cfg.get("sample_mode", "random_rows"),
        join_texts_with=data_cfg.get("join_texts_with", "\n\n"),
    )

    dataset_name, subset = resolve_dataset_name(spec.dataset)
    dataset = load_dataset(dataset_name, subset, split=spec.split)

    if spec.sample_mode == "random_rows":
        batches, rows = _load_random_rows(dataset=dataset, tokenizer=tokenizer, spec=spec, seed=seed)
        snapshot = {
            "dataset": spec.dataset,
            "split": spec.split,
            "sample_mode": spec.sample_mode,
            "n_samples": spec.n_samples,
            "actual_n_samples": len(batches),
            "seq_len": spec.seq_len,
            "seed": seed,
            "rows": rows,
        }
    elif spec.sample_mode == "joined_random_windows":
        batches, windows, source_meta = _load_joined_random_windows(dataset=dataset, tokenizer=tokenizer, spec=spec, seed=seed)
        snapshot = {
            "dataset": spec.dataset,
            "split": spec.split,
            "sample_mode": spec.sample_mode,
            "n_samples": spec.n_samples,
            "actual_n_samples": len(batches),
            "seq_len": spec.seq_len,
            "seed": seed,
            **source_meta,
            "windows": windows,
        }
    elif spec.sample_mode == "joined_chunks":
        batches, chunks, source_meta = _load_joined_chunks(dataset=dataset, tokenizer=tokenizer, spec=spec)
        snapshot = {
            "dataset": spec.dataset,
            "split": spec.split,
            "sample_mode": spec.sample_mode,
            "actual_n_samples": len(batches),
            "seq_len": spec.seq_len,
            "seed": seed,
            **source_meta,
            "chunks": chunks,
        }
    else:
        raise ValueError(f"Unsupported data.sample_mode: {spec.sample_mode}")

    return batches, snapshot


def _load_random_rows(
    dataset: Any,
    tokenizer: Any,
    spec: BatchSpec,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if spec.n_samples is None:
        raise ValueError("data.n_samples is required for random_rows mode.")

    usable_rows = [idx for idx, text in enumerate(dataset["text"]) if text and text.strip()]
    if len(usable_rows) < spec.n_samples:
        raise ValueError(
            f"Dataset {spec.dataset}:{spec.split} has only {len(usable_rows)} usable rows,"
            f" need {spec.n_samples}."
        )

    rng = random.Random(seed)
    selected_rows = rng.sample(usable_rows, spec.n_samples)

    batches: list[dict[str, Any]] = []
    snapshot_rows: list[dict[str, Any]] = []
    for row_index in selected_rows:
        text = dataset[row_index]["text"]
        encoded = tokenizer(
            text,
            truncation=True,
            max_length=spec.seq_len,
            return_tensors="pt",
        )
        if encoded["input_ids"].shape[1] < 2:
            continue
        batches.append(encoded)
        snapshot_rows.append(
            {
                "row_index": row_index,
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "token_count": int(encoded["input_ids"].shape[1]),
            }
        )

    if len(batches) != spec.n_samples:
        raise ValueError(
            f"Could not create {spec.n_samples} token batches. Created {len(batches)}."
        )

    return batches, snapshot_rows


def _load_joined_chunks(
    dataset: Any,
    tokenizer: Any,
    spec: BatchSpec,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    usable_texts = [text for text in dataset["text"] if text and text.strip()]
    if not usable_texts:
        raise ValueError(f"Dataset {spec.dataset}:{spec.split} has no usable text rows.")

    joined_text = spec.join_texts_with.join(usable_texts)
    encoded = tokenizer(joined_text, return_tensors="pt")
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask")
    total_tokens = int(input_ids.shape[1])
    available_chunks = total_tokens // spec.seq_len
    if available_chunks == 0:
        raise ValueError(
            f"Dataset {spec.dataset}:{spec.split} has only {total_tokens} joined tokens,"
            f" which is less than one chunk of length {spec.seq_len}."
        )
    target_chunks = available_chunks if spec.n_samples is None else min(spec.n_samples, available_chunks)

    batches: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    for chunk_index in range(target_chunks):
        start = chunk_index * spec.seq_len
        end = start + spec.seq_len
        batch = {"input_ids": input_ids[:, start:end]}
        if attention_mask is not None:
            batch["attention_mask"] = attention_mask[:, start:end]
        batches.append(batch)
        chunks.append({"chunk_index": chunk_index, "token_start": start, "token_end": end})

    source_meta = {
        "joined_text_sha256": hashlib.sha256(joined_text.encode("utf-8")).hexdigest(),
        "source_row_count": len(usable_texts),
        "total_token_count": total_tokens,
        "available_chunks": available_chunks,
    }
    return batches, chunks, source_meta


def _load_joined_random_windows(
    dataset: Any,
    tokenizer: Any,
    spec: BatchSpec,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if spec.n_samples is None:
        raise ValueError("data.n_samples is required for joined_random_windows mode.")

    usable_texts = [text for text in dataset["text"] if text and text.strip()]
    if not usable_texts:
        raise ValueError(f"Dataset {spec.dataset}:{spec.split} has no usable text rows.")

    joined_text = spec.join_texts_with.join(usable_texts)
    encoded = tokenizer(joined_text, return_tensors="pt")
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask")
    total_tokens = int(input_ids.shape[1])
    max_start = total_tokens - spec.seq_len - 1
    if max_start < 0:
        raise ValueError(
            f"Dataset {spec.dataset}:{spec.split} has only {total_tokens} joined tokens,"
            f" which is less than one window of length {spec.seq_len}."
        )

    rng = random.Random(seed)
    batches: list[dict[str, Any]] = []
    windows: list[dict[str, Any]] = []
    for window_index in range(spec.n_samples):
        start = rng.randint(0, max_start)
        end = start + spec.seq_len
        batch = {"input_ids": input_ids[:, start:end]}
        if attention_mask is not None:
            batch["attention_mask"] = attention_mask[:, start:end]
        batches.append(batch)
        windows.append({"window_index": window_index, "token_start": start, "token_end": end})

    source_meta = {
        "joined_text_sha256": hashlib.sha256(joined_text.encode("utf-8")).hexdigest(),
        "source_row_count": len(usable_texts),
        "total_token_count": total_tokens,
        "max_start": max_start,
    }
    return batches, windows, source_meta
