from __future__ import annotations

import hashlib
import inspect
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
    tokenizer: Any | None,
    seed: int,
    *,
    text_encoder: Any | None = None,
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
    encoder = text_encoder if text_encoder is not None else tokenizer
    if encoder is None:
        raise ValueError("load_token_batches requires a tokenizer or text_encoder.")

    base_snapshot = {
        "dataset": spec.dataset,
        "split": spec.split,
        "sample_mode": spec.sample_mode,
        "n_samples": spec.n_samples,
        "seq_len": spec.seq_len,
        "seed": seed,
    }

    if spec.sample_mode == "random_rows":
        batches, sample_snapshot = _load_random_rows(
            dataset=dataset,
            text_encoder=encoder,
            spec=spec,
            seed=seed,
        )
    elif spec.sample_mode == "joined_random_windows":
        batches, sample_snapshot = _load_joined_random_windows(
            dataset=dataset,
            text_encoder=encoder,
            spec=spec,
            seed=seed,
        )
    elif spec.sample_mode == "joined_chunks":
        batches, sample_snapshot = _load_joined_chunks(
            dataset=dataset,
            text_encoder=encoder,
            spec=spec,
        )
    elif spec.sample_mode == "tokenized_row_blocks":
        batches, sample_snapshot = _load_tokenized_row_blocks(
            dataset=dataset,
            text_encoder=encoder,
            spec=spec,
        )
    else:
        raise ValueError(f"Unsupported data.sample_mode: {spec.sample_mode}")

    snapshot = {
        **base_snapshot,
        "actual_n_samples": len(batches),
        **sample_snapshot,
    }
    return batches, snapshot


def _load_random_rows(
    dataset: Any,
    text_encoder: Any,
    spec: BatchSpec,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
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
        encoded = _encode_text(
            text_encoder,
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

    return batches, {"rows": snapshot_rows}


def _load_joined_chunks(
    dataset: Any,
    text_encoder: Any,
    spec: BatchSpec,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    joined_text, encoded, source_meta = _load_joined_text_encoding(
        dataset=dataset,
        text_encoder=text_encoder,
        spec=spec,
    )
    input_ids = encoded["input_ids"]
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
        batch = _slice_encoded_tensors(encoded, start, end)
        batches.append(batch)
        chunks.append({"chunk_index": chunk_index, "token_start": start, "token_end": end})

    source_meta = {
        **source_meta,
        "joined_text_sha256": hashlib.sha256(joined_text.encode("utf-8")).hexdigest(),
        "available_chunks": available_chunks,
    }
    return batches, {**source_meta, "chunks": chunks}


def _load_joined_random_windows(
    dataset: Any,
    text_encoder: Any,
    spec: BatchSpec,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if spec.n_samples is None:
        raise ValueError("data.n_samples is required for joined_random_windows mode.")

    joined_text, encoded, source_meta = _load_joined_text_encoding(
        dataset=dataset,
        text_encoder=text_encoder,
        spec=spec,
    )
    input_ids = encoded["input_ids"]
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
        batch = _slice_encoded_tensors(encoded, start, end)
        batches.append(batch)
        windows.append({"window_index": window_index, "token_start": start, "token_end": end})

    source_meta = {
        **source_meta,
        "joined_text_sha256": hashlib.sha256(joined_text.encode("utf-8")).hexdigest(),
        "max_start": max_start,
    }
    return batches, {**source_meta, "windows": windows}


def _load_tokenized_row_blocks(
    dataset: Any,
    text_encoder: Any,
    spec: BatchSpec,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    usable_rows = [row for row in dataset if row.get("text") and row["text"].strip()]
    if not usable_rows:
        raise ValueError(f"Dataset {spec.dataset}:{spec.split} has no usable text rows.")

    concatenated: dict[str, list[int]] = {}
    for row in usable_rows:
        encoded_row = _encode_text(text_encoder, row["text"])
        for key, values in encoded_row.items():
            concatenated.setdefault(key, [])
            concatenated[key].extend(_normalize_encoded_values(values))

    input_ids = concatenated.get("input_ids")
    if input_ids is None:
        raise ValueError("Tokenizer output did not include input_ids.")

    total_tokens = len(input_ids)
    total_length = (total_tokens // spec.seq_len) * spec.seq_len
    if total_length == 0:
        raise ValueError(
            f"Dataset {spec.dataset}:{spec.split} has only {total_tokens} tokenized tokens,"
            f" which is less than one block of length {spec.seq_len}."
        )

    available_blocks = total_length // spec.seq_len
    target_blocks = available_blocks if spec.n_samples is None else min(spec.n_samples, available_blocks)

    batches: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []
    for block_index in range(target_blocks):
        start = block_index * spec.seq_len
        end = start + spec.seq_len
        batch = {
            key: _tensor_slice(values[start:end])
            for key, values in concatenated.items()
        }
        batch["labels"] = _tensor_slice(input_ids[start:end])
        batches.append(batch)
        blocks.append({"block_index": block_index, "token_start": start, "token_end": end})

    source_meta = {
        "source_row_count": len(usable_rows),
        "total_token_count": total_tokens,
        "available_blocks": available_blocks,
        "tokenization_mode": "per_row_then_concatenate",
    }
    return batches, {**source_meta, "blocks": blocks}


def _load_joined_text_encoding(
    dataset: Any,
    text_encoder: Any,
    spec: BatchSpec,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    usable_texts = [text for text in dataset["text"] if text and text.strip()]
    if not usable_texts:
        raise ValueError(f"Dataset {spec.dataset}:{spec.split} has no usable text rows.")

    joined_text = spec.join_texts_with.join(usable_texts)
    encoded = _encode_text(text_encoder, joined_text, return_tensors="pt")
    encoded_tensors = _extract_sequence_tensors(encoded)
    input_ids = encoded_tensors["input_ids"]
    source_meta = {
        "source_row_count": len(usable_texts),
        "total_token_count": int(input_ids.shape[1]),
    }
    return joined_text, encoded_tensors, source_meta


def resolve_text_encoder(
    *,
    tokenizer: Any,
    processor: Any | None,
    model_profile: str | None,
) -> Any:
    if model_profile == "multimodal_text" and processor is not None:
        return processor
    return tokenizer


def _encode_text(
    text_encoder: Any,
    text: str,
    **kwargs: Any,
) -> Any:
    if _accepts_text_keyword(text_encoder):
        return text_encoder(text=text, **kwargs)
    return text_encoder(text, **kwargs)


def _accepts_text_keyword(text_encoder: Any) -> bool:
    try:
        signature = inspect.signature(text_encoder.__call__)
    except (TypeError, ValueError):
        return False
    for parameter in signature.parameters.values():
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return "text" in signature.parameters


def _extract_sequence_tensors(encoded: Any) -> dict[str, Any]:
    sequence_tensors: dict[str, Any] = {}
    for key, value in encoded.items():
        if not hasattr(value, "ndim") or value.ndim != 2:
            continue
        if value.shape[0] != 1:
            continue
        sequence_tensors[key] = value
    if "input_ids" not in sequence_tensors:
        raise ValueError("Tokenizer output did not include input_ids.")
    return sequence_tensors


def _slice_encoded_tensors(encoded: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    return {key: value[:, start:end] for key, value in encoded.items()}


def _normalize_encoded_values(values: Any) -> list[int]:
    if hasattr(values, "tolist"):
        values = values.tolist()
    if not values:
        return []
    if isinstance(values[0], list):
        return list(values[0])
    return list(values)


def _tensor_slice(values: list[int]) -> Any:
    import torch

    dtype = torch.long
    return torch.tensor([values], dtype=dtype)
