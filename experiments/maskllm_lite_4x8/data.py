from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import torch

from pipeline.datasets import load_token_batches


def load_data_mixture(
    data_cfg: dict[str, Any],
    *,
    tokenizer: Any,
    processor: Any | None,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    seq_len = int(data_cfg["seq_len"])
    train_batches: list[dict[str, Any]] = []
    val_batches: list[dict[str, Any]] = []
    snapshots: list[dict[str, Any]] = []

    for index, source_cfg in enumerate(data_cfg.get("sources") or []):
        source_seed = seed + 1009 * (index + 1)
        train, val, snapshot = _load_source(
            source_cfg,
            tokenizer=tokenizer,
            processor=processor,
            seq_len=seq_len,
            seed=source_seed,
        )
        train_batches.extend(train)
        val_batches.extend(val)
        snapshots.append(snapshot)

    rng = random.Random(seed + 17)
    rng.shuffle(train_batches)
    rng.shuffle(val_batches)

    expected_train = sum(int(source.get("train_sequences", 0)) for source in data_cfg.get("sources") or [])
    expected_val = sum(int(source.get("val_sequences", 0)) for source in data_cfg.get("sources") or [])
    if len(train_batches) != expected_train:
        raise ValueError(f"Built {len(train_batches)} train batches, expected {expected_train}.")
    if len(val_batches) != expected_val:
        raise ValueError(f"Built {len(val_batches)} val batches, expected {expected_val}.")

    snapshot = {
        "seq_len": seq_len,
        "train_sequences": len(train_batches),
        "val_sequences": len(val_batches),
        "sources": snapshots,
    }
    return train_batches, val_batches, snapshot


def collate_token_batches(
    items: list[dict[str, Any]],
    *,
    tokenizer: Any,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    if not items:
        raise ValueError("Cannot collate an empty batch.")
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    if pad_id is None:
        pad_id = 0

    lengths = [int(item["input_ids"].shape[-1]) for item in items]
    max_len = max(lengths)
    input_ids = torch.full((len(items), max_len), int(pad_id), dtype=torch.long)
    attention_mask = torch.zeros((len(items), max_len), dtype=torch.long)
    for row, item in enumerate(items):
        ids = item["input_ids"].reshape(-1).to(torch.long)
        length = int(ids.numel())
        input_ids[row, :length] = ids
        if "attention_mask" in item:
            mask = item["attention_mask"].reshape(-1).to(torch.long)
            attention_mask[row, :length] = mask[:length]
        else:
            attention_mask[row, :length] = 1
    return {
        "input_ids": input_ids.to(device=device, non_blocking=True),
        "attention_mask": attention_mask.to(device=device, non_blocking=True),
        "labels": input_ids.to(device=device, non_blocking=True),
    }


def _load_source(
    source_cfg: dict[str, Any],
    *,
    tokenizer: Any,
    processor: Any | None,
    seq_len: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    try:
        return _load_source_once(
            source_cfg,
            tokenizer=tokenizer,
            processor=processor,
            seq_len=seq_len,
            seed=seed,
        )
    except Exception as exc:
        fallback = source_cfg.get("fallback")
        if not fallback:
            raise
        fallback = {
            "train_sequences": source_cfg.get("train_sequences", 0),
            "val_sequences": source_cfg.get("val_sequences", 0),
            **dict(fallback),
        }
        train, val, snapshot = _load_source_once(
            fallback,
            tokenizer=tokenizer,
            processor=processor,
            seq_len=seq_len,
            seed=seed + 7919,
        )
        snapshot["fallback_for"] = source_cfg.get("name")
        snapshot["fallback_error"] = repr(exc)
        return train, val, snapshot


def _load_source_once(
    source_cfg: dict[str, Any],
    *,
    tokenizer: Any,
    processor: Any | None,
    seq_len: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    kind = str(source_cfg["kind"])
    if kind == "row_views_sliced":
        return _load_row_views_sliced(source_cfg, tokenizer=tokenizer, seq_len=seq_len, seed=seed)
    if kind == "hf":
        return _load_hf_windows(source_cfg, tokenizer=tokenizer, processor=processor, seq_len=seq_len, seed=seed)
    raise ValueError(f"Unsupported data source kind: {kind!r}")


def _load_hf_windows(
    source_cfg: dict[str, Any],
    *,
    tokenizer: Any,
    processor: Any | None,
    seq_len: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    name = str(source_cfg["name"])
    train_n = int(source_cfg.get("train_sequences", 0))
    val_n = int(source_cfg.get("val_sequences", 0))
    base = {
        "dataset": source_cfg["dataset"],
        "seq_len": seq_len,
        "sample_mode": source_cfg.get("sample_mode", "joined_random_windows"),
        "format": source_cfg.get("format", "plain"),
    }
    if source_cfg.get("dataset_kwargs"):
        base["dataset_kwargs"] = dict(source_cfg["dataset_kwargs"])
    if source_cfg.get("data_files") is not None:
        base["data_files"] = source_cfg["data_files"]

    train_cfg = {
        **base,
        "split": source_cfg.get("train_split", source_cfg.get("split", "train")),
        "n_samples": train_n,
    }
    val_cfg = {
        **base,
        "split": source_cfg.get("val_split", source_cfg.get("split", "validation")),
        "n_samples": val_n,
    }
    train, train_snapshot = load_token_batches(train_cfg, tokenizer=tokenizer, processor=processor, seed=seed)
    val, val_snapshot = load_token_batches(val_cfg, tokenizer=tokenizer, processor=processor, seed=seed + 104729)
    train = [_normalize_batch(batch, source=name, split="train", index=i) for i, batch in enumerate(train)]
    val = [_normalize_batch(batch, source=name, split="val", index=i) for i, batch in enumerate(val)]
    return train, val, {
        "name": name,
        "kind": "hf",
        "train_sequences": len(train),
        "val_sequences": len(val),
        "train_snapshot": train_snapshot,
        "val_snapshot": val_snapshot,
    }


def _load_row_views_sliced(
    source_cfg: dict[str, Any],
    *,
    tokenizer: Any,
    seq_len: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    name = str(source_cfg["name"])
    train_n = int(source_cfg.get("train_sequences", 0))
    val_n = int(source_cfg.get("val_sequences", 0))
    rows = _read_view_rows(source_cfg["path"])
    if not rows:
        raise ValueError(f"{name}: no row-view records found at {source_cfg['path']!r}")

    rng = random.Random(seed)
    rows = list(rows)
    rng.shuffle(rows)
    val_row_count = max(1, round(len(rows) * val_n / max(train_n + val_n, 1)))
    val_rows = rows[:val_row_count]
    train_rows = rows[val_row_count:]

    train = _slice_rows(
        train_rows,
        tokenizer=tokenizer,
        seq_len=seq_len,
        limit=train_n,
        source=name,
        split="train",
        seed=seed + 13,
    )
    val = _slice_rows(
        val_rows,
        tokenizer=tokenizer,
        seq_len=seq_len,
        limit=val_n,
        source=name,
        split="val",
        seed=seed + 29,
    )
    return train, val, {
        "name": name,
        "kind": "row_views_sliced",
        "path": str(source_cfg["path"]),
        "row_count": len(rows),
        "train_row_count": len(train_rows),
        "val_row_count": len(val_rows),
        "train_sequences": len(train),
        "val_sequences": len(val),
        "seq_len": seq_len,
    }


def _read_view_rows(path_value: Any) -> list[dict[str, Any]]:
    paths = path_value if isinstance(path_value, list) else [path_value]
    rows: list[dict[str, Any]] = []
    for path_item in paths:
        path = Path(str(path_item))
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
    return [row for row in rows if str(row.get("text") or "").strip()]


def _slice_rows(
    rows: list[dict[str, Any]],
    *,
    tokenizer: Any,
    seq_len: int,
    limit: int,
    source: str,
    split: str,
    seed: int,
) -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        text = str(row["text"])
        encoded = tokenizer(text, return_tensors="pt")
        input_ids = encoded["input_ids"].reshape(-1)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.reshape(-1)
        available = int(input_ids.numel()) // seq_len
        for chunk_index in range(available):
            start = chunk_index * seq_len
            end = start + seq_len
            batch = {
                "input_ids": input_ids[start:end].reshape(1, -1).cpu(),
                "attention_mask": (
                    attention_mask[start:end].reshape(1, -1).cpu()
                    if attention_mask is not None
                    else torch.ones((1, seq_len), dtype=torch.long)
                ),
                "_source": source,
                "_split": split,
                "_index": len(windows),
                "_view_id": row.get("view_id"),
                "_chunk_index": chunk_index,
                "_row_index": row_index,
                "_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }
            windows.append(batch)
    rng = random.Random(seed)
    rng.shuffle(windows)
    if len(windows) < limit:
        raise ValueError(f"{source}:{split} has only {len(windows)} windows, need {limit}.")
    return windows[:limit]


def _normalize_batch(batch: dict[str, Any], *, source: str, split: str, index: int) -> dict[str, Any]:
    input_ids = batch["input_ids"].detach().cpu()
    if input_ids.ndim == 1:
        input_ids = input_ids.reshape(1, -1)
    attention_mask = batch.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    else:
        attention_mask = attention_mask.detach().cpu()
        if attention_mask.ndim == 1:
            attention_mask = attention_mask.reshape(1, -1)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "_source": source,
        "_split": split,
        "_index": index,
    }
