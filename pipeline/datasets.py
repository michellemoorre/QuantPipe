from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any


WIKITEXT2 = ("wikitext", "wikitext-2-raw-v1")


@dataclass(frozen=True)
class BatchSpec:
    dataset: str
    split: str
    n_samples: int
    seq_len: int


def resolve_dataset_name(name: str) -> tuple[str, str | None]:
    if name == "wikitext2":
        return WIKITEXT2
    return name, None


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
        n_samples=int(data_cfg["n_samples"]),
        seq_len=int(data_cfg["seq_len"]),
    )

    dataset_name, subset = resolve_dataset_name(spec.dataset)
    dataset = load_dataset(dataset_name, subset, split=spec.split)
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

    snapshot = {
        "dataset": spec.dataset,
        "split": spec.split,
        "n_samples": spec.n_samples,
        "seq_len": spec.seq_len,
        "seed": seed,
        "rows": snapshot_rows,
    }
    return batches, snapshot
