from __future__ import annotations

import hashlib
import inspect
import random
import re
from dataclasses import dataclass
from typing import Any


DATASET_ALIASES = {
    "mlx_lm_calibration_v5": ("mlx-community/mlx_lm_calibration_v5", None),
    "mlx-lm-calibration-v5": ("mlx-community/mlx_lm_calibration_v5", None),
    "wikitext2": ("wikitext", "wikitext-2-v1"),
    "wikitext2-raw": ("wikitext", "wikitext-2-raw-v1"),
}


@dataclass(frozen=True)
class BatchSpec:
    dataset: str
    split: str
    data_files: Any | None
    dataset_kwargs: dict[str, Any]
    n_samples: int | None
    seq_len: int
    sample_mode: str
    join_texts_with: str
    text_format: str
    chat_template: dict[str, Any]


def resolve_dataset_name(name: str) -> tuple[str, str | None]:
    return DATASET_ALIASES.get(name, (name, None))


def load_token_batches(
    data_cfg: dict[str, Any],
    tokenizer: Any | None,
    seed: int,
    processor: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "datasets is required for loading calibration/eval data. Install project dependencies first."
        ) from exc

    if tokenizer is None:
        raise ValueError("load_token_batches requires a tokenizer.")

    spec = _build_batch_spec(data_cfg, sample_mode_default="random_rows")

    dataset = _load_dataset_from_spec(load_dataset, spec)

    base_snapshot = {
        "dataset": spec.dataset,
        "split": spec.split,
        "sample_mode": spec.sample_mode,
        "n_samples": spec.n_samples,
        "seq_len": spec.seq_len,
        "seed": seed,
        **_dataset_source_snapshot(spec),
        **_format_snapshot(spec),
    }

    if spec.sample_mode == "random_rows":
        batches, sample_snapshot = _load_random_rows(
            dataset=dataset,
            tokenizer=tokenizer,
            processor=processor,
            spec=spec,
            seed=seed,
        )
    elif spec.sample_mode == "joined_random_windows":
        batches, sample_snapshot = _load_joined_random_windows(
            dataset=dataset,
            tokenizer=tokenizer,
            processor=processor,
            spec=spec,
            seed=seed,
        )
    elif spec.sample_mode == "joined_chunks":
        batches, sample_snapshot = _load_joined_chunks(
            dataset=dataset,
            tokenizer=tokenizer,
            processor=processor,
            spec=spec,
        )
    elif spec.sample_mode == "tokenized_row_blocks":
        batches, sample_snapshot = _load_tokenized_row_blocks(
            dataset=dataset,
            tokenizer=tokenizer,
            processor=processor,
            spec=spec,
        )
    elif spec.sample_mode == "row_views":
        batches, sample_snapshot = _load_row_views(
            dataset=dataset,
            tokenizer=tokenizer,
            processor=processor,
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


def load_joined_text_encoding(
    data_cfg: dict[str, Any],
    tokenizer: Any | None,
    processor: Any | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "datasets is required for loading calibration/eval data. Install project dependencies first."
        ) from exc

    if tokenizer is None:
        raise ValueError("load_joined_text_encoding requires a tokenizer.")

    spec = _build_batch_spec(data_cfg, sample_mode_default="joined_text", n_samples=False)

    dataset = _load_dataset_from_spec(load_dataset, spec)

    joined_text, encoded, source_meta = _load_joined_text_encoding(
        dataset=dataset,
        tokenizer=tokenizer,
        processor=processor,
        spec=spec,
    )
    snapshot = {
        "dataset": spec.dataset,
        "split": spec.split,
        "join_texts_with": spec.join_texts_with,
        "joined_text_sha256": hashlib.sha256(joined_text.encode("utf-8")).hexdigest(),
        **_dataset_source_snapshot(spec),
        **_format_snapshot(spec),
        **source_meta,
    }
    return encoded, snapshot


def _build_batch_spec(
    data_cfg: dict[str, Any],
    *,
    sample_mode_default: str,
    n_samples: bool = True,
) -> BatchSpec:
    return BatchSpec(
        dataset=data_cfg["dataset"],
        split=data_cfg["split"],
        data_files=data_cfg.get("data_files") or data_cfg.get("data_file"),
        dataset_kwargs=dict(data_cfg.get("dataset_kwargs") or {}),
        n_samples=(
            int(data_cfg["n_samples"])
            if n_samples and data_cfg.get("n_samples") is not None
            else None
        ),
        seq_len=int(data_cfg.get("seq_len") or data_cfg.get("max_length") or 0),
        sample_mode=data_cfg.get("sample_mode", sample_mode_default),
        join_texts_with=data_cfg.get("join_texts_with", "\n\n"),
        text_format=str(data_cfg.get("format") or data_cfg.get("text_format") or "plain"),
        chat_template=dict(data_cfg.get("chat_template") or {}),
    )


def _load_dataset_from_spec(load_dataset: Any, spec: BatchSpec) -> Any:
    dataset_name, subset = resolve_dataset_name(spec.dataset)
    kwargs = dict(spec.dataset_kwargs)
    if spec.data_files is not None:
        kwargs["data_files"] = spec.data_files
    if kwargs:
        return load_dataset(dataset_name, subset, split=spec.split, **kwargs)
    return load_dataset(dataset_name, subset, split=spec.split)


def _dataset_source_snapshot(spec: BatchSpec) -> dict[str, Any]:
    snapshot: dict[str, Any] = {}
    if spec.data_files is not None:
        snapshot["data_files"] = spec.data_files
    if spec.dataset_kwargs:
        snapshot["dataset_kwargs"] = dict(spec.dataset_kwargs)
    return snapshot


def _load_random_rows(
    dataset: Any,
    tokenizer: Any,
    processor: Any | None,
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
        raw_text = dataset[row_index]["text"]
        text = _format_text_for_encoding(
            tokenizer=tokenizer,
            processor=processor,
            text=raw_text,
            spec=spec,
        )
        encoded = _encode_text(
            tokenizer,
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
                "text_sha256": hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
                "encoded_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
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
    tokenizer: Any,
    processor: Any | None,
    spec: BatchSpec,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    joined_text, encoded, source_meta = _load_joined_text_encoding(
        dataset=dataset,
        tokenizer=tokenizer,
        processor=processor,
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
    tokenizer: Any,
    processor: Any | None,
    spec: BatchSpec,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if spec.n_samples is None:
        raise ValueError("data.n_samples is required for joined_random_windows mode.")

    joined_text, encoded, source_meta = _load_joined_text_encoding(
        dataset=dataset,
        tokenizer=tokenizer,
        processor=processor,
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
    tokenizer: Any,
    processor: Any | None,
    spec: BatchSpec,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    usable_rows = [row for row in dataset if row.get("text") and row["text"].strip()]
    if not usable_rows:
        raise ValueError(f"Dataset {spec.dataset}:{spec.split} has no usable text rows.")

    concatenated: dict[str, list[int]] = {}
    for row in usable_rows:
        text = _format_text_for_encoding(
            tokenizer=tokenizer,
            processor=processor,
            text=row["text"],
            spec=spec,
        )
        encoded_row = _encode_text(tokenizer, text)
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
        batch = {key: _tensor_slice(values[start:end]) for key, values in concatenated.items()}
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


def _load_row_views(
    dataset: Any,
    tokenizer: Any,
    processor: Any | None,
    spec: BatchSpec,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if spec.seq_len <= 0:
        raise ValueError("data.seq_len is required for row_views mode.")

    rows = [
        row
        for row in _iter_dataset_rows(dataset)
        if row.get("text") and str(row["text"]).strip()
    ]
    if not rows:
        raise ValueError(f"Dataset {spec.dataset}:{spec.split} has no usable view rows.")
    selected_rows = rows if spec.n_samples is None else rows[: spec.n_samples]

    batches: list[dict[str, Any]] = []
    view_rows: list[dict[str, Any]] = []
    for row_index, row in enumerate(selected_rows):
        raw_text = str(row["text"])
        text = _format_text_for_encoding(
            tokenizer=tokenizer,
            processor=processor,
            text=raw_text,
            spec=spec,
        )
        encoded = _encode_text(
            tokenizer,
            text,
            truncation=True,
            max_length=spec.seq_len,
            return_tensors="pt",
        )
        encoded_tensors = _extract_sequence_tensors(encoded)
        token_count = int(encoded_tensors["input_ids"].shape[1])
        if token_count < 2:
            continue
        batches.append(encoded_tensors)
        view_rows.append(
            {
                "row_index": row_index,
                "view_id": row.get("view_id"),
                "view_type": row.get("view_type"),
                "atomic_ids": row.get("atomic_ids"),
                "source_counts": row.get("source_counts"),
                "declared_token_len": row.get("token_len"),
                "encoded_token_count": token_count,
                "text_sha256": hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
                "encoded_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }
        )

    if not batches:
        raise ValueError(f"Dataset {spec.dataset}:{spec.split} produced no usable view batches.")

    return batches, {
        "source_row_count": len(rows),
        "selected_row_count": len(selected_rows),
        "tokenization_mode": "row_views",
        "views": view_rows,
    }


def _load_joined_text_encoding(
    dataset: Any,
    tokenizer: Any,
    processor: Any | None,
    spec: BatchSpec,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    usable_texts = [text for text in dataset["text"] if text and text.strip()]
    if not usable_texts:
        raise ValueError(f"Dataset {spec.dataset}:{spec.split} has no usable text rows.")

    formatted_texts = [
        _format_text_for_encoding(
            tokenizer=tokenizer,
            processor=processor,
            text=text,
            spec=spec,
        )
        for text in usable_texts
    ]
    joined_text = spec.join_texts_with.join(formatted_texts)
    encoded = _encode_text(tokenizer, joined_text, return_tensors="pt")
    encoded_tensors = _extract_sequence_tensors(encoded)
    input_ids = encoded_tensors["input_ids"]
    source_meta = {
        "source_row_count": len(usable_texts),
        "total_token_count": int(input_ids.shape[1]),
        "source_text_sha256": hashlib.sha256(
            spec.join_texts_with.join(usable_texts).encode("utf-8")
        ).hexdigest(),
    }
    return joined_text, encoded_tensors, source_meta


def _iter_dataset_rows(dataset: Any) -> list[dict[str, Any]]:
    if isinstance(dataset, dict):
        columns = list(dataset)
        if not columns:
            return []
        row_count = len(dataset[columns[0]])
        return [
            {column: dataset[column][row_index] for column in columns}
            for row_index in range(row_count)
        ]
    return [dict(row) for row in dataset]


def _format_text_for_encoding(
    *,
    tokenizer: Any,
    processor: Any | None,
    text: str,
    spec: BatchSpec,
) -> str:
    if spec.text_format in {"plain", "text"}:
        return text
    if spec.text_format != "chat_template":
        raise ValueError(f"Unsupported data.format: {spec.text_format!r}")
    if bool(spec.chat_template.get("preserve_baked_chat", True)) and _looks_like_baked_chat(text):
        return text

    template_owner = _resolve_chat_template_owner(tokenizer=tokenizer, processor=processor)
    messages = _build_chat_messages(text=text, chat_cfg=spec.chat_template)
    apply_chat_template = getattr(template_owner, "apply_chat_template")
    kwargs = dict(spec.chat_template.get("kwargs") or {})
    if "enable_thinking" in spec.chat_template:
        kwargs["enable_thinking"] = bool(spec.chat_template["enable_thinking"])
    rendered = apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=bool(spec.chat_template.get("add_generation_prompt", False)),
        **kwargs,
    )
    if isinstance(rendered, list):
        if len(rendered) != 1:
            raise ValueError("Chat template returned multiple rendered prompts for one input row.")
        rendered = rendered[0]
    if not isinstance(rendered, str):
        raise TypeError(f"Chat template returned {type(rendered).__name__}, expected str.")
    return rendered


def _resolve_chat_template_owner(*, tokenizer: Any, processor: Any | None) -> Any:
    if processor is not None and hasattr(processor, "apply_chat_template"):
        return processor
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer
    raise ValueError(
        "data.format=chat_template requires a processor or tokenizer with apply_chat_template."
    )


def _looks_like_baked_chat(text: str) -> bool:
    return "<|turn>" in text or "<start_of_turn>" in text or "<bos><|turn>" in text


def _build_chat_messages(text: str, chat_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    if bool(chat_cfg.get("parse_role_prefixes", False)):
        messages = _parse_role_prefixed_messages(text=text, chat_cfg=chat_cfg)
        if messages:
            return messages

    messages: list[dict[str, Any]] = []
    system_prompt = chat_cfg.get("system")
    if system_prompt is not None:
        messages.append(
            {
                "role": "system",
                "content": _format_chat_content(str(system_prompt), chat_cfg),
            }
        )
    messages.append(
        {
            "role": str(chat_cfg.get("role", "user")),
            "content": _format_chat_content(text, chat_cfg),
        }
    )
    return messages


_ROLE_PREFIX_RE = re.compile(
    r"^\s*(system|user|assistant|model|completion|response)\s*:\s*(.*)$",
    re.IGNORECASE,
)


def _parse_role_prefixed_messages(text: str, chat_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    current_role: str | None = None
    current_lines: list[str] = []

    def flush_current() -> None:
        nonlocal current_role, current_lines
        if current_role is None:
            current_lines = []
            return
        content = "\n".join(current_lines).strip()
        if content:
            messages.append(
                {
                    "role": current_role,
                    "content": _format_chat_content(content, chat_cfg),
                }
            )
        current_role = None
        current_lines = []

    for line in text.splitlines():
        match = _ROLE_PREFIX_RE.match(line)
        if match is None:
            if current_role is not None:
                current_lines.append(line)
            continue

        raw_role = match.group(1).lower()
        role = {
            "model": "assistant",
            "completion": "assistant",
            "response": "assistant",
        }.get(raw_role, raw_role)
        flush_current()
        current_role = role
        current_lines = [match.group(2)]

    flush_current()
    if not messages:
        return []
    if not any(message["role"] == "user" for message in messages):
        return []

    system_prompt = chat_cfg.get("system")
    if system_prompt is not None and messages[0]["role"] != "system":
        messages.insert(
            0,
            {
                "role": "system",
                "content": _format_chat_content(str(system_prompt), chat_cfg),
            },
        )
    return messages


def _format_chat_content(text: str, chat_cfg: dict[str, Any]) -> Any:
    content_format = str(chat_cfg.get("content_format", "text"))
    if content_format == "text":
        return text
    if content_format == "multimodal_text":
        return [{"type": "text", "text": text}]
    raise ValueError(f"Unsupported chat_template.content_format: {content_format!r}")


def _format_snapshot(spec: BatchSpec) -> dict[str, Any]:
    snapshot: dict[str, Any] = {"text_format": spec.text_format}
    if spec.text_format == "chat_template":
        snapshot["chat_template"] = {
            key: value
            for key, value in spec.chat_template.items()
            if key != "system"
        }
        if "system" in spec.chat_template:
            snapshot["chat_template"]["system_sha256"] = hashlib.sha256(
                str(spec.chat_template["system"]).encode("utf-8")
            ).hexdigest()
    return snapshot


def _encode_text(
    tokenizer: Any,
    text: str,
    **kwargs: Any,
) -> Any:
    if _accepts_text_keyword(tokenizer):
        return tokenizer(text=text, **kwargs)
    return tokenizer(text, **kwargs)


def _accepts_text_keyword(tokenizer: Any) -> bool:
    try:
        signature = inspect.signature(tokenizer.__call__)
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

    return torch.tensor([values], dtype=torch.long)
