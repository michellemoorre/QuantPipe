from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts


def ple_aqlm_coding_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    model = context.state.get("model")
    device_name = context.state.get("device")
    if model is None or device_name is None:
        raise RuntimeError("ple_aqlm_coding step requires a loaded model and device.")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required for ple_aqlm_coding.") from exc

    from experiments.ple_sparse_coding.clean_aqlm_codec import (
        CleanAQLMPLEEmbedding,
        build_clean_aqlm_ple_from_weight,
        DensePLEEmbedding,
        reconstruction_error_report,
        save_clean_aqlm_payload,
    )
    from pipeline.steps.ple_sparse_coding import _build_objective_weights

    target = str(config.get("target", "model.language_model.embed_tokens_per_layer"))
    owner, attr = _resolve_module_attr(model, target)
    original_embedding = getattr(owner, attr)
    if not hasattr(original_embedding, "weight"):
        raise ValueError(f"PLE target {target!r} does not expose a weight tensor.")

    model_cfg = getattr(model.config, "text_config", model.config)
    num_layers = int(config.get("num_layers") or model_cfg.num_hidden_layers)
    vocab_size, packed_dim = original_embedding.weight.shape
    ple_dim = int(config.get("ple_dim") or (packed_dim // num_layers))
    if packed_dim != num_layers * ple_dim:
        raise ValueError(
            f"PLE packed dim mismatch: weight shape={tuple(original_embedding.weight.shape)}, "
            f"num_layers={num_layers}, ple_dim={ple_dim}"
        )

    group_size = int(config.get("group_size", 8))
    num_codes = int(config.get("num_codes", 256))
    stages = int(config.get("stages", 1))
    train_tokens_raw = config.get("train_tokens")
    train_tokens = int(train_tokens_raw) if train_tokens_raw is not None else None
    kmeans_iters = int(config.get("kmeans_iters", 4))
    kmeans_chunk = int(config.get("kmeans_chunk", 4096))
    assign_chunk = int(config.get("assign_chunk", 4096))
    assignment = str(config.get("assignment", "greedy"))
    beam_size = int(config.get("beam_size", 1))
    train_token_source = str(config.get("train_token_source", "random"))
    aqlm_refit_iters = int(config.get("aqlm_refit_iters", 0))
    sample_tokens = int(config.get("reconstruction_sample_tokens", 2048))
    save_payload = _config_bool(config, "save_payload", True)
    verbose = _config_bool(config, "verbose", True)
    materialize_for_eval = _config_bool(config, "materialize_for_eval", False)
    materialize_token_chunk = int(config.get("materialize_token_chunk", 4096))

    row_weighting = str(config.get("row_weighting", "none"))
    row_weight_view_file = config.get("row_weight_view_file")
    row_weight_text_file = config.get("row_weight_text_file")
    row_weight_text_key = str(config.get("row_weight_text_key", "text"))
    row_weight_input_ids_key = str(config.get("row_weight_input_ids_key", "input_ids"))
    row_weight_max_records_raw = config.get("row_weight_max_records")
    row_weight_max_records = int(row_weight_max_records_raw) if row_weight_max_records_raw is not None else None
    row_weight_text_add_special_tokens = _config_bool(config, "row_weight_text_add_special_tokens", False)
    row_weight_smoothing = float(config.get("row_weight_smoothing", 0.0))
    row_weight_power = float(config.get("row_weight_power", 1.0))
    row_weight_clip = float(config.get("row_weight_clip", 30.0))

    objective_weighting = str(config.get("objective_weighting", "none"))
    objective_weight_file = config.get("objective_weight_file")
    objective_weight_prompt_file = config.get("objective_weight_prompt_file")
    objective_weight_text_file = config.get("objective_weight_text_file")
    objective_weight_profile = str(config.get("objective_weight_profile", "light"))
    objective_weight_text_key = str(config.get("objective_weight_text_key", "text"))
    objective_weight_input_ids_key = str(config.get("objective_weight_input_ids_key", "input_ids"))
    objective_weight_max_records = int(config.get("objective_weight_max_records", 512))
    objective_weight_max_batches = int(config.get("objective_weight_max_batches", 32))
    objective_weight_seq_len = int(config.get("objective_weight_seq_len", 512))
    objective_weight_batch_size = int(config.get("objective_weight_batch_size", 1))
    objective_weight_text_add_special_tokens = _config_bool(
        config, "objective_weight_text_add_special_tokens", False
    )
    objective_weight_clip = float(config.get("objective_weight_clip", 30.0))
    objective_weight_power = float(config.get("objective_weight_power", 1.0))
    objective_metric_shrinkage = float(config.get("objective_metric_shrinkage", 0.0))
    objective_metric_eig_floor = float(config.get("objective_metric_eig_floor", 0.0))
    objective_metric_eig_ceil = float(config.get("objective_metric_eig_ceil", 0.0))
    objective_metric_identity_mix = float(config.get("objective_metric_identity_mix", 0.0))
    objective_weight_shards = int(config.get("objective_weight_shards", 1))
    objective_weight_trim_fraction = float(config.get("objective_weight_trim_fraction", 0.0))
    objective_weight_trace_normalize = _config_bool(config, "objective_weight_trace_normalize", False)
    objective_weight_shard_eig_floor = float(config.get("objective_weight_shard_eig_floor", 0.0))
    objective_weight_shard_eig_ceil = float(config.get("objective_weight_shard_eig_ceil", 0.0))
    objective_weight_samples = int(config.get("objective_weight_samples", 1))
    objective_weight_temperature = float(config.get("objective_weight_temperature", 1.0))
    objective_weight_seed = int(config.get("objective_weight_seed", context.seed))

    fit_device = torch.device(str(config.get("fit_device") or device_name))
    compute_dtype = _resolve_torch_dtype(torch, config.get("compute_dtype", "bfloat16"), "compute_dtype")
    original_device = original_embedding.weight.device
    original_dtype = original_embedding.weight.dtype
    original_bytes = original_embedding.weight.numel() * original_embedding.weight.element_size()
    original_weight_cpu = original_embedding.weight.detach().to("cpu")
    if ple_dim % group_size != 0:
        raise ValueError(f"group_size={group_size} must divide ple_dim={ple_dim}")
    num_groups = int(ple_dim // group_size)
    objective_weights, objective_weight_stats = _build_objective_weights(
        model=model,
        mode=objective_weighting,
        file_path=objective_weight_file,
        num_layers=num_layers,
        ple_dim=ple_dim,
        num_groups=num_groups,
        clip=objective_weight_clip,
        power=objective_weight_power,
        tokenizer=context.state.get("tokenizer"),
        processor=context.state.get("processor"),
        device=device_name,
        prompt_file=objective_weight_prompt_file,
        text_file=objective_weight_text_file,
        profile=objective_weight_profile,
        text_key=objective_weight_text_key,
        input_ids_key=objective_weight_input_ids_key,
        max_records=objective_weight_max_records,
        max_batches=objective_weight_max_batches,
        seq_len=objective_weight_seq_len,
        batch_size=objective_weight_batch_size,
        text_add_special_tokens=objective_weight_text_add_special_tokens,
        metric_shrinkage=objective_metric_shrinkage,
        metric_eig_floor=objective_metric_eig_floor,
        metric_eig_ceil=objective_metric_eig_ceil,
        metric_identity_mix=objective_metric_identity_mix,
        fisher_shards=objective_weight_shards,
        fisher_trim_fraction=objective_weight_trim_fraction,
        fisher_trace_normalize=objective_weight_trace_normalize,
        fisher_shard_eig_floor=objective_weight_shard_eig_floor,
        fisher_shard_eig_ceil=objective_weight_shard_eig_ceil,
        fisher_samples=objective_weight_samples,
        fisher_temperature=objective_weight_temperature,
        fisher_seed=objective_weight_seed,
        torch=torch,
    )
    row_weights, row_weight_stats, train_token_ids = _build_row_weights(
        mode=row_weighting,
        vocab_size=vocab_size,
        tokenizer=context.state.get("tokenizer"),
        processor=context.state.get("processor"),
        view_file=row_weight_view_file,
        text_file=row_weight_text_file,
        text_key=row_weight_text_key,
        input_ids_key=row_weight_input_ids_key,
        max_records=row_weight_max_records,
        text_add_special_tokens=row_weight_text_add_special_tokens,
        smoothing=row_weight_smoothing,
        power=row_weight_power,
        clip=row_weight_clip,
        torch=torch,
    )

    log.info(
        "PLE clean AQLM coding: "
        f"target={target} V={vocab_size} L={num_layers} D={ple_dim} "
        f"group={group_size} K={num_codes} stages={stages} "
        f"assignment={assignment} beam={beam_size} train_tokens={train_tokens or 'all'} "
        f"train_source={train_token_source} refit_iters={aqlm_refit_iters} "
        f"row_weighting={row_weighting} objective_weighting={objective_weighting} "
        f"objective_metric_shrinkage={objective_metric_shrinkage} "
        f"objective_metric_identity_mix={objective_metric_identity_mix} "
        f"objective_shards={objective_weight_shards} "
        f"objective_samples={objective_weight_samples} objective_temperature={objective_weight_temperature} "
        f"materialize={materialize_for_eval}"
    )

    compressed = build_clean_aqlm_ple_from_weight(
        original_weight_cpu,
        num_layers=num_layers,
        ple_dim=ple_dim,
        group_size=group_size,
        num_codes=num_codes,
        stages=stages,
        kmeans_iters=kmeans_iters,
        kmeans_chunk=kmeans_chunk,
        assign_chunk=assign_chunk,
        assignment=assignment,
        beam_size=beam_size,
        train_tokens=train_tokens,
        device=fit_device,
        output_dtype=compute_dtype,
        seed=context.seed,
        verbose=verbose,
        train_token_ids=train_token_ids,
        row_weights=row_weights,
        train_token_source=train_token_source,
        aqlm_refit_iters=aqlm_refit_iters,
        objective_weights=objective_weights,
    )
    compressed = compressed.to(original_device)
    if not isinstance(compressed, CleanAQLMPLEEmbedding):
        raise AssertionError("internal error: compressed PLE has unexpected type")

    final_reconstruction = reconstruction_error_report(
        original_weight_2d=original_weight_cpu,
        compressed=compressed,
        num_layers=num_layers,
        ple_dim=ple_dim,
        num_sample_tokens=sample_tokens,
        seed=context.seed,
        objective_weights=objective_weights,
    )
    del original_weight_cpu

    eval_embedding = compressed
    if materialize_for_eval:
        log.info(
            "Materializing clean AQLM PLE for eval: "
            f"dtype={compute_dtype} token_chunk={materialize_token_chunk}"
        )
        eval_embedding = compressed.to_dense_embedding(
            dtype=compute_dtype,
            device=original_device,
            token_chunk=materialize_token_chunk,
        )
        if not isinstance(eval_embedding, DensePLEEmbedding):
            raise AssertionError("internal error: materialized PLE has unexpected type")
        compressed = compressed.to("cpu")

    setattr(owner, attr, eval_embedding)
    model.eval()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    payload_path = None
    payload_file_bytes = None
    if save_payload:
        payload_path = artifacts.step_dir / "clean_aqlm_ple.pt"
        save_clean_aqlm_payload(payload_path, compressed)
        payload_file_bytes = int(payload_path.stat().st_size)

    final_storage = compressed.storage_bytes()
    metrics = {
        "target": target,
        "vocab_size": int(vocab_size),
        "num_layers": num_layers,
        "ple_dim": ple_dim,
        "group_size": group_size,
        "num_groups": int(ple_dim // group_size),
        "num_codes": num_codes,
        "stages": stages,
        "assignment": assignment,
        "beam_size": beam_size,
        "train_token_source": train_token_source,
        "train_tokens": train_tokens,
        "aqlm_refit_iters": aqlm_refit_iters,
        "kmeans_iters": kmeans_iters,
        "kmeans_chunk": kmeans_chunk,
        "assign_chunk": assign_chunk,
        "row_weighting": row_weighting,
        "row_weight_stats": row_weight_stats,
        "objective_weighting": objective_weighting,
        "objective_weight_file": str(objective_weight_file) if objective_weight_file is not None else None,
        "objective_weight_prompt_file": (
            str(objective_weight_prompt_file) if objective_weight_prompt_file is not None else None
        ),
        "objective_weight_text_file": str(objective_weight_text_file) if objective_weight_text_file is not None else None,
        "objective_weight_profile": objective_weight_profile,
        "objective_weight_max_records": objective_weight_max_records,
        "objective_weight_max_batches": objective_weight_max_batches,
        "objective_weight_seq_len": objective_weight_seq_len,
        "objective_weight_batch_size": objective_weight_batch_size,
        "objective_weight_clip": objective_weight_clip,
        "objective_weight_power": objective_weight_power,
        "objective_metric_shrinkage": objective_metric_shrinkage,
        "objective_metric_eig_floor": objective_metric_eig_floor,
        "objective_metric_eig_ceil": objective_metric_eig_ceil,
        "objective_metric_identity_mix": objective_metric_identity_mix,
        "objective_weight_shards": objective_weight_shards,
        "objective_weight_trim_fraction": objective_weight_trim_fraction,
        "objective_weight_trace_normalize": objective_weight_trace_normalize,
        "objective_weight_shard_eig_floor": objective_weight_shard_eig_floor,
        "objective_weight_shard_eig_ceil": objective_weight_shard_eig_ceil,
        "objective_weight_samples": objective_weight_samples,
        "objective_weight_temperature": objective_weight_temperature,
        "objective_weight_seed": objective_weight_seed,
        "objective_weight_stats": objective_weight_stats,
        "materialize_for_eval": materialize_for_eval,
        "original_dtype": str(original_dtype),
        "original_bytes": int(original_bytes),
        "original_mib": original_bytes / 1024**2,
        "final_storage": _storage_metrics(final_storage, original_bytes),
        "payload_file_bytes": payload_file_bytes,
        "payload_file_mib": payload_file_bytes / 1024**2 if payload_file_bytes is not None else None,
        "final_reconstruction": final_reconstruction,
        "aqlm_fit_stats": getattr(compressed, "fit_stats", None),
        "payload_path": str(payload_path) if payload_path is not None else None,
    }
    context.write_json(artifacts.step_dir / "meta.json", {"step_kind": "ple_aqlm_coding", **metrics})
    artifacts.metrics.update(metrics)
    context.record_runtime_value(
        "ple_aqlm_coding",
        artifacts.step_name,
        {
            "target": target,
            "payload_path": str(payload_path) if payload_path is not None else None,
            "payload_file_bytes": payload_file_bytes,
            "final_storage": final_storage,
            "final_reconstruction": final_reconstruction,
        },
    )


def _resolve_module_attr(root: Any, qualified_name: str) -> tuple[Any, str]:
    parts = [part for part in qualified_name.split(".") if part]
    if not parts:
        raise ValueError("target cannot be empty")
    attr = parts[-1]
    module_path = ".".join(parts[:-1])
    if module_path:
        modules = dict(root.named_modules())
        if module_path not in modules:
            raise ValueError(f"Could not find module path {module_path!r} for target {qualified_name!r}")
        return modules[module_path], attr
    return root, attr


def _build_row_weights(
    *,
    mode: str,
    vocab_size: int,
    tokenizer: Any,
    processor: Any,
    view_file: Any,
    text_file: Any,
    text_key: str,
    input_ids_key: str,
    max_records: int | None,
    text_add_special_tokens: bool,
    smoothing: float,
    power: float,
    clip: float,
    torch: Any,
) -> tuple[Any, dict[str, Any] | None, Any]:
    resolved = str(mode or "none").strip().lower()
    if resolved in {"", "none", "off", "false"}:
        return None, None, None
    if resolved not in {"calibration_view", "jsonl_text", "jsonl_input_ids", "text_file"}:
        raise ValueError(
            "row_weighting must be one of none, calibration_view, jsonl_text, jsonl_input_ids, text_file; "
            f"got {mode!r}"
        )
    source_file = view_file if view_file is not None else text_file
    if source_file is None:
        raise ValueError(f"row_weighting={mode!r} requires row_weight_view_file or row_weight_text_file")
    if tokenizer is None:
        tokenizer = getattr(processor, "tokenizer", None) if processor is not None else None
    if tokenizer is None:
        raise RuntimeError("row_weighting requires tokenizer or processor.tokenizer in runtime state")

    path = Path(str(source_file)).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        raise FileNotFoundError(f"row weight source does not exist: {path}")

    counts = torch.full((int(vocab_size),), max(0.0, float(smoothing)), dtype=torch.float32)
    n_records = 0
    total_tokens = 0
    in_vocab_tokens = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            token_ids = _extract_token_ids_from_payload(
                payload,
                tokenizer=tokenizer,
                input_ids_key=input_ids_key,
                text_key=text_key,
                add_special_tokens=text_add_special_tokens,
            )
            if not token_ids:
                continue
            n_records += 1
            for token_id in token_ids:
                total_tokens += 1
                token_id = int(token_id)
                if 0 <= token_id < int(vocab_size):
                    counts[token_id] += 1.0
                    in_vocab_tokens += 1
            if max_records is not None and n_records >= int(max_records):
                break

    touched = counts > max(0.0, float(smoothing))
    train_token_ids = torch.nonzero(touched, as_tuple=False).flatten().to(torch.long)
    if int(train_token_ids.numel()) <= 0:
        raise ValueError(f"row weight source has no in-vocab tokens: {path}")

    weights = counts.clamp_min(1.0e-8)
    if power != 1.0:
        weights = weights.pow(float(power))
    weights = weights / weights.mean().clamp_min(1.0e-8)
    if clip > 0:
        weights = weights.clamp(min=1.0 / float(clip), max=float(clip))
        weights = weights / weights.mean().clamp_min(1.0e-8)

    stats = {
        "mode": resolved,
        "source_file": str(path),
        "records": int(n_records),
        "tokens": int(total_tokens),
        "in_vocab_tokens": int(in_vocab_tokens),
        "touched_vocab": int(train_token_ids.numel()),
        "touched_vocab_fraction": float(train_token_ids.numel()) / float(vocab_size),
        "smoothing": float(smoothing),
        "power": float(power),
        "clip": float(clip),
        "min": float(weights.min().item()),
        "max": float(weights.max().item()),
        "mean": float(weights.mean().item()),
        "std": float(weights.std(unbiased=False).item()),
        "p50": float(weights.quantile(0.50).item()),
        "p90": float(weights.quantile(0.90).item()),
        "p99": float(weights.quantile(0.99).item()),
    }
    return weights.contiguous(), stats, train_token_ids.contiguous()


def _extract_token_ids_from_payload(
    payload: dict[str, Any],
    *,
    tokenizer: Any,
    input_ids_key: str,
    text_key: str,
    add_special_tokens: bool,
) -> list[int]:
    input_ids = payload.get(input_ids_key)
    if isinstance(input_ids, list):
        flat = _flatten_int_list(input_ids)
        if flat:
            return flat
    text = payload.get(text_key)
    if not isinstance(text, str) or not text:
        return []
    if hasattr(tokenizer, "encode"):
        encoded = tokenizer.encode(text, add_special_tokens=bool(add_special_tokens))
    else:
        encoded = tokenizer(text, add_special_tokens=bool(add_special_tokens))
        encoded = encoded["input_ids"] if isinstance(encoded, dict) else encoded
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    return _flatten_int_list(encoded)


def _flatten_int_list(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    out: list[int] = []
    stack = list(value)
    while stack:
        item = stack.pop(0)
        if isinstance(item, int):
            out.append(int(item))
        elif isinstance(item, list):
            stack = list(item) + stack
        else:
            return []
    return out


def _config_bool(config: dict[str, Any], key: str, default: bool) -> bool:
    value = config.get(key, default)
    if isinstance(value, bool):
        return value
    if value is None:
        return bool(default)
    if isinstance(value, int):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y", "on"}:
            return True
        if normalized in {"0", "false", "no", "n", "off", ""}:
            return False
    raise ValueError(f"{key} must be a boolean value, got {value!r}")


def _resolve_torch_dtype(torch_module: Any, value: Any, key: str) -> Any:
    if isinstance(value, torch_module.dtype):
        return value
    dtype_name = str(value).removeprefix("torch.")
    dtype = getattr(torch_module, dtype_name, None)
    if not isinstance(dtype, torch_module.dtype):
        raise ValueError(f"{key} must name a torch dtype, got {value!r}")
    return dtype


def _storage_metrics(storage: dict[str, int], original_bytes: int) -> dict[str, Any]:
    return {
        "bytes": {key: int(value) for key, value in storage.items()},
        "mib": {key: int(value) / 1024**2 for key, value in storage.items()},
        "ratio": float(storage["total"]) / float(original_bytes),
    }
