from __future__ import annotations

import gc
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
        reconstruction_error_report,
        save_clean_aqlm_payload,
    )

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
    sample_tokens = int(config.get("reconstruction_sample_tokens", 2048))
    save_payload = _config_bool(config, "save_payload", True)
    verbose = _config_bool(config, "verbose", True)

    fit_device = torch.device(str(config.get("fit_device") or device_name))
    compute_dtype = _resolve_torch_dtype(torch, config.get("compute_dtype", "bfloat16"), "compute_dtype")
    original_device = original_embedding.weight.device
    original_dtype = original_embedding.weight.dtype
    original_bytes = original_embedding.weight.numel() * original_embedding.weight.element_size()
    original_weight_cpu = original_embedding.weight.detach().to("cpu")

    log.info(
        "PLE clean AQLM coding: "
        f"target={target} V={vocab_size} L={num_layers} D={ple_dim} "
        f"group={group_size} K={num_codes} stages={stages} "
        f"assignment={assignment} beam={beam_size} train_tokens={train_tokens or 'all'}"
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
    )

    setattr(owner, attr, compressed)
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
        "train_tokens": train_tokens,
        "kmeans_iters": kmeans_iters,
        "kmeans_chunk": kmeans_chunk,
        "assign_chunk": assign_chunk,
        "original_dtype": str(original_dtype),
        "original_bytes": int(original_bytes),
        "original_mib": original_bytes / 1024**2,
        "final_storage": _storage_metrics(final_storage, original_bytes),
        "payload_file_bytes": payload_file_bytes,
        "payload_file_mib": payload_file_bytes / 1024**2 if payload_file_bytes is not None else None,
        "final_reconstruction": final_reconstruction,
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
