from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts


def ple_sparse_coding_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    model = context.state.get("model")
    device_name = context.state.get("device")
    if model is None or device_name is None:
        raise RuntimeError("ple_sparse_coding step requires a loaded model and device.")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required for ple_sparse_coding.") from exc

    from experiments.ple_sparse_coding.codec import (
        SparseCodedPLEEmbedding,
        build_sparse_coded_ple_from_weight,
        refit_coefficients_for_quantized_dictionary,
        reconstruction_error_report,
        save_sparse_ple_payload,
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

    num_groups = int(config.get("num_groups", 1))
    num_atoms = int(config.get("num_atoms", 32768))
    num_sparse = int(config.get("num_sparse", 4))
    support_block_layers = int(config.get("support_block_layers", 1))
    num_sparse_by_support_block = _parse_int_list(config.get("num_sparse_by_support_block"))
    index_storage_bits = _parse_index_storage_bits(config.get("index_storage_bits"), num_atoms)
    kmeans_iters = int(config.get("kmeans_iters", 10))
    kmeans_chunk = int(config.get("kmeans_chunk", 2048))
    omp_batch = int(config.get("omp_batch", 512))
    prenorm = bool(config.get("prenorm", True))
    fold_prenorm = bool(config.get("fold_prenorm", False))
    fixed_basis = str(config.get("fixed_basis", "none"))
    transform_domain = str(config.get("transform_domain", "none"))
    dct_lowband_r = int(config.get("dct_lowband_r", 0))
    shared_dictionary_over_support_block = bool(config.get("shared_dictionary_over_support_block", False))
    shared_support_score = str(config.get("shared_support_score", "abs"))
    support_search_method = str(config.get("support_search_method", "omp"))
    support_candidate_top_m = int(config.get("support_candidate_top_m", 1))
    ols_candidate_chunk = int(config.get("ols_candidate_chunk", 1024))
    dictionary_refit_iters = int(config.get("dictionary_refit_iters", 0))
    dictionary_refit_batch = int(config.get("dictionary_refit_batch", omp_batch))
    dictionary_residual_refresh_fraction = float(config.get("dictionary_residual_refresh_fraction", 0.0))
    dictionary_residual_refresh_batch = int(config.get("dictionary_residual_refresh_batch", dictionary_refit_batch))
    dictionary_residual_refresh_iters = int(config.get("dictionary_residual_refresh_iters", 1))
    dictionary_residual_refresh_method = str(config.get("dictionary_residual_refresh_method", "top_residual"))
    dictionary_residual_refresh_oversample = int(config.get("dictionary_residual_refresh_oversample", 8))
    dictionary_residual_refresh_kmeans_iters = int(config.get("dictionary_residual_refresh_kmeans_iters", 8))
    dictionary_residual_refresh_diversity_strength = float(
        config.get("dictionary_residual_refresh_diversity_strength", 0.5)
    )
    dictionary_refit_refresh_support = bool(config.get("dictionary_refit_refresh_support", False))
    dictionary_refit_refresh_top_m = int(config.get("dictionary_refit_refresh_top_m", support_candidate_top_m))
    objective_weighting = str(config.get("objective_weighting", "none"))
    objective_weight_clip = float(config.get("objective_weight_clip", 30.0))
    objective_weight_power = float(config.get("objective_weight_power", 1.0))
    quant_4bit = bool(config.get("quant_4bit", True))
    quantization_mode = str(config.get("quantization_mode", "affine"))
    dict_group_size = int(config.get("dict_group_size", 64))
    coef_group_size = int(config.get("coef_group_size") or num_sparse)
    fixed_coef_group_size = config.get("fixed_coef_group_size")
    fixed_coef_group_size = int(fixed_coef_group_size) if fixed_coef_group_size is not None else None
    symmetric_scale_iters = int(config.get("symmetric_scale_iters", 2))
    coef_refit_after_dict_quant = bool(config.get("coef_refit_after_dict_quant", False))
    coef_refit_batch = int(config.get("coef_refit_batch", dictionary_refit_batch))
    sample_tokens = int(config.get("reconstruction_sample_tokens", 2048))
    save_payload = bool(config.get("save_payload", True))
    verbose = bool(config.get("verbose", True))

    fit_device = torch.device(str(config.get("fit_device") or device_name))
    compute_dtype = getattr(torch, str(config.get("compute_dtype", "bfloat16")))
    original_device = original_embedding.weight.device
    original_dtype = original_embedding.weight.dtype
    original_bytes = original_embedding.weight.numel() * original_embedding.weight.element_size()
    original_weight_cpu = original_embedding.weight.detach().to("cpu")

    log.info(
        "PLE sparse coding: "
        f"target={target} V={vocab_size} L={num_layers} D={ple_dim} "
        f"G={num_groups} K={num_atoms} s={num_sparse} prenorm={prenorm} "
        f"support_L={support_block_layers} fold_prenorm={fold_prenorm} "
        f"fixed_basis={fixed_basis} transform_domain={transform_domain} "
        f"dct_lowband_r={dct_lowband_r} shared_dict={shared_dictionary_over_support_block} "
        f"shared_score={shared_support_score} sparse_schedule={num_sparse_by_support_block} "
        f"support_search={support_search_method} "
        f"support_top_m={support_candidate_top_m} "
        f"ols_chunk={ols_candidate_chunk} "
        f"residual_refresh={dictionary_residual_refresh_fraction:g} "
        f"residual_refresh_iters={dictionary_residual_refresh_iters} "
        f"residual_refresh_method={dictionary_residual_refresh_method} "
        f"dict_refit_iters={dictionary_refit_iters} "
        f"dict_refit_refresh={dictionary_refit_refresh_support} "
        f"dict_refit_refresh_top_m={dictionary_refit_refresh_top_m} "
        f"objective_weighting={objective_weighting} "
        f"coef_refit_after_dict_quant={coef_refit_after_dict_quant} "
        f"index_bits={index_storage_bits} qmode={quantization_mode}"
    )
    objective_weights, objective_weight_stats = _build_objective_weights(
        model=model,
        mode=objective_weighting,
        num_layers=num_layers,
        ple_dim=ple_dim,
        num_groups=num_groups,
        clip=objective_weight_clip,
        power=objective_weight_power,
        torch=torch,
    )
    compressed = build_sparse_coded_ple_from_weight(
        original_weight_cpu,
        num_layers=num_layers,
        ple_dim=ple_dim,
        num_groups=num_groups,
        num_atoms=num_atoms,
        num_sparse=num_sparse,
        kmeans_iters=kmeans_iters,
        kmeans_chunk=kmeans_chunk,
        omp_batch=omp_batch,
        device=fit_device,
        output_dtype=compute_dtype,
        seed=context.seed,
        prenorm=prenorm,
        fold_prenorm=fold_prenorm,
        fixed_basis=fixed_basis,
        transform_domain=transform_domain,
        dct_lowband_r=dct_lowband_r,
        support_block_layers=support_block_layers,
        num_sparse_by_support_block=num_sparse_by_support_block,
        index_storage_bits=index_storage_bits,
        shared_dictionary_over_support_block=shared_dictionary_over_support_block,
        shared_support_score=shared_support_score,
        support_search_method=support_search_method,
        support_candidate_top_m=support_candidate_top_m,
        ols_candidate_chunk=ols_candidate_chunk,
        dictionary_residual_refresh_fraction=dictionary_residual_refresh_fraction,
        dictionary_residual_refresh_batch=dictionary_residual_refresh_batch,
        dictionary_residual_refresh_iters=dictionary_residual_refresh_iters,
        dictionary_residual_refresh_method=dictionary_residual_refresh_method,
        dictionary_residual_refresh_oversample=dictionary_residual_refresh_oversample,
        dictionary_residual_refresh_kmeans_iters=dictionary_residual_refresh_kmeans_iters,
        dictionary_residual_refresh_diversity_strength=dictionary_residual_refresh_diversity_strength,
        dictionary_refit_iters=dictionary_refit_iters,
        dictionary_refit_batch=dictionary_refit_batch,
        dictionary_refit_refresh_support=dictionary_refit_refresh_support,
        dictionary_refit_refresh_top_m=dictionary_refit_refresh_top_m,
        objective_weights=objective_weights,
        verbose=verbose,
    )
    compressed = compressed.to(original_device)
    fp_reconstruction = reconstruction_error_report(
        original_weight_2d=original_weight_cpu,
        compressed=compressed,
        num_layers=num_layers,
        ple_dim=ple_dim,
        num_sample_tokens=sample_tokens,
        seed=context.seed,
    )
    fp_storage = compressed.storage_bytes()

    final_reconstruction = fp_reconstruction
    coef_refit_stats = None
    if quant_4bit:
        if coef_refit_after_dict_quant:
            log.info(
                "PLE sparse coding: refitting coefficients against simulated int4 dictionary "
                f"[mode={quantization_mode}, dict_g={dict_group_size}, batch={coef_refit_batch}]"
            )
            compressed, coef_refit_stats = refit_coefficients_for_quantized_dictionary(
                original_weight_2d=original_weight_cpu,
                compressed=compressed,
                num_layers=num_layers,
                ple_dim=ple_dim,
                dict_group_size=dict_group_size,
                quantization_mode=quantization_mode,
                scale_iters=symmetric_scale_iters,
                batch_size=coef_refit_batch,
                device=fit_device,
            )
        log.info(
            "PLE sparse coding: quantizing dict/coefs to int4 "
            f"[mode={quantization_mode}, dict_g={dict_group_size}, coef_g={coef_group_size}, "
            f"fixed_coef_g={fixed_coef_group_size}]"
        )
        compressed_q4 = compressed.to_int4(
            dict_group_size=dict_group_size,
            coef_group_size=coef_group_size,
            fixed_coef_group_size=fixed_coef_group_size,
            quantization_mode=quantization_mode,
            scale_iters=symmetric_scale_iters,
        )
        del compressed
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        compressed = compressed_q4.to(original_device)
        final_reconstruction = reconstruction_error_report(
            original_weight_2d=original_weight_cpu,
            compressed=compressed,
            num_layers=num_layers,
            ple_dim=ple_dim,
            num_sample_tokens=sample_tokens,
            seed=context.seed,
        )

    if not isinstance(compressed, SparseCodedPLEEmbedding):
        raise AssertionError("internal error: compressed PLE has unexpected type")

    setattr(owner, attr, compressed)
    model.eval()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    payload_path = None
    if save_payload:
        payload_path = artifacts.step_dir / "sparse_ple.pt"
        save_sparse_ple_payload(payload_path, compressed)

    final_storage = compressed.storage_bytes()
    metrics = {
        "target": target,
        "vocab_size": int(vocab_size),
        "num_layers": num_layers,
        "ple_dim": ple_dim,
        "num_groups": num_groups,
        "num_atoms": num_atoms,
        "num_sparse": num_sparse,
        "support_block_layers": support_block_layers,
        "num_sparse_by_support_block": num_sparse_by_support_block,
        "index_storage_bits": index_storage_bits,
        "prenorm": prenorm,
        "fold_prenorm": fold_prenorm,
        "fixed_basis": fixed_basis,
        "transform_domain": transform_domain,
        "dct_lowband_r": dct_lowband_r,
        "shared_dictionary_over_support_block": shared_dictionary_over_support_block,
        "shared_support_score": shared_support_score,
        "support_search_method": support_search_method,
        "support_candidate_top_m": support_candidate_top_m,
        "ols_candidate_chunk": ols_candidate_chunk,
        "dictionary_residual_refresh_fraction": dictionary_residual_refresh_fraction,
        "dictionary_residual_refresh_batch": dictionary_residual_refresh_batch,
        "dictionary_residual_refresh_iters": dictionary_residual_refresh_iters,
        "dictionary_residual_refresh_method": dictionary_residual_refresh_method,
        "dictionary_residual_refresh_oversample": dictionary_residual_refresh_oversample,
        "dictionary_residual_refresh_kmeans_iters": dictionary_residual_refresh_kmeans_iters,
        "dictionary_residual_refresh_diversity_strength": dictionary_residual_refresh_diversity_strength,
        "dictionary_refit_iters": dictionary_refit_iters,
        "dictionary_refit_batch": dictionary_refit_batch,
        "dictionary_refit_refresh_support": dictionary_refit_refresh_support,
        "dictionary_refit_refresh_top_m": dictionary_refit_refresh_top_m,
        "objective_weighting": objective_weighting,
        "objective_weight_clip": objective_weight_clip,
        "objective_weight_power": objective_weight_power,
        "objective_weight_stats": objective_weight_stats,
        "quant_4bit": quant_4bit,
        "quantization_mode": quantization_mode if quant_4bit else None,
        "dict_group_size": dict_group_size if quant_4bit else None,
        "coef_group_size": coef_group_size if quant_4bit else None,
        "fixed_coef_group_size": fixed_coef_group_size if quant_4bit else None,
        "symmetric_scale_iters": symmetric_scale_iters if quant_4bit else None,
        "coef_refit_after_dict_quant": coef_refit_after_dict_quant if quant_4bit else False,
        "coef_refit_batch": coef_refit_batch if quant_4bit and coef_refit_after_dict_quant else None,
        "coef_refit_stats": coef_refit_stats,
        "original_dtype": str(original_dtype),
        "original_bytes": int(original_bytes),
        "original_mib": original_bytes / 1024**2,
        "fp_sparse_storage": _storage_metrics(fp_storage, original_bytes),
        "final_sparse_storage": _storage_metrics(final_storage, original_bytes),
        "fp_reconstruction": fp_reconstruction,
        "final_reconstruction": final_reconstruction,
        "payload_path": str(payload_path) if payload_path is not None else None,
    }
    context.write_json(artifacts.step_dir / "meta.json", {"step_kind": "ple_sparse_coding", **metrics})
    artifacts.metrics.update(metrics)
    context.record_runtime_value(
        "ple_sparse_coding",
        artifacts.step_name,
        {
            "target": target,
            "payload_path": str(payload_path) if payload_path is not None else None,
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


def _parse_int_list(value: Any) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        return [int(part.strip()) for part in stripped.split(",") if part.strip()]
    return [int(item) for item in value]


def _parse_index_storage_bits(value: Any, num_atoms: int) -> int | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip().lower()
        if stripped in {"", "none", "off", "false"}:
            return None
        if stripped in {"auto", "min", "minimal"}:
            return max(1, int(math.ceil(math.log2(max(num_atoms, 2)))))
        return int(stripped)
    return int(value)


def _build_objective_weights(
    *,
    model: Any,
    mode: str,
    num_layers: int,
    ple_dim: int,
    num_groups: int,
    clip: float,
    power: float,
    torch: Any,
) -> tuple[Any, dict[str, Any] | None]:
    resolved = (mode or "none").strip().lower()
    if resolved in {"", "none", "off", "false"}:
        return None, None
    if ple_dim % num_groups != 0:
        raise ValueError(f"ple_dim={ple_dim} must be divisible by num_groups={num_groups}")
    subdim = ple_dim // num_groups
    if resolved not in {"consumer_diag", "per_layer_projection_colnorm", "projection_colnorm"}:
        raise ValueError(
            f"Unknown objective_weighting={mode!r}; expected none or consumer_diag"
        )

    modules = dict(model.named_modules())
    weights = torch.empty(num_layers, num_groups, subdim, dtype=torch.float32)
    for layer_idx in range(num_layers):
        proj_name = f"model.language_model.layers.{layer_idx}.per_layer_projection"
        norm_name = f"model.language_model.layers.{layer_idx}.post_per_layer_input_norm"
        if proj_name not in modules:
            raise ValueError(f"Missing PLE consumer projection module {proj_name!r}")
        proj_weight = modules[proj_name].weight.detach().float().cpu()
        if proj_weight.ndim != 2 or int(proj_weight.shape[1]) != ple_dim:
            raise ValueError(
                f"{proj_name}.weight shape {tuple(proj_weight.shape)} is incompatible with ple_dim={ple_dim}"
            )
        if norm_name in modules and hasattr(modules[norm_name], "weight"):
            norm_weight = modules[norm_name].weight.detach().float().cpu()
            if int(norm_weight.numel()) == int(proj_weight.shape[0]):
                proj_weight = proj_weight * norm_weight.view(-1, 1)
        coord_weight = proj_weight.square().sum(dim=0).clamp_min(1e-8)
        coord_weight = coord_weight / coord_weight.mean().clamp_min(1e-8)
        if power != 1.0:
            coord_weight = coord_weight.pow(float(power))
            coord_weight = coord_weight / coord_weight.mean().clamp_min(1e-8)
        if clip > 0:
            coord_weight = coord_weight.clamp(min=1.0 / float(clip), max=float(clip))
            coord_weight = coord_weight / coord_weight.mean().clamp_min(1e-8)
        weights[layer_idx] = coord_weight.view(num_groups, subdim)

    flat = weights.reshape(-1)
    stats = {
        "mode": resolved,
        "shape": [int(value) for value in weights.shape],
        "min": float(flat.min().item()),
        "max": float(flat.max().item()),
        "mean": float(flat.mean().item()),
        "std": float(flat.std(unbiased=False).item()),
        "clip": float(clip),
        "power": float(power),
    }
    return weights, stats


def _storage_metrics(storage: dict[str, int], original_bytes: int) -> dict[str, Any]:
    total = int(storage["total"])
    return {
        "bytes": {key: int(value) for key, value in storage.items()},
        "total_bytes": total,
        "total_mib": total / 1024**2,
        "compression_ratio_vs_original_dtype": original_bytes / max(total, 1),
    }
