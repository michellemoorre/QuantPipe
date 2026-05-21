from __future__ import annotations

import gc
import json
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
    support_swap_sweeps = int(config.get("support_swap_sweeps", 0))
    support_swap_top_m = int(config.get("support_swap_top_m", support_candidate_top_m))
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
    adaptive_sparse_budgeting = str(config.get("adaptive_sparse_budgeting", "none"))
    adaptive_sparse_min = int(config.get("adaptive_sparse_min", 0))
    adaptive_sparse_target_average_raw = config.get("adaptive_sparse_target_average")
    adaptive_sparse_target_average = (
        float(adaptive_sparse_target_average_raw) if adaptive_sparse_target_average_raw is not None else None
    )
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
    objective_weight_text_add_special_tokens = bool(config.get("objective_weight_text_add_special_tokens", False))
    objective_weight_clip = float(config.get("objective_weight_clip", 30.0))
    objective_weight_power = float(config.get("objective_weight_power", 1.0))
    objective_metric_shrinkage = float(config.get("objective_metric_shrinkage", 0.0))
    objective_metric_eig_floor = float(config.get("objective_metric_eig_floor", 0.0))
    objective_metric_eig_ceil = float(config.get("objective_metric_eig_ceil", 0.0))
    objective_metric_identity_mix = float(config.get("objective_metric_identity_mix", 0.0))
    objective_weight_shards = int(config.get("objective_weight_shards", 1))
    objective_weight_trim_fraction = float(config.get("objective_weight_trim_fraction", 0.0))
    objective_weight_trace_normalize = bool(config.get("objective_weight_trace_normalize", False))
    objective_weight_shard_eig_floor = float(config.get("objective_weight_shard_eig_floor", 0.0))
    objective_weight_shard_eig_ceil = float(config.get("objective_weight_shard_eig_ceil", 0.0))
    objective_weight_samples = int(config.get("objective_weight_samples", 1))
    objective_weight_temperature = float(config.get("objective_weight_temperature", 1.0))
    objective_weight_seed = int(config.get("objective_weight_seed", context.seed))
    row_weighting = str(config.get("row_weighting", "none"))
    row_weight_power = float(config.get("row_weight_power", 0.5))
    row_weight_clip = float(config.get("row_weight_clip", 30.0))
    row_weight_smoothing = float(config.get("row_weight_smoothing", 1.0))
    row_weight_prompt_file = config.get("row_weight_prompt_file")
    row_weight_meta_file = config.get("row_weight_meta_file")
    row_weight_text_file = config.get("row_weight_text_file")
    row_weight_text_key = str(config.get("row_weight_text_key", "text"))
    row_weight_text_limit_raw = config.get("row_weight_text_limit")
    row_weight_text_limit = int(row_weight_text_limit_raw) if row_weight_text_limit_raw is not None else None
    row_weight_text_add_special_tokens = bool(config.get("row_weight_text_add_special_tokens", False))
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
        f"support_swap_sweeps={support_swap_sweeps} "
        f"support_swap_top_m={support_swap_top_m} "
        f"residual_refresh={dictionary_residual_refresh_fraction:g} "
        f"residual_refresh_iters={dictionary_residual_refresh_iters} "
        f"residual_refresh_method={dictionary_residual_refresh_method} "
        f"dict_refit_iters={dictionary_refit_iters} "
        f"dict_refit_refresh={dictionary_refit_refresh_support} "
        f"dict_refit_refresh_top_m={dictionary_refit_refresh_top_m} "
        f"adaptive_sparse={adaptive_sparse_budgeting} "
        f"adaptive_sparse_min={adaptive_sparse_min} "
        f"adaptive_sparse_target_average={adaptive_sparse_target_average} "
        f"objective_weighting={objective_weighting} "
        f"objective_weight_profile={objective_weight_profile} "
        f"objective_metric_shrinkage={objective_metric_shrinkage} "
        f"objective_metric_identity_mix={objective_metric_identity_mix} "
        f"objective_shards={objective_weight_shards} "
        f"objective_samples={objective_weight_samples} objective_temperature={objective_weight_temperature} "
        f"row_weighting={row_weighting} "
        f"coef_refit_after_dict_quant={coef_refit_after_dict_quant} "
        f"index_bits={index_storage_bits} qmode={quantization_mode}"
    )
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
    row_weights, row_weight_stats = _build_row_weights(
        mode=row_weighting,
        vocab_size=vocab_size,
        tokenizer=context.state.get("tokenizer"),
        processor=context.state.get("processor"),
        prompt_file=row_weight_prompt_file,
        meta_file=row_weight_meta_file,
        text_file=row_weight_text_file,
        text_key=row_weight_text_key,
        text_limit=row_weight_text_limit,
        text_add_special_tokens=row_weight_text_add_special_tokens,
        smoothing=row_weight_smoothing,
        power=row_weight_power,
        clip=row_weight_clip,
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
        support_swap_sweeps=support_swap_sweeps,
        support_swap_top_m=support_swap_top_m,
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
        adaptive_sparse_budgeting=adaptive_sparse_budgeting,
        adaptive_sparse_min=adaptive_sparse_min,
        adaptive_sparse_target_average=adaptive_sparse_target_average,
        objective_weights=objective_weights,
        row_weights=row_weights,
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
        "support_swap_sweeps": support_swap_sweeps,
        "support_swap_top_m": support_swap_top_m,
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
        "adaptive_sparse_budgeting": adaptive_sparse_budgeting,
        "adaptive_sparse_min": adaptive_sparse_min,
        "adaptive_sparse_target_average": adaptive_sparse_target_average,
        "adaptive_sparse_stats": getattr(compressed, "adaptive_sparse_stats", None),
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
        "row_weighting": row_weighting,
        "row_weight_power": row_weight_power,
        "row_weight_clip": row_weight_clip,
        "row_weight_smoothing": row_weight_smoothing,
        "row_weight_prompt_file": row_weight_prompt_file,
        "row_weight_meta_file": row_weight_meta_file,
        "row_weight_text_file": row_weight_text_file,
        "row_weight_text_key": row_weight_text_key,
        "row_weight_text_limit": row_weight_text_limit,
        "row_weight_text_add_special_tokens": row_weight_text_add_special_tokens,
        "row_weight_stats": row_weight_stats,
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
    file_path: Any,
    num_layers: int,
    ple_dim: int,
    num_groups: int,
    clip: float,
    power: float,
    tokenizer: Any,
    processor: Any,
    device: Any,
    prompt_file: Any,
    text_file: Any,
    profile: str,
    text_key: str,
    input_ids_key: str,
    max_records: int,
    max_batches: int,
    seq_len: int,
    batch_size: int,
    text_add_special_tokens: bool,
    torch: Any,
    metric_shrinkage: float = 0.0,
    metric_eig_floor: float = 0.0,
    metric_eig_ceil: float = 0.0,
    metric_identity_mix: float = 0.0,
    fisher_shards: int = 1,
    fisher_trim_fraction: float = 0.0,
    fisher_trace_normalize: bool = False,
    fisher_shard_eig_floor: float = 0.0,
    fisher_shard_eig_ceil: float = 0.0,
    fisher_samples: int = 1,
    fisher_temperature: float = 1.0,
    fisher_seed: int = 0,
) -> tuple[Any, dict[str, Any] | None]:
    resolved = (mode or "none").strip().lower()
    if resolved in {"", "none", "off", "false"}:
        return None, None
    if ple_dim % num_groups != 0:
        raise ValueError(f"ple_dim={ple_dim} must be divisible by num_groups={num_groups}")
    subdim = ple_dim // num_groups
    file_modes = {
        "file",
        "diag_file",
        "fisher_diag",
        "grad_diag",
        "sensitivity_diag",
        "metric_file",
        "full_file",
        "fisher_full",
        "fisher_group",
    }
    if resolved in file_modes:
        if file_path is None:
            raise ValueError(f"objective_weighting={mode!r} requires objective_weight_file")
        weights = _load_objective_weight_file(
            file_path,
            num_layers=num_layers,
            ple_dim=ple_dim,
            num_groups=num_groups,
            subdim=subdim,
            torch=torch,
        )
        weights = _normalize_objective_metric_or_weights(
            weights,
            clip=clip,
            power=power,
            metric_shrinkage=metric_shrinkage,
            metric_eig_floor=metric_eig_floor,
            metric_eig_ceil=metric_eig_ceil,
            metric_identity_mix=metric_identity_mix,
            torch=torch,
        )
        stats = _objective_weight_stats(
            weights,
            torch=torch,
            extra={
                "mode": resolved,
                "source": str(file_path),
                "clip": float(clip),
                "power": float(power),
                "metric_shrinkage": float(metric_shrinkage),
                "metric_eig_floor": float(metric_eig_floor),
                "metric_eig_ceil": float(metric_eig_ceil),
                "metric_identity_mix": float(metric_identity_mix),
            },
        )
        return weights, stats
    if resolved in {
        "robust_empirical_fisher_group",
        "robust_empirical_fisher_full",
        "robust_empirical_fisher_8x8",
        "empirical_fisher_group_robust",
        "empirical_fisher_8x8_robust",
        "robust_group_fisher",
    }:
        weights, fisher_stats = _collect_robust_empirical_ple_fisher_group(
            model=model,
            tokenizer=tokenizer,
            processor=processor,
            device=device,
            prompt_file=prompt_file,
            text_file=text_file,
            profile=profile,
            text_key=text_key,
            input_ids_key=input_ids_key,
            max_records=max_records,
            max_batches=max_batches,
            seq_len=seq_len,
            batch_size=batch_size,
            text_add_special_tokens=text_add_special_tokens,
            num_layers=num_layers,
            ple_dim=ple_dim,
            num_groups=num_groups,
            shards=fisher_shards,
            trim_fraction=fisher_trim_fraction,
            trace_normalize=fisher_trace_normalize,
            shard_eig_floor=fisher_shard_eig_floor,
            shard_eig_ceil=fisher_shard_eig_ceil,
            torch=torch,
        )
        weights = _normalize_objective_metric_or_weights(
            weights,
            clip=clip,
            power=power,
            metric_shrinkage=metric_shrinkage,
            metric_eig_floor=metric_eig_floor,
            metric_eig_ceil=metric_eig_ceil,
            metric_identity_mix=metric_identity_mix,
            torch=torch,
        )
        stats = _objective_weight_stats(
            weights,
            torch=torch,
            extra={
                **fisher_stats,
                "mode": resolved,
                "clip": float(clip),
                "power": float(power),
                "metric_shrinkage": float(metric_shrinkage),
                "metric_eig_floor": float(metric_eig_floor),
                "metric_eig_ceil": float(metric_eig_ceil),
                "metric_identity_mix": float(metric_identity_mix),
            },
        )
        return weights, stats
    if resolved in {"empirical_fisher_group", "empirical_fisher_full", "empirical_fisher_8x8", "group_fisher", "full_fisher"}:
        weights, fisher_stats = _collect_empirical_ple_fisher_group(
            model=model,
            tokenizer=tokenizer,
            processor=processor,
            device=device,
            prompt_file=prompt_file,
            text_file=text_file,
            profile=profile,
            text_key=text_key,
            input_ids_key=input_ids_key,
            max_records=max_records,
            max_batches=max_batches,
            seq_len=seq_len,
            batch_size=batch_size,
            text_add_special_tokens=text_add_special_tokens,
            num_layers=num_layers,
            ple_dim=ple_dim,
            num_groups=num_groups,
            torch=torch,
        )
        weights = _normalize_objective_metric_or_weights(
            weights,
            clip=clip,
            power=power,
            metric_shrinkage=metric_shrinkage,
            metric_eig_floor=metric_eig_floor,
            metric_eig_ceil=metric_eig_ceil,
            metric_identity_mix=metric_identity_mix,
            torch=torch,
        )
        stats = _objective_weight_stats(
            weights,
            torch=torch,
            extra={
                **fisher_stats,
                "mode": resolved,
                "clip": float(clip),
                "power": float(power),
                "metric_shrinkage": float(metric_shrinkage),
                "metric_eig_floor": float(metric_eig_floor),
                "metric_eig_ceil": float(metric_eig_ceil),
                "metric_identity_mix": float(metric_identity_mix),
            },
        )
        return weights, stats
    if resolved in {
        "true_fisher_group",
        "true_fisher_full",
        "true_fisher_8x8",
        "predictive_fisher_group",
        "mc_fisher_group",
        "true_mc_fisher_group",
    }:
        weights, fisher_stats = _collect_true_ple_fisher_group(
            model=model,
            tokenizer=tokenizer,
            processor=processor,
            device=device,
            prompt_file=prompt_file,
            text_file=text_file,
            profile=profile,
            text_key=text_key,
            input_ids_key=input_ids_key,
            max_records=max_records,
            max_batches=max_batches,
            seq_len=seq_len,
            batch_size=batch_size,
            text_add_special_tokens=text_add_special_tokens,
            num_layers=num_layers,
            ple_dim=ple_dim,
            num_groups=num_groups,
            samples=fisher_samples,
            temperature=fisher_temperature,
            seed=fisher_seed,
            torch=torch,
        )
        weights = _normalize_objective_metric_or_weights(
            weights,
            clip=clip,
            power=power,
            metric_shrinkage=metric_shrinkage,
            metric_eig_floor=metric_eig_floor,
            metric_eig_ceil=metric_eig_ceil,
            metric_identity_mix=metric_identity_mix,
            torch=torch,
        )
        stats = _objective_weight_stats(
            weights,
            torch=torch,
            extra={
                **fisher_stats,
                "mode": resolved,
                "clip": float(clip),
                "power": float(power),
                "metric_shrinkage": float(metric_shrinkage),
                "metric_eig_floor": float(metric_eig_floor),
                "metric_eig_ceil": float(metric_eig_ceil),
                "metric_identity_mix": float(metric_identity_mix),
            },
        )
        return weights, stats
    if resolved in {"empirical_fisher", "ce_fisher", "ple_fisher", "grad_empirical"}:
        weights, fisher_stats = _collect_empirical_ple_fisher_diag(
            model=model,
            tokenizer=tokenizer,
            processor=processor,
            device=device,
            prompt_file=prompt_file,
            text_file=text_file,
            profile=profile,
            text_key=text_key,
            input_ids_key=input_ids_key,
            max_records=max_records,
            max_batches=max_batches,
            seq_len=seq_len,
            batch_size=batch_size,
            text_add_special_tokens=text_add_special_tokens,
            num_layers=num_layers,
            ple_dim=ple_dim,
            torch=torch,
        )
        weights = weights.view(num_layers, num_groups, subdim)
        weights = _normalize_objective_weights(weights, clip=clip, power=power)
        flat = weights.reshape(-1)
        stats = {
            **fisher_stats,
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
    if resolved in {"true_fisher", "predictive_fisher", "mc_fisher", "true_mc_fisher"}:
        weights, fisher_stats = _collect_true_ple_fisher_diag(
            model=model,
            tokenizer=tokenizer,
            processor=processor,
            device=device,
            prompt_file=prompt_file,
            text_file=text_file,
            profile=profile,
            text_key=text_key,
            input_ids_key=input_ids_key,
            max_records=max_records,
            max_batches=max_batches,
            seq_len=seq_len,
            batch_size=batch_size,
            text_add_special_tokens=text_add_special_tokens,
            num_layers=num_layers,
            ple_dim=ple_dim,
            samples=fisher_samples,
            temperature=fisher_temperature,
            seed=fisher_seed,
            torch=torch,
        )
        weights = weights.view(num_layers, num_groups, subdim)
        weights = _normalize_objective_weights(weights, clip=clip, power=power)
        flat = weights.reshape(-1)
        stats = {
            **fisher_stats,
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
    if resolved not in {"consumer_diag", "per_layer_projection_colnorm", "projection_colnorm"}:
        raise ValueError(
            f"Unknown objective_weighting={mode!r}; expected none, consumer_diag, empirical_fisher, "
            "empirical_fisher_group, true_fisher, true_fisher_group, or file"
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
        coord_weight = _normalize_objective_weights(
            proj_weight.square().sum(dim=0).view(1, 1, ple_dim),
            clip=clip,
            power=power,
        ).view(ple_dim)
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


def _collect_empirical_ple_fisher_diag(
    *,
    model: Any,
    tokenizer: Any,
    processor: Any,
    device: Any,
    prompt_file: Any,
    text_file: Any,
    profile: str,
    text_key: str,
    input_ids_key: str,
    max_records: int,
    max_batches: int,
    seq_len: int,
    batch_size: int,
    text_add_special_tokens: bool,
    num_layers: int,
    ple_dim: int,
    torch: Any,
) -> tuple[Any, dict[str, Any]]:
    if tokenizer is None and text_file is not None:
        raise RuntimeError("objective_weighting=empirical_fisher requires tokenizer for raw text files")
    import torch.nn.functional as F

    token_ids, source_snapshot = _load_objective_token_ids(
        tokenizer=tokenizer,
        processor=processor,
        prompt_file=prompt_file,
        text_file=text_file,
        profile=profile,
        text_key=text_key,
        input_ids_key=input_ids_key,
        max_records=max_records,
        text_add_special_tokens=text_add_special_tokens,
        torch=torch,
    )
    batches = list(_iter_objective_token_batches(token_ids, seq_len=seq_len, batch_size=batch_size, torch=torch))
    if max_batches > 0:
        batches = batches[: int(max_batches)]
    if not batches:
        raise RuntimeError("objective_weighting=empirical_fisher built no calibration batches")

    ple_module = _find_ple_module_for_fisher(model)
    packed_dim = int(num_layers) * int(ple_dim)
    captured: list[Any] = []

    def hook(_module: Any, _inputs: Any, output: Any) -> Any:
        if not torch.is_tensor(output):
            raise TypeError(f"Expected tensor PLE output, got {type(output).__name__}")
        tracked = output.detach().requires_grad_(True)
        tracked.retain_grad()
        captured.append(tracked)
        return tracked

    was_training = bool(getattr(model, "training", False))
    old_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False
    for param in model.parameters():
        param.requires_grad_(False)

    diag = torch.zeros(num_layers, ple_dim, dtype=torch.float64)
    token_count = 0
    loss_sum = 0.0
    handle = ple_module.register_forward_hook(hook)
    try:
        for batch_index, input_ids_cpu in enumerate(batches, 1):
            input_ids = input_ids_cpu.to(device)
            attention_mask = torch.ones_like(input_ids, device=device)
            captured.clear()
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                logits = out.logits.float()
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = input_ids[:, 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.shape[-1]),
                    shift_labels.reshape(-1),
                    reduction="mean",
                )
                loss.backward()
            if not captured or captured[-1].grad is None:
                raise RuntimeError("PLE output gradient was not captured for empirical Fisher objective")
            grad = captured[-1].grad.detach().float()
            if int(grad.shape[-1]) != packed_dim:
                raise RuntimeError(f"Unexpected PLE grad width {int(grad.shape[-1])}, expected {packed_dim}")
            grad = grad.reshape(-1, num_layers, ple_dim)
            diag += grad.square().sum(dim=0).double().cpu()
            token_count += int(grad.shape[0])
            loss_value = float(loss.detach().cpu().item())
            loss_sum += loss_value
            log.info(
                "PLE empirical Fisher: "
                f"batch={batch_index}/{len(batches)} tokens={token_count} loss={loss_value:.6f}"
            )
            del input_ids, attention_mask, out, logits, shift_logits, shift_labels, loss, grad
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        handle.remove()
        if hasattr(model, "config"):
            model.config.use_cache = old_use_cache
        if was_training:
            model.train()

    raw_diag = (diag / max(token_count, 1)).float().clamp_min(1.0e-30)
    flat = raw_diag.reshape(-1)
    stats = {
        "source": source_snapshot.get("source"),
        "prompt_file": source_snapshot.get("prompt_file"),
        "text_file": source_snapshot.get("text_file"),
        "profile": source_snapshot.get("profile"),
        "records": int(source_snapshot.get("records", 0)),
        "source_tokens": int(source_snapshot.get("tokens", 0)),
        "batches": int(len(batches)),
        "tokens": int(token_count),
        "seq_len": int(seq_len),
        "batch_size": int(batch_size),
        "mean_loss": float(loss_sum / max(len(batches), 1)),
        "raw_min": float(flat.min().item()),
        "raw_max": float(flat.max().item()),
        "raw_mean": float(flat.mean().item()),
        "raw_std": float(flat.std(unbiased=False).item()),
    }
    return raw_diag.contiguous(), stats


def _collect_empirical_ple_fisher_group(
    *,
    model: Any,
    tokenizer: Any,
    processor: Any,
    device: Any,
    prompt_file: Any,
    text_file: Any,
    profile: str,
    text_key: str,
    input_ids_key: str,
    max_records: int,
    max_batches: int,
    seq_len: int,
    batch_size: int,
    text_add_special_tokens: bool,
    num_layers: int,
    ple_dim: int,
    num_groups: int,
    torch: Any,
) -> tuple[Any, dict[str, Any]]:
    if ple_dim % num_groups != 0:
        raise ValueError(f"ple_dim={ple_dim} must be divisible by num_groups={num_groups}")
    if tokenizer is None and text_file is not None:
        raise RuntimeError("objective_weighting=empirical_fisher_group requires tokenizer for raw text files")
    import torch.nn.functional as F

    token_ids, source_snapshot = _load_objective_token_ids(
        tokenizer=tokenizer,
        processor=processor,
        prompt_file=prompt_file,
        text_file=text_file,
        profile=profile,
        text_key=text_key,
        input_ids_key=input_ids_key,
        max_records=max_records,
        text_add_special_tokens=text_add_special_tokens,
        torch=torch,
    )
    batches = list(_iter_objective_token_batches(token_ids, seq_len=seq_len, batch_size=batch_size, torch=torch))
    if max_batches > 0:
        batches = batches[: int(max_batches)]
    if not batches:
        raise RuntimeError("objective_weighting=empirical_fisher_group built no calibration batches")

    ple_module = _find_ple_module_for_fisher(model)
    packed_dim = int(num_layers) * int(ple_dim)
    subdim = int(ple_dim // num_groups)
    captured: list[Any] = []

    def hook(_module: Any, _inputs: Any, output: Any) -> Any:
        if not torch.is_tensor(output):
            raise TypeError(f"Expected tensor PLE output, got {type(output).__name__}")
        tracked = output.detach().requires_grad_(True)
        tracked.retain_grad()
        captured.append(tracked)
        return tracked

    was_training = bool(getattr(model, "training", False))
    old_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False
    for param in model.parameters():
        param.requires_grad_(False)

    fisher = torch.zeros(num_layers, num_groups, subdim, subdim, dtype=torch.float64)
    token_count = 0
    loss_sum = 0.0
    handle = ple_module.register_forward_hook(hook)
    try:
        for batch_index, input_ids_cpu in enumerate(batches, 1):
            input_ids = input_ids_cpu.to(device)
            attention_mask = torch.ones_like(input_ids, device=device)
            captured.clear()
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                logits = out.logits.float()
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = input_ids[:, 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.shape[-1]),
                    shift_labels.reshape(-1),
                    reduction="mean",
                )
                loss.backward()
            if not captured or captured[-1].grad is None:
                raise RuntimeError("PLE output gradient was not captured for empirical Fisher objective")
            grad = captured[-1].grad.detach().float()
            if int(grad.shape[-1]) != packed_dim:
                raise RuntimeError(f"Unexpected PLE grad width {int(grad.shape[-1])}, expected {packed_dim}")
            grad = grad.reshape(-1, num_layers, num_groups, subdim)
            fisher += torch.einsum("tlgd,tlge->lgde", grad, grad).double().cpu()
            token_count += int(grad.shape[0])
            loss_value = float(loss.detach().cpu().item())
            loss_sum += loss_value
            log.info(
                "PLE empirical group Fisher: "
                f"batch={batch_index}/{len(batches)} tokens={token_count} loss={loss_value:.6f}"
            )
            del input_ids, attention_mask, out, logits, shift_logits, shift_labels, loss, grad
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        handle.remove()
        if hasattr(model, "config"):
            model.config.use_cache = old_use_cache
        if was_training:
            model.train()

    raw = (fisher / max(token_count, 1)).float()
    raw = 0.5 * (raw + raw.transpose(-1, -2))
    diag = raw.diagonal(dim1=-2, dim2=-1)
    eigvals = torch.linalg.eigvalsh(raw).reshape(-1, subdim)
    stats = {
        "source": source_snapshot.get("source"),
        "prompt_file": source_snapshot.get("prompt_file"),
        "text_file": source_snapshot.get("text_file"),
        "profile": source_snapshot.get("profile"),
        "records": int(source_snapshot.get("records", 0)),
        "source_tokens": int(source_snapshot.get("tokens", 0)),
        "batches": int(len(batches)),
        "tokens": int(token_count),
        "seq_len": int(seq_len),
        "batch_size": int(batch_size),
        "mean_loss": float(loss_sum / max(len(batches), 1)),
        "raw_diag_min": float(diag.min().item()),
        "raw_diag_max": float(diag.max().item()),
        "raw_diag_mean": float(diag.mean().item()),
        "raw_diag_std": float(diag.std(unbiased=False).item()),
        "raw_eig_min": float(eigvals.min().item()),
        "raw_eig_max": float(eigvals.max().item()),
        "raw_eig_mean": float(eigvals.mean().item()),
    }
    return raw.contiguous(), stats


def _collect_robust_empirical_ple_fisher_group(
    *,
    model: Any,
    tokenizer: Any,
    processor: Any,
    device: Any,
    prompt_file: Any,
    text_file: Any,
    profile: str,
    text_key: str,
    input_ids_key: str,
    max_records: int,
    max_batches: int,
    seq_len: int,
    batch_size: int,
    text_add_special_tokens: bool,
    num_layers: int,
    ple_dim: int,
    num_groups: int,
    shards: int,
    trim_fraction: float,
    trace_normalize: bool,
    shard_eig_floor: float,
    shard_eig_ceil: float,
    torch: Any,
) -> tuple[Any, dict[str, Any]]:
    if ple_dim % num_groups != 0:
        raise ValueError(f"ple_dim={ple_dim} must be divisible by num_groups={num_groups}")
    if tokenizer is None and text_file is not None:
        raise RuntimeError("objective_weighting=robust_empirical_fisher_group requires tokenizer for raw text files")
    import torch.nn.functional as F

    token_ids, source_snapshot = _load_objective_token_ids(
        tokenizer=tokenizer,
        processor=processor,
        prompt_file=prompt_file,
        text_file=text_file,
        profile=profile,
        text_key=text_key,
        input_ids_key=input_ids_key,
        max_records=max_records,
        text_add_special_tokens=text_add_special_tokens,
        torch=torch,
    )
    batches = list(_iter_objective_token_batches(token_ids, seq_len=seq_len, batch_size=batch_size, torch=torch))
    if max_batches > 0:
        batches = batches[: int(max_batches)]
    if not batches:
        raise RuntimeError("objective_weighting=robust_empirical_fisher_group built no calibration batches")

    requested_shards = max(1, int(shards))
    active_shards = min(requested_shards, len(batches))
    ple_module = _find_ple_module_for_fisher(model)
    packed_dim = int(num_layers) * int(ple_dim)
    subdim = int(ple_dim // num_groups)
    captured: list[Any] = []
    dtype_events: list[dict[str, str]] = []

    def hook(_module: Any, _inputs: Any, output: Any) -> Any:
        if not torch.is_tensor(output):
            raise TypeError(f"Expected tensor PLE output, got {type(output).__name__}")
        tracked = output.detach().float().requires_grad_(True)
        returned = tracked.to(dtype=output.dtype)
        tracked.retain_grad()
        captured.append(tracked)
        if len(dtype_events) < 3:
            dtype_events.append(
                {
                    "output": str(output.dtype),
                    "tracked": str(tracked.dtype),
                    "returned": str(returned.dtype),
                }
            )
        return returned

    was_training = bool(getattr(model, "training", False))
    old_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False
    for param in model.parameters():
        param.requires_grad_(False)

    fisher = torch.zeros(active_shards, num_layers, num_groups, subdim, subdim, dtype=torch.float64)
    shard_token_counts = torch.zeros(active_shards, dtype=torch.long)
    token_count = 0
    loss_sum = 0.0
    grad_dtypes: list[str] = []
    handle = ple_module.register_forward_hook(hook)
    try:
        for batch_index, input_ids_cpu in enumerate(batches, 1):
            input_ids = input_ids_cpu.to(device)
            attention_mask = torch.ones_like(input_ids, device=device)
            captured.clear()
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                logits = out.logits.float()
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = input_ids[:, 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.shape[-1]),
                    shift_labels.reshape(-1),
                    reduction="mean",
                )
                loss.backward()
            if not captured or captured[-1].grad is None:
                raise RuntimeError("PLE output gradient was not captured for robust empirical Fisher objective")
            grad_raw = captured[-1].grad.detach()
            if len(grad_dtypes) < 3:
                grad_dtypes.append(str(grad_raw.dtype))
            grad = grad_raw.float()
            if int(grad.shape[-1]) != packed_dim:
                raise RuntimeError(f"Unexpected PLE grad width {int(grad.shape[-1])}, expected {packed_dim}")
            grad = grad.reshape(-1, num_layers, num_groups, subdim)
            shard_index = min(((batch_index - 1) * active_shards) // len(batches), active_shards - 1)
            fisher[shard_index] += torch.einsum("tlgd,tlge->lgde", grad, grad).double().cpu()
            shard_token_counts[shard_index] += int(grad.shape[0])
            token_count += int(grad.shape[0])
            loss_value = float(loss.detach().cpu().item())
            loss_sum += loss_value
            log.info(
                "PLE robust empirical group Fisher: "
                f"batch={batch_index}/{len(batches)} shard={shard_index + 1}/{active_shards} "
                f"tokens={token_count} loss={loss_value:.6f}"
            )
            del input_ids, attention_mask, out, logits, shift_logits, shift_labels, loss, grad_raw, grad
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        handle.remove()
        if hasattr(model, "config"):
            model.config.use_cache = old_use_cache
        if was_training:
            model.train()

    shard_metrics = fisher / shard_token_counts.clamp_min(1).view(active_shards, 1, 1, 1, 1).double()
    shard_metrics = shard_metrics.float()
    shard_metrics = _symmetrize_group_metric(shard_metrics)
    if trace_normalize:
        shard_metrics = _trace_normalize_group_metric(shard_metrics, torch=torch)
    if shard_eig_floor > 0 or shard_eig_ceil > 0 or trace_normalize:
        shard_metrics = _project_group_metric(
            shard_metrics,
            eig_floor=shard_eig_floor,
            eig_ceil=shard_eig_ceil,
            trace_normalize=trace_normalize,
            torch=torch,
        )

    raw_mean = shard_metrics.mean(dim=0)
    rel_to_mean = (
        (shard_metrics - raw_mean.unsqueeze(0)).flatten(start_dim=-2).norm(dim=-1)
        / raw_mean.flatten(start_dim=-2).norm(dim=-1).clamp_min(1.0e-30).unsqueeze(0)
    )
    raw = _trimmed_mean(shard_metrics, trim_fraction=trim_fraction, dim=0, torch=torch)
    raw = _symmetrize_group_metric(raw)
    raw = _project_group_metric(
        raw,
        eig_floor=shard_eig_floor,
        eig_ceil=shard_eig_ceil,
        trace_normalize=trace_normalize,
        torch=torch,
    )
    diag = raw.diagonal(dim1=-2, dim2=-1)
    eigvals = torch.linalg.eigvalsh(raw).reshape(-1, subdim)
    nonempty_shards = int((shard_token_counts > 0).sum().item())
    stats = {
        "source": source_snapshot.get("source"),
        "prompt_file": source_snapshot.get("prompt_file"),
        "text_file": source_snapshot.get("text_file"),
        "profile": source_snapshot.get("profile"),
        "records": int(source_snapshot.get("records", 0)),
        "source_tokens": int(source_snapshot.get("tokens", 0)),
        "batches": int(len(batches)),
        "tokens": int(token_count),
        "seq_len": int(seq_len),
        "batch_size": int(batch_size),
        "mean_loss": float(loss_sum / max(len(batches), 1)),
        "requested_shards": int(requested_shards),
        "shards": int(active_shards),
        "nonempty_shards": int(nonempty_shards),
        "shard_tokens_min": int(shard_token_counts.min().item()),
        "shard_tokens_max": int(shard_token_counts.max().item()),
        "shard_tokens": [int(value) for value in shard_token_counts.tolist()],
        "trim_fraction": float(trim_fraction),
        "trace_normalize_before_aggregate": bool(trace_normalize),
        "shard_eig_floor": float(shard_eig_floor),
        "shard_eig_ceil": float(shard_eig_ceil),
        "hook_dtype_events": dtype_events,
        "grad_dtypes": grad_dtypes,
        "shard_rel_fro_to_mean_mean": float(rel_to_mean.mean().item()),
        "shard_rel_fro_to_mean_p95": float(torch.quantile(rel_to_mean.reshape(-1), 0.95).item()),
        "shard_rel_fro_to_mean_max": float(rel_to_mean.max().item()),
        "raw_diag_min": float(diag.min().item()),
        "raw_diag_max": float(diag.max().item()),
        "raw_diag_mean": float(diag.mean().item()),
        "raw_diag_std": float(diag.std(unbiased=False).item()),
        "raw_eig_min": float(eigvals.min().item()),
        "raw_eig_max": float(eigvals.max().item()),
        "raw_eig_mean": float(eigvals.mean().item()),
    }
    return raw.contiguous(), stats


def _collect_true_ple_fisher_diag(
    *,
    model: Any,
    tokenizer: Any,
    processor: Any,
    device: Any,
    prompt_file: Any,
    text_file: Any,
    profile: str,
    text_key: str,
    input_ids_key: str,
    max_records: int,
    max_batches: int,
    seq_len: int,
    batch_size: int,
    text_add_special_tokens: bool,
    num_layers: int,
    ple_dim: int,
    samples: int,
    temperature: float,
    seed: int,
    torch: Any,
) -> tuple[Any, dict[str, Any]]:
    if tokenizer is None and text_file is not None:
        raise RuntimeError("objective_weighting=true_fisher requires tokenizer for raw text files")

    token_ids, source_snapshot = _load_objective_token_ids(
        tokenizer=tokenizer,
        processor=processor,
        prompt_file=prompt_file,
        text_file=text_file,
        profile=profile,
        text_key=text_key,
        input_ids_key=input_ids_key,
        max_records=max_records,
        text_add_special_tokens=text_add_special_tokens,
        torch=torch,
    )
    batches = list(_iter_objective_token_batches(token_ids, seq_len=seq_len, batch_size=batch_size, torch=torch))
    if max_batches > 0:
        batches = batches[: int(max_batches)]
    if not batches:
        raise RuntimeError("objective_weighting=true_fisher built no calibration batches")

    ple_module = _find_ple_module_for_fisher(model)
    packed_dim = int(num_layers) * int(ple_dim)
    captured: list[Any] = []

    def hook(_module: Any, _inputs: Any, output: Any) -> Any:
        if not torch.is_tensor(output):
            raise TypeError(f"Expected tensor PLE output, got {type(output).__name__}")
        tracked = output.detach().requires_grad_(True)
        tracked.retain_grad()
        captured.append(tracked)
        return tracked

    was_training = bool(getattr(model, "training", False))
    old_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False
    for param in model.parameters():
        param.requires_grad_(False)

    diag = torch.zeros(num_layers, ple_dim, dtype=torch.float64)
    token_count = 0
    loss_sum = 0.0
    loss_count = 0
    sample_count = max(1, int(samples))
    temp = max(float(temperature), 1.0e-6)
    handle = ple_module.register_forward_hook(hook)
    try:
        for batch_index, input_ids_cpu in enumerate(batches, 1):
            input_ids = input_ids_cpu.to(device)
            attention_mask = torch.ones_like(input_ids, device=device)
            captured.clear()
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                logits = out.logits.float()
                shift_logits = logits[:, :-1, :].contiguous() / temp
                flat_logits = shift_logits.reshape(-1, shift_logits.shape[-1])
                with torch.no_grad():
                    probs = torch.softmax(flat_logits, dim=-1)
                    generator = torch.Generator(device=flat_logits.device).manual_seed(
                        int(seed) + 1_000_003 * batch_index
                    )
                    sampled = torch.multinomial(
                        probs,
                        num_samples=sample_count,
                        replacement=True,
                        generator=generator,
                    )
                    del probs
                log_probs = torch.log_softmax(flat_logits, dim=-1)
                for sample_idx in range(sample_count):
                    if captured[-1].grad is not None:
                        captured[-1].grad = None
                    model.zero_grad(set_to_none=True)
                    sample_loss = -log_probs.gather(1, sampled[:, sample_idx : sample_idx + 1]).mean()
                    sample_loss.backward(retain_graph=sample_idx + 1 < sample_count)
                    if not captured or captured[-1].grad is None:
                        raise RuntimeError("PLE output gradient was not captured for true Fisher objective")
                    grad = captured[-1].grad.detach().float()
                    if int(grad.shape[-1]) != packed_dim:
                        raise RuntimeError(f"Unexpected PLE grad width {int(grad.shape[-1])}, expected {packed_dim}")
                    grad = grad.reshape(-1, num_layers, ple_dim)
                    diag += grad.square().sum(dim=0).double().cpu()
                    token_count += int(grad.shape[0])
                    loss_sum += float(sample_loss.detach().cpu().item())
                    loss_count += 1
            log.info(
                "PLE true Fisher: "
                f"batch={batch_index}/{len(batches)} samples={sample_count} "
                f"tokens={token_count} loss={loss_sum / max(loss_count, 1):.6f}"
            )
            del input_ids, attention_mask, out, logits, shift_logits, flat_logits, log_probs, sampled
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        handle.remove()
        if hasattr(model, "config"):
            model.config.use_cache = old_use_cache
        if was_training:
            model.train()

    raw_diag = (diag / max(token_count, 1)).float().clamp_min(1.0e-30)
    flat = raw_diag.reshape(-1)
    stats = {
        "source": source_snapshot.get("source"),
        "prompt_file": source_snapshot.get("prompt_file"),
        "text_file": source_snapshot.get("text_file"),
        "profile": source_snapshot.get("profile"),
        "records": int(source_snapshot.get("records", 0)),
        "source_tokens": int(source_snapshot.get("tokens", 0)),
        "batches": int(len(batches)),
        "tokens": int(token_count),
        "seq_len": int(seq_len),
        "batch_size": int(batch_size),
        "samples": int(sample_count),
        "temperature": float(temp),
        "mean_loss": float(loss_sum / max(loss_count, 1)),
        "raw_min": float(flat.min().item()),
        "raw_max": float(flat.max().item()),
        "raw_mean": float(flat.mean().item()),
        "raw_std": float(flat.std(unbiased=False).item()),
    }
    return raw_diag.contiguous(), stats


def _collect_true_ple_fisher_group(
    *,
    model: Any,
    tokenizer: Any,
    processor: Any,
    device: Any,
    prompt_file: Any,
    text_file: Any,
    profile: str,
    text_key: str,
    input_ids_key: str,
    max_records: int,
    max_batches: int,
    seq_len: int,
    batch_size: int,
    text_add_special_tokens: bool,
    num_layers: int,
    ple_dim: int,
    num_groups: int,
    samples: int,
    temperature: float,
    seed: int,
    torch: Any,
) -> tuple[Any, dict[str, Any]]:
    if ple_dim % num_groups != 0:
        raise ValueError(f"ple_dim={ple_dim} must be divisible by num_groups={num_groups}")
    if tokenizer is None and text_file is not None:
        raise RuntimeError("objective_weighting=true_fisher_group requires tokenizer for raw text files")

    token_ids, source_snapshot = _load_objective_token_ids(
        tokenizer=tokenizer,
        processor=processor,
        prompt_file=prompt_file,
        text_file=text_file,
        profile=profile,
        text_key=text_key,
        input_ids_key=input_ids_key,
        max_records=max_records,
        text_add_special_tokens=text_add_special_tokens,
        torch=torch,
    )
    batches = list(_iter_objective_token_batches(token_ids, seq_len=seq_len, batch_size=batch_size, torch=torch))
    if max_batches > 0:
        batches = batches[: int(max_batches)]
    if not batches:
        raise RuntimeError("objective_weighting=true_fisher_group built no calibration batches")

    ple_module = _find_ple_module_for_fisher(model)
    packed_dim = int(num_layers) * int(ple_dim)
    subdim = int(ple_dim // num_groups)
    captured: list[Any] = []

    def hook(_module: Any, _inputs: Any, output: Any) -> Any:
        if not torch.is_tensor(output):
            raise TypeError(f"Expected tensor PLE output, got {type(output).__name__}")
        tracked = output.detach().requires_grad_(True)
        tracked.retain_grad()
        captured.append(tracked)
        return tracked

    was_training = bool(getattr(model, "training", False))
    old_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False
    for param in model.parameters():
        param.requires_grad_(False)

    fisher = torch.zeros(num_layers, num_groups, subdim, subdim, dtype=torch.float64)
    token_count = 0
    loss_sum = 0.0
    loss_count = 0
    sample_count = max(1, int(samples))
    temp = max(float(temperature), 1.0e-6)
    handle = ple_module.register_forward_hook(hook)
    try:
        for batch_index, input_ids_cpu in enumerate(batches, 1):
            input_ids = input_ids_cpu.to(device)
            attention_mask = torch.ones_like(input_ids, device=device)
            captured.clear()
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                logits = out.logits.float()
                shift_logits = logits[:, :-1, :].contiguous() / temp
                flat_logits = shift_logits.reshape(-1, shift_logits.shape[-1])
                with torch.no_grad():
                    probs = torch.softmax(flat_logits, dim=-1)
                    generator = torch.Generator(device=flat_logits.device).manual_seed(
                        int(seed) + 1_000_003 * batch_index
                    )
                    sampled = torch.multinomial(
                        probs,
                        num_samples=sample_count,
                        replacement=True,
                        generator=generator,
                    )
                    del probs
                log_probs = torch.log_softmax(flat_logits, dim=-1)
                for sample_idx in range(sample_count):
                    if captured[-1].grad is not None:
                        captured[-1].grad = None
                    model.zero_grad(set_to_none=True)
                    sample_loss = -log_probs.gather(1, sampled[:, sample_idx : sample_idx + 1]).mean()
                    sample_loss.backward(retain_graph=sample_idx + 1 < sample_count)
                    if not captured or captured[-1].grad is None:
                        raise RuntimeError("PLE output gradient was not captured for true Fisher objective")
                    grad = captured[-1].grad.detach().float()
                    if int(grad.shape[-1]) != packed_dim:
                        raise RuntimeError(f"Unexpected PLE grad width {int(grad.shape[-1])}, expected {packed_dim}")
                    grad = grad.reshape(-1, num_layers, num_groups, subdim)
                    fisher += torch.einsum("tlgd,tlge->lgde", grad, grad).double().cpu()
                    token_count += int(grad.shape[0])
                    loss_sum += float(sample_loss.detach().cpu().item())
                    loss_count += 1
            log.info(
                "PLE true group Fisher: "
                f"batch={batch_index}/{len(batches)} samples={sample_count} "
                f"tokens={token_count} loss={loss_sum / max(loss_count, 1):.6f}"
            )
            del input_ids, attention_mask, out, logits, shift_logits, flat_logits, log_probs, sampled
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        handle.remove()
        if hasattr(model, "config"):
            model.config.use_cache = old_use_cache
        if was_training:
            model.train()

    raw = (fisher / max(token_count, 1)).float()
    raw = 0.5 * (raw + raw.transpose(-1, -2))
    diag = raw.diagonal(dim1=-2, dim2=-1)
    eigvals = torch.linalg.eigvalsh(raw).reshape(-1, subdim)
    stats = {
        "source": source_snapshot.get("source"),
        "prompt_file": source_snapshot.get("prompt_file"),
        "text_file": source_snapshot.get("text_file"),
        "profile": source_snapshot.get("profile"),
        "records": int(source_snapshot.get("records", 0)),
        "source_tokens": int(source_snapshot.get("tokens", 0)),
        "batches": int(len(batches)),
        "tokens": int(token_count),
        "seq_len": int(seq_len),
        "batch_size": int(batch_size),
        "samples": int(sample_count),
        "temperature": float(temp),
        "mean_loss": float(loss_sum / max(loss_count, 1)),
        "raw_diag_min": float(diag.min().item()),
        "raw_diag_max": float(diag.max().item()),
        "raw_diag_mean": float(diag.mean().item()),
        "raw_diag_std": float(diag.std(unbiased=False).item()),
        "raw_eig_min": float(eigvals.min().item()),
        "raw_eig_max": float(eigvals.max().item()),
        "raw_eig_mean": float(eigvals.mean().item()),
    }
    return raw.contiguous(), stats


def _find_ple_module_for_fisher(model: Any) -> Any:
    for module in model.modules():
        if hasattr(module, "embed_tokens_per_layer"):
            return module.embed_tokens_per_layer
    raise RuntimeError("Could not find module attribute embed_tokens_per_layer for empirical Fisher objective.")


def _load_objective_token_ids(
    *,
    tokenizer: Any,
    processor: Any,
    prompt_file: Any,
    text_file: Any,
    profile: str,
    text_key: str,
    input_ids_key: str,
    max_records: int,
    text_add_special_tokens: bool,
    torch: Any,
) -> tuple[list[int], dict[str, Any]]:
    ids: list[int] = []
    limit = int(max_records)
    if text_file is not None:
        path = Path(str(text_file)).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        n_records = 0
        with path.open("r", encoding="utf-8") as handle:
            for line_index, line in enumerate(handle):
                if limit > 0 and line_index >= limit:
                    break
                line = line.strip()
                if not line:
                    continue
                payload = json.loads(line)
                n_records += 1
                input_ids = payload.get(input_ids_key)
                if isinstance(input_ids, list) and input_ids and all(isinstance(item, int) for item in input_ids):
                    ids.extend(int(value) for value in input_ids)
                    continue
                text = payload.get(text_key)
                if not isinstance(text, str) or not text:
                    continue
                ids.extend(
                    _tokenize_raw_text(
                        tokenizer=tokenizer,
                        text=text,
                        add_special_tokens=text_add_special_tokens,
                    )
                )
        return ids, {"source": "text_file", "text_file": str(path), "records": n_records, "tokens": len(ids)}

    from pipeline.evaluation.distribution_proxy import (
        load_distribution_prompt_records,
        resolve_distribution_proxy_config,
    )

    if prompt_file is not None:
        data_cfg = {"prompt_file": str(prompt_file)}
        source = "prompt_file"
        profile_name = None
    else:
        profile_name = str(profile or "light")
        proxy_cfg = resolve_distribution_proxy_config({"profile": profile_name})
        data_cfg = dict(proxy_cfg["data"])
        source = f"dist_proxy:{profile_name}"
    records, snapshot = load_distribution_prompt_records(
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        processor=processor,
        seed=0,
    )
    if limit > 0:
        records = records[:limit]
    for record in records:
        ids.extend(int(value) for value in record["input_ids"])
    return ids, {
        "source": source,
        "profile": profile_name,
        "prompt_file": snapshot.get("prompt_file"),
        "records": len(records),
        "tokens": len(ids),
    }


def _iter_objective_token_batches(token_ids: list[int], *, seq_len: int, batch_size: int, torch: Any) -> Any:
    seq_len = int(seq_len)
    batch_size = int(batch_size)
    if seq_len < 2:
        raise ValueError("objective_weight_seq_len must be at least 2")
    chunks = []
    for start in range(0, max(0, len(token_ids) - seq_len + 1), seq_len):
        chunks.append(torch.tensor(token_ids[start : start + seq_len], dtype=torch.long))
        if len(chunks) == batch_size:
            yield torch.stack(chunks, dim=0)
            chunks = []


def _load_objective_weight_file(
    file_path: Any,
    *,
    num_layers: int,
    ple_dim: int,
    num_groups: int,
    subdim: int,
    torch: Any,
) -> Any:
    path = Path(str(file_path))
    if not path.exists():
        raise FileNotFoundError(f"objective_weight_file does not exist: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        for key in (
            "weights",
            "objective_weights",
            "ple_objective_weights",
            "metric",
            "objective_metric",
            "ple_objective_metric",
            "fisher_full",
            "ple_fisher_full",
            "fisher_group",
            "ple_fisher_group",
            "ple_fisher_diag",
            "fisher_diag",
            "grad_diag",
            "diag",
        ):
            if key in payload:
                payload = payload[key]
                break
        else:
            raise ValueError(
                f"objective_weight_file dict has no supported tensor key: {path}"
            )
    weights = torch.as_tensor(payload, dtype=torch.float32)
    if tuple(weights.shape) == (num_layers, ple_dim):
        return weights.view(num_layers, num_groups, subdim).contiguous()
    if tuple(weights.shape) == (num_layers, num_groups, subdim):
        return weights.contiguous()
    if tuple(weights.shape) == (num_layers, num_groups, subdim, subdim):
        return weights.contiguous()
    raise ValueError(
        f"objective_weight_file tensor shape {tuple(weights.shape)} is incompatible; "
        f"expected {(num_layers, ple_dim)}, {(num_layers, num_groups, subdim)}, "
        f"or {(num_layers, num_groups, subdim, subdim)}"
    )


def _symmetrize_group_metric(metric: Any) -> Any:
    return 0.5 * (metric + metric.transpose(-1, -2))


def _trace_normalize_group_metric(metric: Any, *, torch: Any) -> Any:
    dim = int(metric.shape[-1])
    trace = metric.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    return metric * (float(dim) / trace.clamp_min(1.0e-30))


def _project_group_metric(
    metric: Any,
    *,
    eig_floor: float,
    eig_ceil: float,
    trace_normalize: bool,
    torch: Any,
) -> Any:
    metric = _symmetrize_group_metric(metric.float())
    eigvals, eigvecs = torch.linalg.eigh(metric)
    lower = max(float(eig_floor), 1.0e-12)
    upper = float(eig_ceil) if float(eig_ceil) > 0 else float("inf")
    eigvals = eigvals.clamp(min=lower, max=upper)
    projected = (eigvecs * eigvals.unsqueeze(-2)) @ eigvecs.transpose(-1, -2)
    if trace_normalize:
        projected = _trace_normalize_group_metric(projected, torch=torch)
    return _symmetrize_group_metric(projected).contiguous()


def _trimmed_mean(values: Any, *, trim_fraction: float, dim: int, torch: Any) -> Any:
    count = int(values.shape[dim])
    trim = int(math.floor(float(trim_fraction) * count))
    if trim <= 0 or count - 2 * trim <= 0:
        return values.mean(dim=dim)
    sorted_values, _indices = torch.sort(values, dim=dim)
    return sorted_values.narrow(dim, trim, count - 2 * trim).mean(dim=dim)


def _normalize_objective_metric_or_weights(
    weights: Any,
    *,
    clip: float,
    power: float,
    metric_shrinkage: float,
    metric_eig_floor: float,
    metric_eig_ceil: float,
    torch: Any,
    metric_identity_mix: float = 0.0,
) -> Any:
    if weights.ndim == 4 and int(weights.shape[-1]) == int(weights.shape[-2]):
        return _normalize_objective_metric(
            weights,
            clip=clip,
            power=power,
            shrinkage=metric_shrinkage,
            eig_floor=metric_eig_floor,
            eig_ceil=metric_eig_ceil,
            identity_mix=metric_identity_mix,
            torch=torch,
        )
    return _normalize_objective_weights(weights, clip=clip, power=power)


def _normalize_objective_metric(
    metric: Any,
    *,
    clip: float,
    power: float,
    shrinkage: float,
    eig_floor: float,
    eig_ceil: float,
    identity_mix: float,
    torch: Any,
) -> Any:
    metric = metric.float()
    metric = 0.5 * (metric + metric.transpose(-1, -2))
    rho = min(max(float(shrinkage), 0.0), 1.0)
    if rho > 0:
        diag = torch.diag_embed(metric.diagonal(dim1=-2, dim2=-1))
        metric = (1.0 - rho) * metric + rho * diag
    eigvals, eigvecs = torch.linalg.eigh(metric)
    eigvals = eigvals.clamp_min(1.0e-12)
    if power != 1.0:
        eigvals = eigvals.pow(float(power))
    dim = int(metric.shape[-1])
    eigvals = eigvals * (float(dim) / eigvals.sum(dim=-1, keepdim=True).clamp_min(1.0e-12))
    if clip > 0:
        eigvals = eigvals.clamp(min=1.0 / float(clip), max=float(clip))
        eigvals = eigvals * (float(dim) / eigvals.sum(dim=-1, keepdim=True).clamp_min(1.0e-12))
    if eig_floor > 0 or eig_ceil > 0:
        lower = float(eig_floor) if eig_floor > 0 else 0.0
        upper = float(eig_ceil) if eig_ceil > 0 else float("inf")
        eigvals = eigvals.clamp(min=max(lower, 1.0e-12), max=upper)
        eigvals = eigvals * (float(dim) / eigvals.sum(dim=-1, keepdim=True).clamp_min(1.0e-12))
    metric = (eigvecs * eigvals.unsqueeze(-2)) @ eigvecs.transpose(-1, -2)
    identity_rho = min(max(float(identity_mix), 0.0), 1.0)
    if identity_rho > 0:
        eye = torch.eye(dim, dtype=metric.dtype, device=metric.device)
        metric = (1.0 - identity_rho) * metric + identity_rho * eye.view(
            *((1,) * (metric.ndim - 2)), dim, dim
        )
        metric = 0.5 * (metric + metric.transpose(-1, -2))
        eigvals, eigvecs = torch.linalg.eigh(metric)
        eigvals = eigvals.clamp_min(1.0e-12)
        eigvals = eigvals * (float(dim) / eigvals.sum(dim=-1, keepdim=True).clamp_min(1.0e-12))
        metric = (eigvecs * eigvals.unsqueeze(-2)) @ eigvecs.transpose(-1, -2)
    return metric.contiguous()


def _normalize_objective_weights(weights: Any, *, clip: float, power: float) -> Any:
    weights = weights.float().clamp_min(1.0e-8)
    weights = weights / weights.mean(dim=-1, keepdim=True).clamp_min(1.0e-8)
    if power != 1.0:
        weights = weights.pow(float(power))
        weights = weights / weights.mean(dim=-1, keepdim=True).clamp_min(1.0e-8)
    if clip > 0:
        weights = weights.clamp(min=1.0 / float(clip), max=float(clip))
        weights = weights / weights.mean(dim=-1, keepdim=True).clamp_min(1.0e-8)
    return weights


def _objective_weight_stats(weights: Any, *, torch: Any, extra: dict[str, Any]) -> dict[str, Any]:
    stats = {
        **extra,
        "shape": [int(value) for value in weights.shape],
    }
    if weights.ndim == 4 and int(weights.shape[-1]) == int(weights.shape[-2]):
        diag = weights.diagonal(dim1=-2, dim2=-1)
        eigvals = torch.linalg.eigvalsh(weights).reshape(-1, int(weights.shape[-1]))
        offdiag = weights - torch.diag_embed(diag)
        stats.update(
            {
                "kind": "full_group_metric",
                "diag_min": float(diag.min().item()),
                "diag_max": float(diag.max().item()),
                "diag_mean": float(diag.mean().item()),
                "diag_std": float(diag.std(unbiased=False).item()),
                "eig_min": float(eigvals.min().item()),
                "eig_max": float(eigvals.max().item()),
                "eig_mean": float(eigvals.mean().item()),
                "offdiag_abs_mean": float(offdiag.abs().mean().item()),
                "trace_mean": float(diag.sum(dim=-1).mean().item()),
            }
        )
        return stats
    flat = weights.reshape(-1)
    stats.update(
        {
            "kind": "diag",
            "min": float(flat.min().item()),
            "max": float(flat.max().item()),
            "mean": float(flat.mean().item()),
            "std": float(flat.std(unbiased=False).item()),
        }
    )
    return stats


def _build_row_weights(
    *,
    mode: str,
    vocab_size: int,
    tokenizer: Any,
    processor: Any,
    prompt_file: Any,
    meta_file: Any,
    text_file: Any,
    text_key: str,
    text_limit: int | None,
    text_add_special_tokens: bool,
    smoothing: float,
    power: float,
    clip: float,
    torch: Any,
) -> tuple[Any, dict[str, Any] | None]:
    resolved = (mode or "none").strip().lower()
    if resolved in {"", "none", "off", "false"}:
        return None, None
    if tokenizer is None:
        raise RuntimeError("row_weighting requires tokenizer in runtime state")

    from pipeline.evaluation.distribution_proxy import (
        load_distribution_prompt_records,
        resolve_distribution_proxy_config,
    )

    profile_aliases = {
        "dist_proxy_prompt_freq": "light",
        "dist_proxy_freq": "light",
        "dist_proxy_light": "light",
        "dist_proxy_standard": "standard",
        "dist_proxy_fast": "fast",
        "dist_proxy_ultrafast": "ultrafast",
    }
    text_aliases = {
        "jsonl_text",
        "calibration_text",
        "calibration_merged",
        "calibration_merged_text",
    }
    if text_file is None and resolved in {"calibration_merged", "calibration_merged_text"}:
        text_file = "/workspace/logs/calibration-data/merged_dedup_atomic.jsonl"

    if text_file is not None or resolved in text_aliases:
        text_path = Path(str(text_file)).expanduser() if text_file is not None else None
        if text_path is None:
            raise ValueError(
                f"row_weighting={mode!r} requires row_weight_text_file unless using calibration_merged"
            )
        if not text_path.is_absolute():
            text_path = Path.cwd() / text_path
        counts, snapshot = _count_jsonl_text_tokens(
            text_path=text_path,
            text_key=text_key,
            limit=text_limit,
            add_special_tokens=text_add_special_tokens,
            vocab_size=vocab_size,
            tokenizer=tokenizer,
            smoothing=smoothing,
            torch=torch,
        )
        source = "jsonl_text"
        profile_name = None
        prompt_tokens = int(snapshot["text_tokens"])
        in_vocab_tokens = int(snapshot["in_vocab_tokens"])
    elif prompt_file is not None:
        data_cfg = {"prompt_file": str(prompt_file)}
        if meta_file is not None:
            data_cfg["meta_file"] = str(meta_file)
        source = "prompt_file"
        profile_name = None
    elif resolved in profile_aliases:
        profile_name = profile_aliases[resolved]
        proxy_cfg = resolve_distribution_proxy_config({"profile": profile_name})
        data_cfg = dict(proxy_cfg["data"])
        source = f"dist_proxy:{profile_name}"
    else:
        expected = ", ".join(sorted(["none", *profile_aliases, *text_aliases, "prompt_file", "jsonl_text"]))
        raise ValueError(f"Unknown row_weighting={mode!r}; expected {expected}")

    if text_file is None and resolved not in text_aliases:
        records, snapshot = load_distribution_prompt_records(
            data_cfg=data_cfg,
            tokenizer=tokenizer,
            processor=processor,
            seed=0,
        )
        smoothing = max(0.0, float(smoothing))
        counts = torch.full((int(vocab_size),), smoothing, dtype=torch.float32)
        prompt_tokens = 0
        in_vocab_tokens = 0
        for record in records:
            for token_id in record["input_ids"]:
                prompt_tokens += 1
                token_id = int(token_id)
                if 0 <= token_id < int(vocab_size):
                    counts[token_id] += 1.0
                    in_vocab_tokens += 1

    weights = counts.clamp_min(1.0e-8)
    if power != 1.0:
        weights = weights.pow(float(power))
    weights = weights / weights.mean().clamp_min(1.0e-8)
    if clip > 0:
        weights = weights.clamp(min=1.0 / float(clip), max=float(clip))
        weights = weights / weights.mean().clamp_min(1.0e-8)

    touched = counts > smoothing
    stats = {
        "mode": resolved,
        "source": source,
        "profile": profile_name,
        "prompt_file": snapshot.get("prompt_file"),
        "text_file": snapshot.get("text_file"),
        "text_key": snapshot.get("text_key"),
        "text_add_special_tokens": snapshot.get("text_add_special_tokens"),
        "n_prompts": int(snapshot.get("n_prompts", 0)),
        "n_text_records": int(snapshot.get("n_text_records", 0)),
        "prompt_tokens": int(prompt_tokens),
        "text_tokens": int(snapshot.get("text_tokens", 0)),
        "in_vocab_tokens": int(in_vocab_tokens),
        "touched_vocab": int(touched.sum().item()),
        "touched_vocab_fraction": float(touched.float().mean().item()),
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
    return weights.contiguous(), stats


def _count_jsonl_text_tokens(
    *,
    text_path: Path,
    text_key: str,
    limit: int | None,
    add_special_tokens: bool,
    vocab_size: int,
    tokenizer: Any,
    smoothing: float,
    torch: Any,
) -> tuple[Any, dict[str, Any]]:
    if not text_path.exists():
        raise FileNotFoundError(f"row_weight_text_file does not exist: {text_path}")

    smoothing = max(0.0, float(smoothing))
    counts = torch.full((int(vocab_size),), smoothing, dtype=torch.float32)
    n_records = 0
    text_tokens = 0
    in_vocab_tokens = 0
    with text_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"{text_path}:{line_number} is not a JSON object.")
            text = payload.get(text_key)
            if not isinstance(text, str) or not text:
                raise ValueError(f"{text_path}:{line_number} missing non-empty text key {text_key!r}.")
            input_ids = _tokenize_raw_text(
                tokenizer=tokenizer,
                text=text,
                add_special_tokens=add_special_tokens,
            )
            n_records += 1
            for token_id in input_ids:
                text_tokens += 1
                token_id = int(token_id)
                if 0 <= token_id < int(vocab_size):
                    counts[token_id] += 1.0
                    in_vocab_tokens += 1
            if limit is not None and n_records >= int(limit):
                break

    if n_records <= 0:
        raise ValueError(f"row_weight_text_file has no usable records: {text_path}")

    snapshot = {
        "text_file": str(text_path),
        "text_key": text_key,
        "text_add_special_tokens": bool(add_special_tokens),
        "n_text_records": int(n_records),
        "text_tokens": int(text_tokens),
        "in_vocab_tokens": int(in_vocab_tokens),
        "limit": int(limit) if limit is not None else None,
    }
    return counts, snapshot


def _tokenize_raw_text(*, tokenizer: Any, text: str, add_special_tokens: bool) -> list[int]:
    if hasattr(tokenizer, "encode"):
        encoded = tokenizer.encode(text, add_special_tokens=bool(add_special_tokens))
    else:
        encoded = tokenizer(text, add_special_tokens=bool(add_special_tokens))
        encoded = encoded["input_ids"] if isinstance(encoded, dict) else encoded
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        if len(encoded) != 1:
            raise ValueError("Raw text tokenizer returned multiple sequences.")
        encoded = encoded[0]
    if not isinstance(encoded, list) or not all(isinstance(item, int) for item in encoded):
        raise ValueError("Raw text tokenizer did not return list[int] input_ids.")
    return list(encoded)


def _storage_metrics(storage: dict[str, int], original_bytes: int) -> dict[str, Any]:
    total = int(storage["total"])
    return {
        "bytes": {key: int(value) for key, value in storage.items()},
        "total_bytes": total,
        "total_mib": total / 1024**2,
        "compression_ratio_vs_original_dtype": original_bytes / max(total, 1),
    }
