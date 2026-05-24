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
    embed_scale_override = config.get("embed_scale")
    embed_scale = float(embed_scale_override) if embed_scale_override is not None else None
    tie_lm_head_module = config.get("tie_lm_head_module")
    pv_tune = _config_bool(config, "pv_tune", False)
    pv_tune_steps = int(config.get("pv_tune_steps", 0))
    pv_tune_lr = float(config.get("pv_tune_lr", 1.0e-4))
    pv_tune_l2 = float(config.get("pv_tune_l2", 1.0e-4))
    pv_tune_tau = float(config.get("pv_tune_tau", 1.0))
    pv_tune_profile = str(config.get("pv_tune_profile", "light"))
    pv_tune_prompt_file = config.get("pv_tune_prompt_file")
    pv_tune_text_file = config.get("pv_tune_text_file")
    pv_tune_text_key = str(config.get("pv_tune_text_key", "text"))
    pv_tune_input_ids_key = str(config.get("pv_tune_input_ids_key", "input_ids"))
    pv_tune_max_records = int(config.get("pv_tune_max_records", 256))
    pv_tune_max_batches = int(config.get("pv_tune_max_batches", 16))
    pv_tune_seq_len = int(config.get("pv_tune_seq_len", 512))
    pv_tune_batch_size = int(config.get("pv_tune_batch_size", 1))
    pv_tune_eval_batches = int(config.get("pv_tune_eval_batches", 4))
    pv_tune_heldout_batches = int(config.get("pv_tune_heldout_batches", pv_tune_eval_batches))
    pv_tune_log_every = int(config.get("pv_tune_log_every", 10))
    pv_tune_text_add_special_tokens = _config_bool(config, "pv_tune_text_add_special_tokens", False)
    pv_tune_eval_storage_dtypes = str(config.get("pv_tune_eval_storage_dtypes", "bfloat16,float16"))
    pv_tune_final_codebook_dtype = str(config.get("pv_tune_final_codebook_dtype", "compute_dtype"))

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
    if objective_weighting.strip().lower() in {
        "tied_embed_mix",
        "tied_embedding_mix",
        "tied_embed_empirical_mix",
        "tied_embedding_empirical_mix",
    }:
        objective_weights, objective_weight_stats = _build_tied_embedding_objective_weights(
            model=model,
            embedding=original_embedding,
            lm_head_name=str(config.get("metric_lm_head_module", tie_lm_head_module or "lm_head")),
            num_groups=num_groups,
            group_size=group_size,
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
            input_weight=float(config.get("tied_input_metric_weight", 1.0)),
            head_weight=float(config.get("tied_head_metric_weight", 1.0)),
            clip=objective_weight_clip,
            power=objective_weight_power,
            metric_shrinkage=objective_metric_shrinkage,
            metric_eig_floor=objective_metric_eig_floor,
            metric_eig_ceil=objective_metric_eig_ceil,
            metric_identity_mix=objective_metric_identity_mix,
            torch=torch,
        )
    else:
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
        f"materialize={materialize_for_eval} pv_tune={pv_tune}"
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
        embed_scale=embed_scale,
    )
    compressed = compressed.to(original_device)
    if not isinstance(compressed, CleanAQLMPLEEmbedding):
        raise AssertionError("internal error: compressed PLE has unexpected type")

    pv_tune_stats = None
    if pv_tune:
        pv_tune_stats = _pv_tune_clean_aqlm_codebooks(
            model=model,
            owner=owner,
            attr=attr,
            original_embedding=original_embedding,
            compressed=compressed,
            tokenizer=context.state.get("tokenizer"),
            processor=context.state.get("processor"),
            device=torch.device(str(device_name)),
            prompt_file=pv_tune_prompt_file,
            text_file=pv_tune_text_file,
            profile=pv_tune_profile,
            text_key=pv_tune_text_key,
            input_ids_key=pv_tune_input_ids_key,
            max_records=pv_tune_max_records,
            max_batches=pv_tune_max_batches,
            heldout_batches=pv_tune_heldout_batches,
            seq_len=pv_tune_seq_len,
            batch_size=pv_tune_batch_size,
            steps=pv_tune_steps,
            lr=pv_tune_lr,
            l2=pv_tune_l2,
            tau=pv_tune_tau,
            eval_batches=pv_tune_eval_batches,
            log_every=pv_tune_log_every,
            text_add_special_tokens=pv_tune_text_add_special_tokens,
            eval_storage_dtypes=pv_tune_eval_storage_dtypes,
            final_codebook_dtype=pv_tune_final_codebook_dtype,
            torch=torch,
        )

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
    if tie_lm_head_module is not None:
        if not materialize_for_eval or not hasattr(eval_embedding, "weight"):
            raise ValueError(
                "ple_aqlm_coding tie_lm_head_module currently requires "
                "materialize_for_eval=true so the tied head can share a dense weight."
            )
        _tie_lm_head_to_embedding(
            model=model,
            lm_head_name=str(tie_lm_head_module),
            embedding=eval_embedding,
            torch=torch,
        )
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
        "embed_scale": float(compressed.embed_scale),
        "tie_lm_head_module": str(tie_lm_head_module) if tie_lm_head_module is not None else None,
        "pv_tune": pv_tune,
        "pv_tune_steps": pv_tune_steps,
        "pv_tune_lr": pv_tune_lr,
        "pv_tune_l2": pv_tune_l2,
        "pv_tune_tau": pv_tune_tau,
        "pv_tune_profile": pv_tune_profile,
        "pv_tune_text_file": str(pv_tune_text_file) if pv_tune_text_file is not None else None,
        "pv_tune_prompt_file": str(pv_tune_prompt_file) if pv_tune_prompt_file is not None else None,
        "pv_tune_max_records": pv_tune_max_records,
        "pv_tune_max_batches": pv_tune_max_batches,
        "pv_tune_heldout_batches": pv_tune_heldout_batches,
        "pv_tune_seq_len": pv_tune_seq_len,
        "pv_tune_batch_size": pv_tune_batch_size,
        "pv_tune_eval_batches": pv_tune_eval_batches,
        "pv_tune_eval_storage_dtypes": pv_tune_eval_storage_dtypes,
        "pv_tune_final_codebook_dtype": pv_tune_final_codebook_dtype,
        "pv_tune_stats": pv_tune_stats,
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


def _pv_tune_clean_aqlm_codebooks(
    *,
    model: Any,
    owner: Any,
    attr: str,
    original_embedding: Any,
    compressed: Any,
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
    heldout_batches: int,
    seq_len: int,
    batch_size: int,
    steps: int,
    lr: float,
    l2: float,
    tau: float,
    eval_batches: int,
    log_every: int,
    text_add_special_tokens: bool,
    eval_storage_dtypes: str,
    final_codebook_dtype: str,
    torch: Any,
) -> dict[str, Any]:
    if int(steps) <= 0:
        return {"enabled": True, "skipped": True, "reason": "pv_tune_steps <= 0"}
    if tokenizer is None:
        tokenizer = getattr(processor, "tokenizer", None) if processor is not None else None
    if tokenizer is None:
        raise RuntimeError("PV tuning requires tokenizer or processor.tokenizer in runtime state")

    from pipeline.steps.ple_sparse_coding import _iter_objective_token_batches, _load_objective_token_ids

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
    requested_train_batches = max(0, int(max_batches))
    requested_heldout_batches = max(0, int(heldout_batches))
    requested_total_batches = requested_train_batches + requested_heldout_batches
    batches = list(
        _iter_objective_token_batches(
            token_ids,
            seq_len=int(seq_len),
            batch_size=int(batch_size),
            torch=torch,
        )
    )
    if requested_total_batches > 0:
        batches = batches[:requested_total_batches]
    if not batches:
        raise RuntimeError("PV tuning token source produced no full token batches")
    if requested_train_batches > 0:
        train_batches = batches[:requested_train_batches]
        heldout_eval_source = batches[requested_train_batches:]
    else:
        train_batches = batches
        heldout_eval_source = []
    if not train_batches:
        raise RuntimeError("PV tuning has no train batches after split")
    if not heldout_eval_source:
        heldout_eval_source = train_batches[: max(1, min(int(eval_batches), len(train_batches)))]
    eval_count = max(1, min(int(eval_batches), len(train_batches)))
    train_eval_batches = train_batches[:eval_count]
    heldout_eval_batches = heldout_eval_source[: max(1, min(int(eval_batches), len(heldout_eval_source)))]

    device = torch.device(str(device))
    old_use_cache = getattr(model.config, "use_cache", None) if hasattr(model, "config") else None
    was_training = bool(model.training)
    init_buffer = compressed.codebooks.detach().to(device=device, dtype=torch.float32).clone()
    param = torch.nn.Parameter(init_buffer.clone(), requires_grad=True)
    trainable_params = int(param.numel())
    restore_dtype = _resolve_pv_codebook_dtype(
        final_codebook_dtype,
        compute_dtype=compressed.compute_dtype,
        torch=torch,
    )

    log.info(
        "PV tuning clean AQLM PLE codebooks: "
        f"steps={int(steps)} lr={float(lr)} l2={float(l2)} tau={float(tau)} "
        f"train_batches={len(train_batches)} heldout_batches={len(heldout_eval_source)} "
        f"seq_len={int(seq_len)} batch_size={int(batch_size)} "
        f"trainable_params={trainable_params} final_dtype={restore_dtype}"
    )

    for model_param in model.parameters():
        model_param.requires_grad_(False)

    compressed._buffers.pop("codebooks", None)
    compressed.register_parameter("codebooks", param)
    compressed.to(device)
    optimizer = torch.optim.Adam([compressed.codebooks], lr=float(lr))
    history: list[dict[str, float | int]] = []

    try:
        if hasattr(model, "config"):
            model.config.use_cache = False
        model.eval()
        setattr(owner, attr, compressed)
        initial_train_eval = _pv_eval_clean_aqlm_kl(
            model=model,
            owner=owner,
            attr=attr,
            original_embedding=original_embedding,
            compressed=compressed,
            batches=train_eval_batches,
            device=device,
            tau=float(tau),
            torch=torch,
        )
        initial_heldout_eval = _pv_eval_clean_aqlm_kl(
            model=model,
            owner=owner,
            attr=attr,
            original_embedding=original_embedding,
            compressed=compressed,
            batches=heldout_eval_batches,
            device=device,
            tau=float(tau),
            torch=torch,
        )
        log.info(
            "PV tuning initial eval: "
            f"train_kl={initial_train_eval['kl_mean']:.6f}/{initial_train_eval['kl_p95']:.6f} "
            f"heldout_kl={initial_heldout_eval['kl_mean']:.6f}/{initial_heldout_eval['kl_p95']:.6f}"
        )

        for step_idx in range(1, int(steps) + 1):
            batch_cpu = train_batches[(step_idx - 1) % len(train_batches)]
            input_ids = batch_cpu.to(device=device)
            attention_mask = torch.ones_like(input_ids, device=device)
            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                setattr(owner, attr, original_embedding)
                teacher_logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                ).logits[:, :-1, :].detach()

            setattr(owner, attr, compressed)
            student_logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).logits[:, :-1, :]
            kl = _shifted_teacher_kl(
                teacher_logits=teacher_logits,
                student_logits=student_logits,
                tau=float(tau),
                torch=torch,
            )
            reg_sum = (compressed.codebooks - init_buffer).float().square().sum()
            loss = kl + float(l2) * reg_sum
            loss.backward()
            grad = compressed.codebooks.grad
            grad_norm = float(grad.detach().float().norm().item()) if grad is not None else 0.0
            optimizer.step()

            should_log = (
                step_idx == 1
                or step_idx == int(steps)
                or (int(log_every) > 0 and step_idx % int(log_every) == 0)
            )
            if should_log:
                with torch.no_grad():
                    delta = (compressed.codebooks.detach() - init_buffer).float()
                    row = {
                        "step": int(step_idx),
                        "train_kl": float(kl.detach().item()),
                        "reg_sum": float(reg_sum.detach().item()),
                        "loss": float(loss.detach().item()),
                        "grad_norm": grad_norm,
                        "codebook_delta_rms": float(delta.square().mean().sqrt().item()),
                        "codebook_delta_max": float(delta.abs().max().item()),
                    }
                history.append(row)
                log.info(
                    "PV tuning step "
                    f"{step_idx}/{int(steps)}: kl={row['train_kl']:.6f} "
                    f"reg={row['reg_sum']:.6e} loss={row['loss']:.6f} "
                    f"delta_rms={row['codebook_delta_rms']:.6e} grad_norm={grad_norm:.6e}"
                )
            del input_ids, attention_mask, teacher_logits, student_logits, kl, reg_sum, loss
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        final_train_eval = _pv_eval_clean_aqlm_kl(
            model=model,
            owner=owner,
            attr=attr,
            original_embedding=original_embedding,
            compressed=compressed,
            batches=train_eval_batches,
            device=device,
            tau=float(tau),
            torch=torch,
        )
        final_heldout_eval = _pv_eval_clean_aqlm_kl(
            model=model,
            owner=owner,
            attr=attr,
            original_embedding=original_embedding,
            compressed=compressed,
            batches=heldout_eval_batches,
            device=device,
            tau=float(tau),
            torch=torch,
        )
        with torch.no_grad():
            final_delta = (compressed.codebooks.detach() - init_buffer).float()
            codebook_delta_rms = float(final_delta.square().mean().sqrt().item())
            codebook_delta_max = float(final_delta.abs().max().item())
            codebook_l2_sum = float(final_delta.square().sum().item())
            dtype_survival = _pv_codebook_delta_survival(
                tuned=compressed.codebooks.detach(),
                init=init_buffer,
                dtype_names=eval_storage_dtypes,
                compute_dtype=compressed.compute_dtype,
                torch=torch,
            )
        storage_dtype_evals = _pv_eval_storage_dtype_copies(
            model=model,
            owner=owner,
            attr=attr,
            original_embedding=original_embedding,
            compressed=compressed,
            tuned_codebooks=compressed.codebooks.detach(),
            dtype_names=eval_storage_dtypes,
            batches=heldout_eval_batches,
            device=device,
            tau=float(tau),
            torch=torch,
        )
        log.info(
            "PV tuning final eval: "
            f"train_kl={final_train_eval['kl_mean']:.6f}/{final_train_eval['kl_p95']:.6f} "
            f"heldout_kl={final_heldout_eval['kl_mean']:.6f}/{final_heldout_eval['kl_p95']:.6f} "
            f"delta_rms={codebook_delta_rms:.6e}"
        )
        return {
            "enabled": True,
            "skipped": False,
            "source": source_snapshot,
            "batches": int(len(batches)),
            "train_batches": int(len(train_batches)),
            "heldout_batches": int(len(heldout_eval_source)),
            "steps": int(steps),
            "lr": float(lr),
            "l2": float(l2),
            "tau": float(tau),
            "final_codebook_dtype": str(restore_dtype),
            "trainable_params": trainable_params,
            "initial_train_eval": initial_train_eval,
            "initial_heldout_eval": initial_heldout_eval,
            "final_train_eval_live": final_train_eval,
            "final_heldout_eval_live": final_heldout_eval,
            "storage_dtype_evals": storage_dtype_evals,
            "dtype_survival": dtype_survival,
            "history": history,
            "codebook_delta_rms": codebook_delta_rms,
            "codebook_delta_max": codebook_delta_max,
            "codebook_l2_sum": codebook_l2_sum,
        }
    finally:
        current_codebooks = getattr(compressed, "codebooks", None)
        if current_codebooks is not None:
            restored = current_codebooks.detach().to(dtype=restore_dtype).contiguous()
            compressed._parameters.pop("codebooks", None)
            compressed._buffers.pop("codebooks", None)
            compressed.register_buffer("codebooks", restored, persistent=True)
        compressed.to(device)
        setattr(owner, attr, original_embedding)
        if hasattr(model, "config"):
            model.config.use_cache = old_use_cache
        if was_training:
            model.train()


def _pv_eval_storage_dtype_copies(
    *,
    model: Any,
    owner: Any,
    attr: str,
    original_embedding: Any,
    compressed: Any,
    tuned_codebooks: Any,
    dtype_names: str,
    batches: list[Any],
    device: Any,
    tau: float,
    torch: Any,
) -> dict[str, Any]:
    original_codebooks = getattr(compressed, "codebooks")
    out: dict[str, Any] = {}
    for dtype_name in _pv_dtype_names(dtype_names):
        dtype = _resolve_pv_codebook_dtype(dtype_name, compute_dtype=compressed.compute_dtype, torch=torch)
        key = str(dtype).removeprefix("torch.")
        compressed._parameters.pop("codebooks", None)
        compressed._buffers.pop("codebooks", None)
        compressed.register_buffer(
            "codebooks",
            tuned_codebooks.detach().to(device=device, dtype=dtype).contiguous(),
            persistent=True,
        )
        try:
            out[key] = _pv_eval_clean_aqlm_kl(
                model=model,
                owner=owner,
                attr=attr,
                original_embedding=original_embedding,
                compressed=compressed,
                batches=batches,
                device=device,
                tau=float(tau),
                torch=torch,
            )
        finally:
            compressed._buffers.pop("codebooks", None)
            compressed.register_parameter("codebooks", original_codebooks)
    setattr(owner, attr, compressed)
    return out


def _pv_codebook_delta_survival(
    *,
    tuned: Any,
    init: Any,
    dtype_names: str,
    compute_dtype: Any,
    torch: Any,
) -> dict[str, Any]:
    delta = tuned.detach().float() - init.detach().float()
    denom = delta.norm().clamp_min(1.0e-12)
    out: dict[str, Any] = {
        "float32_live": {
            "survival_norm": 1.0,
            "changed_frac": float((delta != 0).float().mean().item()),
            "delta_rms": float(delta.square().mean().sqrt().item()),
            "delta_max": float(delta.abs().max().item()),
        }
    }
    for dtype_name in _pv_dtype_names(dtype_names):
        dtype = _resolve_pv_codebook_dtype(dtype_name, compute_dtype=compute_dtype, torch=torch)
        key = str(dtype).removeprefix("torch.")
        tuned_q = tuned.detach().to(dtype=dtype)
        init_q = init.detach().to(dtype=dtype)
        delta_q = tuned_q.float() - init_q.float()
        out[key] = {
            "survival_norm": float((delta_q.norm() / denom).item()),
            "changed_frac": float((tuned_q != init_q).float().mean().item()),
            "delta_rms": float(delta_q.square().mean().sqrt().item()),
            "delta_max": float(delta_q.abs().max().item()),
        }
    return out


def _pv_dtype_names(value: str) -> list[str]:
    names = [part.strip() for part in str(value or "").split(",") if part.strip()]
    return names or ["bfloat16", "float16"]


def _resolve_pv_codebook_dtype(value: Any, *, compute_dtype: Any, torch: Any) -> Any:
    normalized = str(value or "compute_dtype").strip().lower().removeprefix("torch.")
    if normalized in {"", "default", "compute", "compute_dtype"}:
        return compute_dtype
    aliases = {
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
        "fp16": "float16",
        "float16": "float16",
        "half": "float16",
        "fp32": "float32",
        "float32": "float32",
    }
    attr = aliases.get(normalized, normalized)
    dtype = getattr(torch, attr, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unknown PV codebook dtype: {value!r}")
    return dtype


def _pv_eval_clean_aqlm_kl(
    *,
    model: Any,
    owner: Any,
    attr: str,
    original_embedding: Any,
    compressed: Any,
    batches: list[Any],
    device: Any,
    tau: float,
    torch: Any,
) -> dict[str, float | int]:
    values = []
    with torch.no_grad():
        for batch_cpu in batches:
            input_ids = batch_cpu.to(device=device)
            attention_mask = torch.ones_like(input_ids, device=device)
            setattr(owner, attr, original_embedding)
            teacher_logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).logits[:, :-1, :].detach()
            setattr(owner, attr, compressed)
            student_logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).logits[:, :-1, :].detach()
            kl = _shifted_teacher_kl_per_position(
                teacher_logits=teacher_logits,
                student_logits=student_logits,
                tau=float(tau),
                torch=torch,
            )
            values.append(kl.detach().cpu())
    if not values:
        raise RuntimeError("PV tuning eval received no batches")
    all_values = torch.cat([value.reshape(-1).float() for value in values], dim=0)
    return {
        "kl_mean": float(all_values.mean().item()),
        "kl_p50": float(all_values.quantile(0.50).item()),
        "kl_p95": float(all_values.quantile(0.95).item()),
        "positions": int(all_values.numel()),
    }


def _shifted_teacher_kl(
    *,
    teacher_logits: Any,
    student_logits: Any,
    tau: float,
    torch: Any,
) -> Any:
    return _shifted_teacher_kl_per_position(
        teacher_logits=teacher_logits,
        student_logits=student_logits,
        tau=tau,
        torch=torch,
    ).mean()


def _shifted_teacher_kl_per_position(
    *,
    teacher_logits: Any,
    student_logits: Any,
    tau: float,
    torch: Any,
) -> Any:
    temp = max(float(tau), 1.0e-6)
    teacher_logp = torch.nn.functional.log_softmax(teacher_logits.float() / temp, dim=-1)
    student_logp = torch.nn.functional.log_softmax(student_logits.float() / temp, dim=-1)
    teacher_prob = teacher_logp.exp()
    return (teacher_prob * (teacher_logp - student_logp)).sum(dim=-1) * (temp * temp)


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


def _tie_lm_head_to_embedding(
    *,
    model: Any,
    lm_head_name: str,
    embedding: Any,
    torch: Any,
) -> None:
    owner, attr = _resolve_module_attr(model, lm_head_name)
    lm_head = getattr(owner, attr)
    weight = getattr(embedding, "weight", None)
    if not isinstance(weight, torch.nn.Parameter):
        raise TypeError("tied AQLM embedding materialization must expose an nn.Parameter weight")
    if not isinstance(lm_head, torch.nn.Linear):
        raise TypeError(f"{lm_head_name} must be torch.nn.Linear for tied AQLM materialization")
    if tuple(lm_head.weight.shape) != tuple(weight.shape):
        raise ValueError(
            f"{lm_head_name} shape mismatch for tied AQLM materialization: "
            f"{tuple(lm_head.weight.shape)} vs {tuple(weight.shape)}"
        )
    lm_head.weight = weight


def _build_tied_embedding_objective_weights(
    *,
    model: Any,
    embedding: Any,
    lm_head_name: str,
    num_groups: int,
    group_size: int,
    tokenizer: Any,
    processor: Any,
    device: str,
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
    input_weight: float,
    head_weight: float,
    clip: float,
    power: float,
    metric_shrinkage: float,
    metric_eig_floor: float,
    metric_eig_ceil: float,
    metric_identity_mix: float,
    torch: Any,
) -> tuple[Any, dict[str, Any]]:
    if tokenizer is None:
        tokenizer = getattr(processor, "tokenizer", None) if processor is not None else None
    if tokenizer is None:
        raise RuntimeError("tied embedding objective weights require tokenizer or processor.tokenizer")
    if float(input_weight) < 0 or float(head_weight) < 0:
        raise ValueError("tied metric weights must be non-negative")
    if float(input_weight) == 0.0 and float(head_weight) == 0.0:
        raise ValueError("at least one tied metric weight must be positive")

    from pipeline.steps.ple_sparse_coding import (
        _iter_objective_token_batches,
        _load_objective_token_ids,
        _normalize_objective_metric_or_weights,
        _objective_weight_stats,
    )

    lm_head = _resolve_named_module(model, lm_head_name)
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
    if int(max_batches) > 0:
        batches = batches[: int(max_batches)]
    if not batches:
        raise RuntimeError("tied embedding objective built no token batches")

    device_obj = torch.device(str(device))
    subdim = int(group_size)
    groups = int(num_groups)
    expected_dim = groups * subdim
    input_metric = torch.zeros(groups, subdim, subdim, dtype=torch.float64)
    head_metric = torch.zeros(groups, subdim, subdim, dtype=torch.float64)
    input_token_count = 0
    head_token_count = 0
    loss_sum = 0.0
    loss_count = 0
    capture: dict[str, Any] = {}

    def _embedding_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
        if not isinstance(output, torch.Tensor):
            return output
        detached = output.detach().requires_grad_(True)
        detached.retain_grad()
        capture["embedding_output"] = detached
        return detached

    def _head_pre_hook(_module: Any, inputs: tuple[Any, ...]) -> None:
        nonlocal head_token_count
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            return
        x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).to(torch.float32)
        if int(x.shape[-1]) != expected_dim:
            raise RuntimeError(
                f"lm_head input dimension {int(x.shape[-1])} does not match tied embedding dim {expected_dim}"
            )
        blocks = x.reshape(-1, groups, subdim)
        head_metric.add_(torch.einsum("ngd,nge->gde", blocks, blocks).double().cpu())
        head_token_count += int(blocks.shape[0])

    embed_handle = embedding.register_forward_hook(_embedding_hook)
    head_handle = lm_head.register_forward_pre_hook(_head_pre_hook)
    old_use_cache = getattr(model.config, "use_cache", None) if hasattr(model, "config") else None
    was_training = bool(model.training)
    old_requires_grad = [param.requires_grad for param in model.parameters()]
    try:
        if hasattr(model, "config"):
            model.config.use_cache = False
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        for batch_idx, input_ids in enumerate(batches, start=1):
            capture.clear()
            input_ids = input_ids.to(device_obj)
            model.zero_grad(set_to_none=True)
            outputs = model(input_ids=input_ids, labels=input_ids)
            loss = getattr(outputs, "loss", None)
            if loss is None:
                logits = outputs.logits[:, :-1, :].contiguous()
                labels = input_ids[:, 1:].contiguous()
                loss = torch.nn.functional.cross_entropy(
                    logits.view(-1, logits.shape[-1]).float(),
                    labels.reshape(-1),
                )
            loss.backward()
            out = capture.get("embedding_output")
            grad = getattr(out, "grad", None)
            if not isinstance(grad, torch.Tensor):
                raise RuntimeError("input embedding output gradient was not captured for tied objective")
            grad_flat = grad.detach().reshape(-1, grad.shape[-1]).to(torch.float32)
            if int(grad_flat.shape[-1]) != expected_dim:
                raise RuntimeError(
                    f"embedding gradient dimension {int(grad_flat.shape[-1])} "
                    f"does not match tied embedding dim {expected_dim}"
                )
            grad_blocks = grad_flat.reshape(-1, groups, subdim)
            input_metric.add_(torch.einsum("ngd,nge->gde", grad_blocks, grad_blocks).double().cpu())
            input_token_count += int(grad_blocks.shape[0])
            loss_sum += float(loss.detach().float().item())
            loss_count += 1
            if batch_idx == 1 or batch_idx == len(batches) or batch_idx % 4 == 0:
                log.info(
                    "tied embedding metric collect: "
                    f"batch={batch_idx}/{len(batches)} loss={float(loss.detach().float().item()):.5f}"
                )
            del outputs, loss, input_ids, grad_flat, grad_blocks
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        embed_handle.remove()
        head_handle.remove()
        for param, requires_grad in zip(model.parameters(), old_requires_grad, strict=False):
            param.requires_grad_(requires_grad)
        if hasattr(model, "config"):
            model.config.use_cache = old_use_cache
        if was_training:
            model.train()

    input_raw = (input_metric / max(input_token_count, 1)).float()
    head_raw = (head_metric / max(head_token_count, 1)).float()
    input_norm = _trace_normalize_metric(input_raw, torch=torch)
    head_norm = _trace_normalize_metric(head_raw, torch=torch)
    mixed = (
        float(input_weight) * input_norm
        + float(head_weight) * head_norm
    ) / (float(input_weight) + float(head_weight))
    mixed = _normalize_objective_metric_or_weights(
        mixed.view(1, groups, subdim, subdim),
        clip=clip,
        power=power,
        metric_shrinkage=metric_shrinkage,
        metric_eig_floor=metric_eig_floor,
        metric_eig_ceil=metric_eig_ceil,
        metric_identity_mix=metric_identity_mix,
        torch=torch,
    )
    stats = _objective_weight_stats(
        mixed,
        torch=torch,
        extra={
            "source": source_snapshot.get("source"),
            "prompt_file": source_snapshot.get("prompt_file"),
            "text_file": source_snapshot.get("text_file"),
            "profile": source_snapshot.get("profile"),
            "records": int(source_snapshot.get("records", 0)),
            "source_tokens": int(source_snapshot.get("tokens", 0)),
            "batches": int(len(batches)),
            "seq_len": int(seq_len),
            "batch_size": int(batch_size),
            "input_weight": float(input_weight),
            "head_weight": float(head_weight),
            "input_tokens": int(input_token_count),
            "head_tokens": int(head_token_count),
            "mean_loss": float(loss_sum / max(loss_count, 1)),
            "input_raw_trace_mean": float(input_raw.diagonal(dim1=-2, dim2=-1).sum(-1).mean().item()),
            "head_raw_trace_mean": float(head_raw.diagonal(dim1=-2, dim2=-1).sum(-1).mean().item()),
        },
    )
    return mixed.contiguous(), stats


def _resolve_named_module(root: Any, qualified_name: str) -> Any:
    owner, attr = _resolve_module_attr(root, qualified_name)
    return getattr(owner, attr)


def _trace_normalize_metric(metric: Any, *, torch: Any) -> Any:
    metric = 0.5 * (metric.float() + metric.float().transpose(-1, -2))
    dim = int(metric.shape[-1])
    trace = metric.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    eye = torch.eye(dim, dtype=metric.dtype, device=metric.device).view(1, dim, dim)
    safe = metric * (float(dim) / trace.clamp_min(1.0e-30))
    return torch.where(torch.isfinite(safe), safe, eye.expand_as(metric)).contiguous()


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
