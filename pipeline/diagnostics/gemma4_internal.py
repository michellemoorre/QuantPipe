from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import pipeline.logging as log
from pipeline.datasets import load_token_batches
from pipeline.selectors import (
    get_named_module,
    is_excluded_module_name,
    is_included_module_name,
    resolve_excluded_module_names,
    resolve_included_module_names,
)


_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
_SITE_BY_SUFFIX = {
    "self_attn.q_proj": "attn_in",
    "self_attn.k_proj": "attn_in",
    "self_attn.v_proj": "attn_in",
    "self_attn.o_proj": "o_proj_in",
    "mlp.gate_proj": "mlp_in",
    "mlp.up_proj": "mlp_in",
    "mlp.down_proj": "down_proj_in",
}
_CAPTURE_SUFFIX_BY_SITE = {
    "attn_in": "self_attn.q_proj",
    "o_proj_in": "self_attn.o_proj",
    "mlp_in": "mlp.gate_proj",
    "down_proj_in": "mlp.down_proj",
}


def run_gemma4_internal_diagnostics(
    *,
    model: Any,
    tokenizer: Any,
    processor: Any | None,
    config: dict[str, Any],
    device: str,
    seed: int,
    output_dir: Path,
) -> dict[str, Any]:
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    assignment_maps, assignment_meta = _load_assignment_maps(model=model, config=config)
    base_rows = _collect_base_weight_rows(
        model=model,
        config=config,
        assignment_maps=assignment_maps,
    )
    data_sources = list(config.get("data_sources") or [])
    if not data_sources:
        data_sources = [{"name": "default", "kind": "token_batches", "data": dict(config["data"])}]

    tensor_rows_path = output_dir / "tensor_features.jsonl"
    hessian_rows_path = output_dir / "input_site_hessian.jsonl"
    output_curvature_rows_path = output_dir / "output_grad_curvature.jsonl"
    tensor_rows: list[dict[str, Any]] = []
    hessian_rows: list[dict[str, Any]] = []
    output_curvature_rows: list[dict[str, Any]] = []
    data_snapshots: dict[str, Any] = {}

    layer_cfg = config.get("layers")
    requested_layers = [int(item) for item in layer_cfg] if layer_cfg is not None else None
    max_sources = int(config.get("max_sources") or len(data_sources))

    for source_cfg in data_sources[:max_sources]:
        source_name = str(source_cfg.get("name") or source_cfg.get("kind") or "source")
        log.info(f"diagnostic data source: {source_name}")
        batches, snapshot = _load_source_batches(
            source_cfg=source_cfg,
            tokenizer=tokenizer,
            processor=processor,
            seed=seed,
        )
        data_snapshots[source_name] = snapshot
        if not batches:
            raise ValueError(f"Diagnostic data source {source_name!r} produced no batches.")

        damage_by_module, source_hessian_rows, source_output_curvature_rows = _run_layerwise_source_diagnostics(
            model=model,
            config=config,
            batches=batches,
            source_name=source_name,
            device=device,
            requested_layers=requested_layers,
        )
        hessian_rows.extend(source_hessian_rows)
        output_curvature_rows.extend(source_output_curvature_rows)
        for row in base_rows.values():
            merged = dict(row)
            merged["data_source"] = source_name
            merged.update(damage_by_module.get(row["module_name"], {}))
            tensor_rows.append(merged)

    _write_jsonl(tensor_rows_path, tensor_rows)
    _write_jsonl(hessian_rows_path, hessian_rows)
    if output_curvature_rows:
        _write_jsonl(output_curvature_rows_path, output_curvature_rows)
    top_offenders = _build_top_offenders(
        tensor_rows=tensor_rows,
        hessian_rows=hessian_rows,
        output_curvature_rows=output_curvature_rows,
    )
    _write_json(output_dir / "top_offenders.json", top_offenders)
    _write_top_offenders_markdown(output_dir / "top_offenders.md", top_offenders)
    _write_json(
        output_dir / "data_snapshots.json",
        {
            "data_sources": data_snapshots,
            "assignments": assignment_meta,
        },
    )

    return {
        "tensor_features": str(tensor_rows_path),
        "input_site_hessian": str(hessian_rows_path),
        "output_grad_curvature": str(output_curvature_rows_path) if output_curvature_rows else None,
        "top_offenders": str(output_dir / "top_offenders.json"),
        "top_offenders_markdown": str(output_dir / "top_offenders.md"),
        "data_sources": sorted(data_snapshots),
        "metrics": {
            "diagnostic_tensor_rows": float(len(tensor_rows)),
            "diagnostic_hessian_rows": float(len(hessian_rows)),
            "diagnostic_output_curvature_rows": float(len(output_curvature_rows)),
            "diagnostic_data_sources": float(len(data_snapshots)),
        },
    }


def _load_source_batches(
    *,
    source_cfg: dict[str, Any],
    tokenizer: Any,
    processor: Any | None,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    kind = str(source_cfg.get("kind") or "token_batches")
    if kind == "dist_proxy_prompts":
        return _load_dist_proxy_prompt_batches(source_cfg=source_cfg)
    if kind != "token_batches":
        raise ValueError(f"Unsupported diagnostic data source kind: {kind!r}")
    data_cfg = dict(source_cfg.get("data") or {})
    batches, snapshot = load_token_batches(
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        seed=seed,
        processor=processor,
    )
    max_batches = source_cfg.get("max_batches")
    if max_batches is not None:
        max_batches = int(max_batches)
        batches = batches[:max_batches]
        snapshot = {**snapshot, "diagnostic_max_batches": max_batches}
    return batches, snapshot


def _load_dist_proxy_prompt_batches(
    *,
    source_cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch

    prompt_file = Path(
        str(
            source_cfg.get("prompt_file")
            or f"/workspace/misc/gemma4_dist_proxy/{source_cfg.get('prompt_set', 'standard')}.jsonl"
        )
    )
    if not prompt_file.exists():
        raise FileNotFoundError(f"Diagnostic dist-proxy prompt file does not exist: {prompt_file}")
    max_prompts = source_cfg.get("max_prompts")
    max_prompts = int(max_prompts) if max_prompts is not None else None
    batches: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    with prompt_file.open("r", encoding="utf-8") as handle:
        for line_index, line in enumerate(handle):
            if max_prompts is not None and len(batches) >= max_prompts:
                break
            record = json.loads(line)
            input_ids = record.get("input_ids")
            if not input_ids:
                continue
            ids = torch.tensor([int(token) for token in input_ids], dtype=torch.long).unsqueeze(0)
            batches.append(
                {
                    "input_ids": ids,
                    "attention_mask": torch.ones_like(ids),
                }
            )
            rows.append(
                {
                    "line_index": line_index,
                    "id": record.get("id"),
                    "slice": record.get("slice"),
                    "token_count": int(ids.shape[1]),
                }
            )
    return batches, {
        "kind": "dist_proxy_prompts",
        "prompt_file": str(prompt_file),
        "actual_n_samples": len(batches),
        "rows": rows,
    }


def _collect_base_weight_rows(
    *,
    model: Any,
    config: dict[str, Any],
    assignment_maps: dict[str, dict[str, int | None]],
) -> dict[str, dict[str, Any]]:
    include = resolve_included_module_names(config)
    exclude = resolve_excluded_module_names(config, exclude_lm_head_default=True)
    max_stat_values = int(config.get("max_stat_values", 262144))
    rows: dict[str, dict[str, Any]] = {}
    for name, module in model.named_modules():
        if not name:
            continue
        if not is_included_module_name(name, include):
            continue
        if is_excluded_module_name(name, exclude):
            continue
        weight = getattr(module, "weight", None)
        if weight is None:
            continue
        data = getattr(weight, "data", weight)
        if not hasattr(data, "ndim") or int(data.ndim) != 2:
            continue
        row = {
            "module_name": name,
            "tensor_name": f"{name}.weight",
            "class": module.__class__.__name__,
            "module_family": _module_family(name),
            "module_short_name": _module_short_name(name),
            "layer_index": _layer_index(name),
            "attention_type": _attention_type(model=model, module_name=name),
            "shape": [int(dim) for dim in data.shape],
            "num_params": int(data.numel()),
        }
        row.update(_weight_stats(data, max_values=max_stat_values))
        for label, assignments in assignment_maps.items():
            row[f"assigned_bit_{label}"] = assignments.get(name)
        rows[name] = _json_sanitize(row)
    return rows


def _run_layerwise_source_diagnostics(
    *,
    model: Any,
    config: dict[str, Any],
    batches: list[dict[str, Any]],
    source_name: str,
    device: str,
    requested_layers: list[int] | None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    import torch
    from pipeline.quantization.gptq import (
        _capture_decoder_inputs,
        _forward_layer_sample,
        _propagate_layer_samples,
        _resolve_decoder_layers,
        _resolve_decoder_parent,
    )

    layers_prefix, layers = _resolve_decoder_layers(model)
    decoder_parent = _resolve_decoder_parent(model, layers_prefix)
    layer_indices = requested_layers or list(range(len(layers)))
    layer_indices = sorted({idx for idx in layer_indices if 0 <= idx < len(layers)})
    if not layer_indices:
        raise ValueError("Diagnostic layer selection is empty.")
    last_needed_layer = max(layer_indices)
    selected_set = set(layer_indices)
    cache_device = str(config.get("cache_device") or "cpu")

    samples = _capture_decoder_inputs(
        model=model,
        decoder_parent=decoder_parent,
        first_layer=layers[0],
        calibration_batches=batches,
        device=device,
        cache_device=cache_device,
    )

    damage_by_module: dict[str, dict[str, Any]] = {}
    hessian_rows: list[dict[str, Any]] = []
    output_curvature_rows: list[dict[str, Any]] = []
    compute_damage = bool(config.get("compute_damage", True))
    compute_output_curvature = bool(config.get("compute_output_curvature", False))
    for layer_index, layer in enumerate(layers[: last_needed_layer + 1]):
        if layer_index in selected_set:
            log.info(f"diagnose layer {layer_index}")
            captures = _capture_layer_sites(
                layer=layer,
                samples=samples,
                decoder_parent=decoder_parent,
                layer_index=layer_index,
                device=device,
                config=config,
            )
            for site_name, x_cpu in captures.items():
                hessian_rows.append(
                    _json_sanitize(
                        {
                            "data_source": source_name,
                            "layer_index": layer_index,
                            "input_site_name": f"layers.{layer_index}.{site_name}",
                            "site_family": site_name,
                            "attention_type": _attention_type_by_layer(
                                model=model,
                                layer_index=layer_index,
                            ),
                            **_hessian_summary(x_cpu, config=config),
                        }
                    )
                )
            if compute_damage:
                layer_damage = _compute_layer_damage(
                    model=model,
                    layer=layer,
                    layer_prefix=f"{layers_prefix}.{layer_index}",
                    layer_index=layer_index,
                    captures=captures,
                    config=config,
                    device=device,
                )
                damage_by_module.update(layer_damage)
            if compute_output_curvature:
                output_curvature_rows.extend(
                    _collect_layer_output_curvature(
                        model=model,
                        decoder_parent=decoder_parent,
                        layers=layers,
                        layers_prefix=layers_prefix,
                        layer=layer,
                        layer_index=layer_index,
                        samples=samples,
                        batches=batches,
                        source_name=source_name,
                        config=config,
                        device=device,
                    )
                )
        if layer_index < last_needed_layer:
            samples = _propagate_layer_samples(
                layer=layer,
                decoder_parent=decoder_parent,
                layer_index=layer_index,
                samples=samples,
                device=device,
                cache_device=cache_device,
                progress_label=f"diagnose propagate L{layer_index}",
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return damage_by_module, hessian_rows, output_curvature_rows


def _capture_layer_sites(
    *,
    layer: Any,
    samples: list[Any],
    decoder_parent: Any,
    layer_index: int,
    device: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    import torch
    from pipeline.quantization.gptq import _flatten_module_input, _forward_layer_sample

    max_tokens = int(config.get("max_tokens_per_site", 8192))
    stores = {
        site: {"count": 0, "chunks": []}
        for site in _CAPTURE_SUFFIX_BY_SITE
    }
    handles = []

    def make_hook(site: str):
        def hook(_module: Any, inputs: tuple[Any, ...]) -> None:
            flat = _flatten_module_input(inputs)
            if flat is None:
                return
            store = stores[site]
            remaining = max_tokens - int(store["count"])
            if remaining <= 0:
                return
            flat = flat.detach().reshape(-1, flat.shape[-1])
            if flat.shape[0] > remaining:
                stride = max((int(flat.shape[0]) + int(remaining) - 1) // int(remaining), 1)
                flat = flat[::stride][:remaining]
            store["chunks"].append(flat.to(device="cpu", dtype=torch.float32).contiguous())
            store["count"] += int(flat.shape[0])

        return hook

    for site, suffix in _CAPTURE_SUFFIX_BY_SITE.items():
        try:
            module = get_named_module(layer, suffix)
        except AttributeError:
            continue
        handles.append(module.register_forward_pre_hook(make_hook(site)))

    try:
        with torch.no_grad():
            for sample in log.progress(samples, f"diagnose capture L{layer_index}", total=len(samples)):
                _forward_layer_sample(
                    layer,
                    sample,
                    decoder_parent=decoder_parent,
                    layer_index=layer_index,
                    device=device,
                )
    finally:
        for handle in handles:
            handle.remove()

    captures = {}
    for site, store in stores.items():
        chunks = list(store["chunks"])
        if chunks:
            captures[site] = torch.cat(chunks, dim=0)
    return captures


def _compute_layer_damage(
    *,
    model: Any,
    layer: Any,
    layer_prefix: str,
    layer_index: int,
    captures: dict[str, Any],
    config: dict[str, Any],
    device: str,
) -> dict[str, dict[str, Any]]:
    import torch

    bits = [int(bit) for bit in (config.get("damage_bits") or [3, 4, 5, 6])]
    max_tokens = int(config.get("damage_max_tokens", min(int(config.get("max_tokens_per_site", 8192)), 1024)))
    row_chunk_size = int(config.get("damage_row_chunk_size", 128))
    results: dict[str, dict[str, Any]] = {}
    for suffix, site in _SITE_BY_SUFFIX.items():
        x_cpu = captures.get(site)
        if x_cpu is None:
            continue
        try:
            module = get_named_module(layer, suffix)
        except AttributeError:
            continue
        weight = getattr(module, "weight", None)
        if weight is None:
            continue
        weight_tensor = getattr(weight, "data", weight)
        if int(weight_tensor.ndim) != 2 or int(weight_tensor.shape[1]) != int(x_cpu.shape[1]):
            continue
        x = x_cpu[:max_tokens].to(device=device, dtype=torch.float32)
        damage = _quant_damage(
            weight=weight_tensor.detach(),
            x=x,
            bits=bits,
            config=config,
            row_chunk_size=row_chunk_size,
        )
        results[f"{layer_prefix}.{suffix}"] = _json_sanitize(
            {
                "damage_data_tokens": int(x.shape[0]),
                "damage_input_site": site,
                "damage_layer_index": layer_index,
                **damage,
            }
        )
        del x
    return results


def _collect_layer_output_curvature(
    *,
    model: Any,
    decoder_parent: Any,
    layers: list[Any],
    layers_prefix: str,
    layer: Any,
    layer_index: int,
    samples: list[Any],
    batches: list[dict[str, Any]],
    source_name: str,
    config: dict[str, Any],
    device: str,
) -> list[dict[str, Any]]:
    import torch

    targets = _select_output_curvature_targets(
        model=model,
        layer=layer,
        layers_prefix=layers_prefix,
        layer_index=layer_index,
        config=config,
    )
    if not targets:
        return []
    if len(samples) != len(batches):
        raise RuntimeError(
            "Output-curvature diagnostics require sample/batch alignment, got "
            f"{len(samples)} samples and {len(batches)} batches."
        )

    matrix_rows = int(config.get("output_curvature_matrix_rows", 2048))
    spectrum_top_k = int(config.get("output_curvature_top_k", 16))
    spectrum_rows = int(config.get("output_curvature_spectrum_rows", matrix_rows))
    row_sample_mode = str(config.get("output_curvature_row_sample", "stride"))
    row_sample_seed = int(config.get("output_curvature_row_sample_seed", 42))
    eps = float(config.get("output_curvature_eps", 1.0e-12))
    compute_matrix = bool(config.get("output_curvature_compute_matrix", True))
    compute_normalized_grad = bool(config.get("output_curvature_compute_normalized_grad", False))
    compute_weighted_input = bool(config.get("output_curvature_compute_weighted_input", False))
    compute_true_output = bool(config.get("output_curvature_compute_true_output", False))
    true_output_layer_index = int(config.get("output_curvature_true_output_layer_index", 0))
    energy_points = _output_curvature_energy_points(config=config)

    for target in targets:
        rows_total = int(target["rows_total"])
        row_idx = _select_output_curvature_rows(
            rows_total=rows_total,
            max_rows=matrix_rows,
            mode=row_sample_mode,
            seed=row_sample_seed,
            key=str(target["module_name"]),
        )
        target["row_indices"] = row_idx
        target["row_mode"] = "full" if int(row_idx.numel()) == rows_total else row_sample_mode

    diag_sums = {
        str(target["module_name"]): torch.zeros(
            int(target["rows_total"]),
            device=device,
            dtype=torch.float32,
        )
        for target in targets
    }
    full_sums = {
        str(target["module_name"]): torch.zeros(
            (int(target["row_indices"].numel()), int(target["row_indices"].numel())),
            device=device,
            dtype=torch.float32,
        )
        for target in targets
        if compute_matrix and int(target["row_indices"].numel()) > 1
    }
    norm_diag_sums = {
        str(target["module_name"]): torch.zeros(
            int(target["rows_total"]),
            device=device,
            dtype=torch.float32,
        )
        for target in targets
        if compute_normalized_grad
    }
    norm_full_sums = {
        str(target["module_name"]): torch.zeros(
            (int(target["row_indices"].numel()), int(target["row_indices"].numel())),
            device=device,
            dtype=torch.float32,
        )
        for target in targets
        if compute_normalized_grad and compute_matrix and int(target["row_indices"].numel()) > 1
    }
    token_counts = {str(target["module_name"]): 0 for target in targets}
    norm_token_counts = {str(target["module_name"]): 0 for target in targets}
    weighted_inputs = {
        str(target["module_name"]): _WeightedInputAccumulator(
            module=target["module"],
            config=config,
        )
        for target in targets
        if compute_weighted_input
    }
    pending_inputs: dict[str, Any] = {}
    true_scalar_state: dict[str, Any] = {}
    true_output_accumulator = None
    if compute_true_output and layer_index == true_output_layer_index:
        true_output_accumulator = _TrueOutputFisherAccumulator(
            model=model,
            config=config,
            device=device,
        )
    handles = []

    def make_pre_hook(module_name: str):
        def hook(_module: Any, inputs: tuple[Any, ...]) -> None:
            if module_name not in weighted_inputs:
                return
            from pipeline.quantization.gptq import _flatten_module_input

            flat = _flatten_module_input(inputs)
            if flat is None:
                return
            pending_inputs[module_name] = flat.detach().reshape(-1, flat.shape[-1]).to(dtype=torch.float32)

        return hook

    def make_hook(module_name: str, row_indices_cpu: Any):
        row_indices_by_device: dict[str, Any] = {}

        def hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
            if not isinstance(output, torch.Tensor):
                raise TypeError(
                    "Output-curvature diagnostics expects tensor output for "
                    f"{module_name}, got {type(output)!r}."
                )
            tracked = output if output.requires_grad else output.detach().requires_grad_(True)

            def collect_grad(grad: Any) -> None:
                flat = grad.detach().to(dtype=torch.float32).reshape(-1, grad.shape[-1])
                diag_sums[module_name].add_(flat.square().sum(dim=0))
                if module_name in full_sums:
                    dev_key = str(flat.device)
                    row_idx = row_indices_by_device.get(dev_key)
                    if row_idx is None:
                        row_idx = row_indices_cpu.to(device=flat.device)
                        row_indices_by_device[dev_key] = row_idx
                    selected = flat.index_select(1, row_idx)
                    full_sums[module_name].add_(selected.t().matmul(selected))
                token_counts[module_name] += int(flat.shape[0])
                if module_name in norm_diag_sums:
                    norm = flat.norm(dim=1)
                    keep = norm > eps
                    if bool(keep.any().item()):
                        unit = flat[keep] / norm[keep].clamp_min(eps).unsqueeze(1)
                        norm_diag_sums[module_name].add_(unit.square().sum(dim=0))
                        if module_name in norm_full_sums:
                            dev_key = f"norm:{flat.device}"
                            row_idx = row_indices_by_device.get(dev_key)
                            if row_idx is None:
                                row_idx = row_indices_cpu.to(device=flat.device)
                                row_indices_by_device[dev_key] = row_idx
                            selected = unit.index_select(1, row_idx)
                            norm_full_sums[module_name].add_(selected.t().matmul(selected))
                        norm_token_counts[module_name] += int(unit.shape[0])
                weighted = weighted_inputs.get(module_name)
                module_input = pending_inputs.pop(module_name, None)
                if weighted is not None and module_input is not None:
                    weighted.add_sample(
                        x=module_input,
                        grad=flat,
                        true_scalar=true_scalar_state.get("value"),
                        valid_mask=true_scalar_state.get("valid_mask"),
                    )

            tracked.register_hook(collect_grad)
            return tracked

        return hook

    for target in targets:
        if compute_weighted_input:
            handles.append(target["module"].register_forward_pre_hook(make_pre_hook(str(target["module_name"]))))
        handles.append(
            target["module"].register_forward_hook(
                make_hook(str(target["module_name"]), target["row_indices"])
            )
        )

    previous_training = bool(getattr(model, "training", False))
    model.eval()
    model.requires_grad_(False)
    try:
        with torch.enable_grad():
            for sample, batch in log.progress(
                list(zip(samples, batches)),
                f"diagnose output G L{layer_index}",
                total=len(samples),
            ):
                labels = _labels_from_batch(batch, device=device)
                model.zero_grad(set_to_none=True)
                true_scalar_state.clear()
                pending_inputs.clear()
                loss = _forward_decoder_tail_loss(
                    model=model,
                    decoder_parent=decoder_parent,
                    layers=layers,
                    start_layer_index=layer_index,
                    sample=sample,
                    labels=labels,
                    device=device,
                    true_scalar_sink=true_scalar_state if compute_weighted_input else None,
                    true_output_accumulator=true_output_accumulator,
                )
                loss.backward()
                del loss, labels
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        for handle in handles:
            handle.remove()
        if previous_training:
            model.train()

    rows: list[dict[str, Any]] = []
    for target in targets:
        module_name = str(target["module_name"])
        stats = _output_curvature_summary(
            diag_sum=diag_sums[module_name],
            full_sum=full_sums.get(module_name),
            token_count=token_counts[module_name],
            row_indices=target["row_indices"],
            eps=eps,
            top_k=spectrum_top_k,
            spectrum_rows=spectrum_rows,
            energy_points=energy_points,
        )
        if module_name in norm_diag_sums:
            stats.update(
                _prefix_metric_names(
                    _output_curvature_summary(
                        diag_sum=norm_diag_sums[module_name],
                        full_sum=norm_full_sums.get(module_name),
                        token_count=norm_token_counts[module_name],
                        row_indices=target["row_indices"],
                        eps=eps,
                        top_k=spectrum_top_k,
                        spectrum_rows=spectrum_rows,
                        energy_points=energy_points,
                    ),
                    "G_emp_norm",
                )
            )
        if module_name in weighted_inputs:
            stats.update(weighted_inputs[module_name].summary())
        rows.append(
            _json_sanitize(
                {
                    "data_source": source_name,
                    "layer_index": layer_index,
                    "module_name": module_name,
                    "module_short_name": _module_short_name(module_name),
                    "module_family": _module_family(module_name),
                    "attention_type": _attention_type_by_layer(
                        model=model,
                        layer_index=layer_index,
                    ),
                    "shape": list(target["shape"]),
                    "rows_total": int(target["rows_total"]),
                    "rows_used": int(target["row_indices"].numel()),
                    "row_mode": str(target["row_mode"]),
                    "row_sample_seed": row_sample_seed,
                    "loss": "causal_lm_ce",
                    **stats,
                }
            )
        )
    if true_output_accumulator is not None:
        rows.append(
            _json_sanitize(
                {
                    "data_source": source_name,
                    "layer_index": None,
                    "module_name": _resolve_lm_head_name(model=model),
                    "module_short_name": "lm_head",
                    "module_family": "lm_head",
                    "attention_type": None,
                    "shape": true_output_accumulator.shape(),
                    "rows_total": true_output_accumulator.rows_total,
                    "rows_used": int(true_output_accumulator.row_indices.numel()),
                    "row_mode": true_output_accumulator.row_mode,
                    "row_sample_seed": true_output_accumulator.row_sample_seed,
                    "loss": "causal_lm_true_fisher",
                    "curvature_kind": "true_fisher_output",
                    **true_output_accumulator.summary(
                        eps=eps,
                        top_k=spectrum_top_k,
                        spectrum_rows=spectrum_rows,
                        energy_points=energy_points,
                    ),
                }
            )
        )
    del diag_sums, full_sums, norm_diag_sums, norm_full_sums, weighted_inputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


class _WeightedInputAccumulator:
    def __init__(self, *, module: Any, config: dict[str, Any]) -> None:
        import torch

        self.config = config
        weight = getattr(module, "weight", None)
        data = getattr(weight, "data", weight)
        if data is None or not hasattr(data, "ndim") or int(data.ndim) != 2:
            raise ValueError("Weighted input diagnostics require a 2D module weight.")
        self.weight = data.detach()
        self.max_tokens = int(config.get("output_curvature_weighted_input_max_tokens", config.get("damage_max_tokens", 1024)))
        self.bits = [int(bit) for bit in (config.get("output_curvature_weighted_damage_bits") or [4])]
        self.row_chunk_size = int(config.get("damage_row_chunk_size", 128))
        self.symmetric = bool(config.get("damage_symmetric", False))
        self.valid_only = bool(config.get("output_curvature_weighted_input_valid_only", False))
        self.default_group_size = int(config.get("damage_group_size", 32))
        self.group_size_by_bit = {
            int(k): int(v)
            for k, v in dict(config.get("damage_group_size_by_bit") or {}).items()
        }
        in_dim = int(data.shape[1])
        self.tokens = 0
        self.samples = 0
        self.baseline_diag_sum = torch.zeros(in_dim, dtype=torch.float64)
        self.maca_diag_sum = torch.zeros(in_dim, dtype=torch.float64)
        self.emp_diag_sum = torch.zeros(in_dim, dtype=torch.float64)
        self.true_diag_sum = torch.zeros(in_dim, dtype=torch.float64)
        self.emp_weight_sum = 0.0
        self.true_weight_sum = 0.0
        self.stored_tokens = 0
        self.x_chunks: list[Any] = []
        self.emp_weight_chunks: list[Any] = []
        self.true_weight_chunks: list[Any] = []
        self.maca_weight_chunks: list[Any] = []

    def add_sample(self, *, x: Any, grad: Any, true_scalar: Any | None, valid_mask: Any | None = None) -> None:
        import torch

        rows = min(int(x.shape[0]), int(grad.shape[0]))
        if true_scalar is not None:
            rows = min(rows, int(true_scalar.numel()))
        if valid_mask is not None:
            rows = min(rows, int(valid_mask.numel()))
        if rows <= 0:
            return
        x = x[:rows].detach().to(dtype=torch.float32)
        grad = grad[:rows].detach().to(device=x.device, dtype=torch.float32)
        if true_scalar is None:
            true_weight = torch.zeros(rows, device=x.device, dtype=torch.float32)
        else:
            true_weight = true_scalar[:rows].detach().to(device=x.device, dtype=torch.float32).clamp_min(0.0)
        if valid_mask is not None and self.valid_only:
            keep_mask = valid_mask[:rows].detach().to(device=x.device, dtype=torch.bool)
            if not bool(keep_mask.any().item()):
                return
            x = x[keep_mask]
            grad = grad[keep_mask]
            true_weight = true_weight[keep_mask]
            rows = int(x.shape[0])
        emp_weight = grad.square().sum(dim=1)
        x2 = x.square()
        self.baseline_diag_sum.add_(x2.sum(dim=0).double().cpu())
        self.maca_diag_sum.add_(x2.mean(dim=0).double().cpu())
        self.emp_diag_sum.add_((x2 * emp_weight.unsqueeze(1)).sum(dim=0).double().cpu())
        self.true_diag_sum.add_((x2 * true_weight.unsqueeze(1)).sum(dim=0).double().cpu())
        self.emp_weight_sum += float(emp_weight.sum().item())
        self.true_weight_sum += float(true_weight.sum().item())
        self.tokens += rows
        self.samples += 1
        remaining = self.max_tokens - self.stored_tokens
        if remaining > 0:
            keep = min(rows, remaining)
            self.x_chunks.append(x[:keep].cpu().contiguous())
            self.emp_weight_chunks.append(emp_weight[:keep].cpu().contiguous())
            self.true_weight_chunks.append(true_weight[:keep].cpu().contiguous())
            self.maca_weight_chunks.append(torch.full((keep,), 1.0 / max(rows, 1), dtype=torch.float32))
            self.stored_tokens += keep

    def summary(self) -> dict[str, Any]:
        import torch

        out: dict[str, Any] = {
            "weighted_A_tokens": int(self.tokens),
            "weighted_A_samples": int(self.samples),
            "weighted_A_damage_tokens": int(self.stored_tokens),
            "weighted_A_valid_only": bool(self.valid_only),
            "emp_weight_sum_A": self.emp_weight_sum,
            "true_scalar_weight_sum_A": self.true_weight_sum,
        }
        out.update(_diag_summary_with_prefix(self.baseline_diag_sum / max(self.tokens, 1), "A_baseline_tail"))
        out.update(_diag_summary_with_prefix(self.maca_diag_sum / max(self.samples, 1), "A_maca"))
        if self.emp_weight_sum > 0.0:
            out.update(_diag_summary_with_prefix(self.emp_diag_sum / self.emp_weight_sum, "A_emp"))
        if self.true_weight_sum > 0.0:
            out.update(_diag_summary_with_prefix(self.true_diag_sum / self.true_weight_sum, "A_true_scalar"))
        if self.x_chunks:
            x = torch.cat(self.x_chunks, dim=0)
            weights = {
                "A_baseline_tail": torch.ones(int(x.shape[0]), dtype=torch.float32),
                "A_maca": torch.cat(self.maca_weight_chunks, dim=0),
                "A_emp": torch.cat(self.emp_weight_chunks, dim=0),
                "A_true_scalar": torch.cat(self.true_weight_chunks, dim=0),
            }
            out.update(
                _weighted_quant_damage(
                    weight=self.weight,
                    x=x,
                    weights_by_label=weights,
                    bits=self.bits,
                    symmetric=self.symmetric,
                    default_group_size=self.default_group_size,
                    group_size_by_bit=self.group_size_by_bit,
                    row_chunk_size=self.row_chunk_size,
                )
            )
            out.update(
                _weighted_hessian_summary(
                    x=x,
                    weights_by_label=weights,
                    config=self.config,
                )
            )
        return out


class _TrueOutputFisherAccumulator:
    def __init__(self, *, model: Any, config: dict[str, Any], device: str) -> None:
        import torch

        lm_head = _resolve_lm_head(model=model)
        weight = getattr(lm_head, "weight", None)
        data = getattr(weight, "data", weight)
        if data is None or not hasattr(data, "ndim") or int(data.ndim) != 2:
            raise ValueError("True output Fisher diagnostics require a 2D lm_head weight.")
        self.rows_total = int(data.shape[0])
        self.hidden_dim = int(data.shape[1])
        self.row_sample_seed = int(config.get("output_curvature_row_sample_seed", 42))
        matrix_rows = int(config.get("output_curvature_matrix_rows", 2048))
        row_sample_mode = str(config.get("output_curvature_row_sample", "stride"))
        self.row_indices = _select_output_curvature_rows(
            rows_total=self.rows_total,
            max_rows=matrix_rows,
            mode=row_sample_mode,
            seed=self.row_sample_seed,
            key=_resolve_lm_head_name(model=model),
        )
        self.row_mode = "full" if int(self.row_indices.numel()) == self.rows_total else row_sample_mode
        self.diag_sum = torch.zeros(self.rows_total, device=device, dtype=torch.float32)
        self.full_sum = torch.zeros(
            (int(self.row_indices.numel()), int(self.row_indices.numel())),
            device=device,
            dtype=torch.float32,
        )
        self.true_scalar_sum = 0.0
        self.tokens = 0
        self._row_indices_by_device: dict[str, Any] = {}

    def shape(self) -> list[int]:
        return [self.rows_total, self.hidden_dim]

    def add(self, *, probs: Any, valid: Any) -> None:
        import torch

        flat_probs = probs.reshape(-1, probs.shape[-1])
        flat_valid = valid.reshape(-1)
        if bool(flat_valid.any().item()):
            flat_probs = flat_probs[flat_valid]
        else:
            return
        self.diag_sum.add_((flat_probs * (1.0 - flat_probs)).sum(dim=0))
        dev_key = str(flat_probs.device)
        row_idx = self._row_indices_by_device.get(dev_key)
        if row_idx is None:
            row_idx = self.row_indices.to(device=flat_probs.device)
            self._row_indices_by_device[dev_key] = row_idx
        selected = flat_probs.index_select(1, row_idx)
        self.full_sum.diagonal().add_(selected.sum(dim=0))
        self.full_sum.addmm_(selected.t(), selected, alpha=-1.0, beta=1.0)
        self.true_scalar_sum += float((1.0 - flat_probs.square().sum(dim=1)).sum().item())
        self.tokens += int(flat_probs.shape[0])

    def summary(self, *, eps: float, top_k: int, spectrum_rows: int, energy_points: list[int]) -> dict[str, Any]:
        stats = _output_curvature_summary(
            diag_sum=self.diag_sum,
            full_sum=self.full_sum,
            token_count=self.tokens,
            row_indices=self.row_indices,
            eps=eps,
            top_k=top_k,
            spectrum_rows=spectrum_rows,
            energy_points=energy_points,
        )
        out = _prefix_metric_names(stats, "G_true")
        out["true_fisher_tokens"] = int(self.tokens)
        out["true_fisher_trace_mean"] = self.true_scalar_sum / max(int(self.tokens), 1)
        return out


def _select_output_curvature_targets(
    *,
    model: Any,
    layer: Any,
    layers_prefix: str,
    layer_index: int,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    include = resolve_included_module_names(config)
    exclude = resolve_excluded_module_names(config, exclude_lm_head_default=True)
    explicit_patterns = [
        str(pattern)
        for pattern in (config.get("output_curvature_module_patterns") or [])
    ]
    targets: list[dict[str, Any]] = []
    for suffix, module in layer.named_modules():
        if not suffix:
            continue
        module_name = f"{layers_prefix}.{layer_index}.{suffix}"
        if not is_included_module_name(module_name, include):
            continue
        if is_excluded_module_name(module_name, exclude):
            continue
        if explicit_patterns and not any(
            fnmatch.fnmatchcase(module_name.lower(), pattern.lower())
            for pattern in explicit_patterns
        ):
            continue
        weight = getattr(module, "weight", None)
        data = getattr(weight, "data", weight)
        if data is None or not hasattr(data, "ndim") or int(data.ndim) != 2:
            continue
        targets.append(
            {
                "module_name": module_name,
                "module": module,
                "shape": [int(dim) for dim in data.shape],
                "rows_total": int(data.shape[0]),
            }
        )
    return targets


def _labels_from_batch(batch: dict[str, Any], *, device: str) -> Any:
    labels = batch["input_ids"].to(device).clone()
    attention_mask = batch.get("attention_mask")
    if attention_mask is not None:
        labels = labels.masked_fill(attention_mask.to(device) == 0, -100)
    return labels


def _forward_decoder_tail_loss(
    *,
    model: Any,
    decoder_parent: Any,
    layers: list[Any],
    start_layer_index: int,
    sample: Any,
    labels: Any,
    device: str,
    true_scalar_sink: dict[str, Any] | None = None,
    true_output_accumulator: Any | None = None,
) -> Any:
    import torch
    import torch.nn.functional as F
    from pipeline.quantization.gptq import (
        _LayerInputSample,
        _extract_layer_hidden_state,
        _forward_layer_sample_with_kwargs,
    )

    current_sample = sample
    hidden_states = None
    for layer_index in range(start_layer_index, len(layers)):
        output, updated_kwargs = _forward_layer_sample_with_kwargs(
            layers[layer_index],
            current_sample,
            decoder_parent=decoder_parent,
            layer_index=layer_index,
            device=device,
        )
        hidden_states = _extract_layer_hidden_state(output)
        if layer_index + 1 < len(layers):
            current_sample = _LayerInputSample(
                hidden_state=hidden_states,
                args_tail=current_sample.args_tail,
                kwargs=_cache_gradient_layer_kwargs(
                    original=current_sample.kwargs,
                    updated=updated_kwargs,
                ),
                position_embeddings_by_type=current_sample.position_embeddings_by_type,
                attention_mask_by_type=current_sample.attention_mask_by_type,
                per_layer_inputs=current_sample.per_layer_inputs,
            )
    if hidden_states is None:
        raise RuntimeError("Output-curvature tail forward did not execute any layers.")

    norm = _resolve_decoder_norm(model=model, decoder_parent=decoder_parent)
    if norm is not None:
        hidden_states = norm(hidden_states)
    lm_head = _resolve_lm_head(model=model)
    logits = lm_head(hidden_states).float()
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous().to(shift_logits.device)
    if true_scalar_sink is not None or true_output_accumulator is not None:
        with torch.no_grad():
            probs = torch.softmax(shift_logits.detach(), dim=-1)
            valid = shift_labels != -100
            true_scalar_shift = (1.0 - probs.square().sum(dim=-1)) * valid.to(dtype=torch.float32)
            if true_scalar_sink is not None:
                true_scalar = torch.zeros(
                    labels.shape,
                    device=shift_logits.device,
                    dtype=torch.float32,
                )
                true_scalar[..., :-1] = true_scalar_shift
                true_scalar_sink["value"] = true_scalar.reshape(-1)
                valid_mask = torch.zeros(
                    labels.shape,
                    device=shift_logits.device,
                    dtype=torch.bool,
                )
                valid_mask[..., :-1] = valid
                true_scalar_sink["valid_mask"] = valid_mask.reshape(-1)
            if true_output_accumulator is not None:
                true_output_accumulator.add(probs=probs, valid=valid)
    return F.cross_entropy(
        shift_logits.view(-1, int(shift_logits.shape[-1])),
        shift_labels.view(-1),
        ignore_index=-100,
    )


def _cache_gradient_layer_kwargs(*, original: dict[str, Any], updated: dict[str, Any]) -> dict[str, Any]:
    cached: dict[str, Any] = {}
    derived_keys = {"attention_mask", "position_embeddings", "per_layer_input"}
    for key, value in updated.items():
        if key in derived_keys:
            continue
        if key in original or key == "shared_kv_states":
            cached[key] = value
    for key, value in original.items():
        if key not in cached:
            cached[key] = value
    return cached


def _resolve_decoder_norm(*, model: Any, decoder_parent: Any) -> Any | None:
    norm = getattr(decoder_parent, "norm", None)
    if norm is not None:
        return norm
    for name in (
        "model.language_model.norm",
        "language_model.norm",
        "model.norm",
        "norm",
    ):
        try:
            return get_named_module(model, name)
        except AttributeError:
            continue
    return None


def _resolve_lm_head(*, model: Any) -> Any:
    get_output_embeddings = getattr(model, "get_output_embeddings", None)
    if callable(get_output_embeddings):
        lm_head = get_output_embeddings()
        if lm_head is not None:
            return lm_head
    for name in (
        "lm_head",
        "model.lm_head",
        "language_model.lm_head",
        "model.language_model.lm_head",
    ):
        try:
            return get_named_module(model, name)
        except AttributeError:
            continue
    raise ValueError("Could not resolve output embeddings / lm_head for diagnostics.")


def _resolve_lm_head_name(*, model: Any) -> str:
    lm_head = _resolve_lm_head(model=model)
    for name, module in model.named_modules():
        if module is lm_head:
            return name or "lm_head"
    return "lm_head"


def _select_output_curvature_rows(
    *,
    rows_total: int,
    max_rows: int,
    mode: str,
    seed: int,
    key: str,
) -> Any:
    import torch

    rows_total = int(rows_total)
    max_rows = int(max_rows)
    if max_rows <= 0 or rows_total <= max_rows:
        return torch.arange(rows_total, dtype=torch.long)
    if mode == "random":
        digest = hashlib.sha1(f"{seed}:{key}".encode("utf-8")).digest()
        local_seed = int.from_bytes(digest[:8], byteorder="little", signed=False) % (2**63 - 1)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(local_seed)
        return torch.randperm(rows_total, generator=generator, dtype=torch.long)[:max_rows].sort().values
    if mode != "stride":
        raise ValueError(
            f"Unsupported output_curvature_row_sample={mode!r}; expected 'stride' or 'random'."
        )
    stride = max((rows_total + max_rows - 1) // max_rows, 1)
    return torch.arange(0, rows_total, stride, dtype=torch.long)[:max_rows]


def _output_curvature_summary(
    *,
    diag_sum: Any,
    full_sum: Any | None,
    token_count: int,
    row_indices: Any,
    eps: float,
    top_k: int,
    spectrum_rows: int,
    energy_points: list[int],
) -> dict[str, Any]:
    import torch

    count = max(int(token_count), 1)
    diag = (diag_sum / count).detach().float().cpu()
    raw_diag_mean = diag.mean().clamp_min(eps)
    diag_probs = diag.clamp_min(0.0) / diag.clamp_min(0.0).sum().clamp_min(eps)
    diag_entropy = _torch_entropy(diag_probs)
    out: dict[str, Any] = {
        "grad_tokens": int(token_count),
        "raw_diag_mean_G": float(raw_diag_mean.item()),
        "diag_mean_G": float(diag.mean().item()),
        "diag_std_G": float(diag.std(unbiased=False).item()),
        "diag_cv_G": float(diag.std(unbiased=False).item() / raw_diag_mean.item()),
        "diag_min_G": float(diag.min().item()),
        "diag_max_G": float(diag.max().item()),
        "diag_entropy_G": float(diag_entropy.item()),
        "diag_entropy_normalized_G": float((diag_entropy / math.log(max(int(diag.numel()), 2))).item()),
        "diag_effective_rank_G": float(torch.exp(diag_entropy).item()),
        "diag_effective_rank_fraction_G": float(torch.exp(diag_entropy).item() / max(int(diag.numel()), 1)),
        "finite_check_G": bool(torch.isfinite(diag).all().item()),
    }
    if full_sum is None:
        return out

    g = (full_sum / count).detach().float().cpu()
    g = 0.5 * (g + g.t())
    g_norm = g.norm().clamp_min(eps)
    g_diag = g.diagonal().clamp_min(eps)
    raw_offdiag = g - torch.diag(g.diagonal())
    inv_sqrt = torch.rsqrt(g_diag)
    corr = inv_sqrt[:, None] * g * inv_sqrt[None, :]
    corr = 0.5 * (corr + corr.t())
    corr_diag = corr.diagonal()
    corr_offdiag = corr - torch.diag(corr_diag)
    corr_norm = corr.norm().clamp_min(eps)
    offdiag_abs = corr_offdiag.abs()
    spectrum_matrix = corr
    spectrum_rows = int(spectrum_rows)
    if spectrum_rows > 0 and int(corr.shape[0]) > spectrum_rows:
        spectrum_idx = _select_output_curvature_rows(
            rows_total=int(corr.shape[0]),
            max_rows=spectrum_rows,
            mode="stride",
            seed=0,
            key="output_curvature_spectrum",
        )
        spectrum_matrix = corr.index_select(0, spectrum_idx).index_select(1, spectrum_idx)
    eigvals = torch.linalg.eigvalsh(spectrum_matrix).double()
    eigvals_positive = eigvals.clamp_min(0.0)
    eig_sum = eigvals_positive.sum().clamp_min(eps)
    eig_sq_sum = eigvals_positive.square().sum().clamp_min(eps)
    eig_desc = eigvals_positive.flip(0)
    top_count = min(max(int(top_k), 0), int(eig_desc.numel()))
    top_values = eig_desc[:top_count]
    probs = eigvals_positive / eig_sum
    entropy = _torch_entropy(probs)
    for point in energy_points:
        usable = min(int(point), int(eig_desc.numel()))
        out[f"energy_at_{point}_G"] = (
            float((eig_desc[:usable].sum() / eig_sum).item()) if usable > 0 else None
        )
    diag_fraction = float(corr_diag.norm().item() / corr_norm.item())
    out.update(
        {
            "matrix_rows_used_G": int(g.shape[0]),
            "spectrum_rows_used_G": int(spectrum_matrix.shape[0]),
            "raw_offdiag_energy_G": float(raw_offdiag.norm().item() / g_norm.item()),
            "corr_offdiag_energy_G": float(corr_offdiag.norm().item() / corr_norm.item()),
            "corr_diag_energy_fraction_G": diag_fraction,
            "mean_abs_corr_offdiag_G": float(offdiag_abs.sum().item() / max(offdiag_abs.numel() - int(g.shape[0]), 1)),
            "max_abs_corr_offdiag_G": float(offdiag_abs.max().item()),
            "eig_min_corr_G": float(eigvals.min().item()),
            "eig_max_corr_G": float(eigvals.max().item()),
            "eig_negative_count_corr_G": int((eigvals < -1.0e-5).sum().item()),
            "effective_rank_G": float(torch.exp(entropy).item()),
            "effective_rank_fraction_G": float(torch.exp(entropy).item() / max(int(eigvals.numel()), 1)),
            "participation_rank_G": float((eig_sum.square() / eig_sq_sum).item()),
            "spectrum_entropy_G": float(entropy.item()),
            "spectrum_entropy_normalized_G": float((entropy / math.log(max(int(eigvals.numel()), 2))).item()),
            "top_eigvals_corr_G": [float(value.item()) for value in top_values],
            "row_index_min_G": int(row_indices.min().item()) if int(row_indices.numel()) else None,
            "row_index_max_G": int(row_indices.max().item()) if int(row_indices.numel()) else None,
            "finite_check_G": bool(torch.isfinite(diag).all().item() and torch.isfinite(corr).all().item()),
        }
    )
    return out


def _prefix_metric_names(stats: dict[str, Any], label: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in stats.items():
        if key == "grad_tokens":
            out[f"grad_tokens_{label}"] = value
        elif key.endswith("_G"):
            out[f"{key[:-2]}_{label}"] = value
        elif "_G" in key:
            out[key.replace("_G", f"_{label}")] = value
        else:
            out[f"{key}_{label}"] = value
    return out


def _diag_summary_with_prefix(diag: Any, prefix: str) -> dict[str, Any]:
    import torch

    diag = diag.detach().to(dtype=torch.float64).cpu().clamp_min(0.0)
    eps = 1.0e-30
    total = diag.sum().clamp_min(eps)
    probs = diag / total
    entropy = _torch_entropy(probs)
    dim = max(int(diag.numel()), 1)
    mean = diag.mean()
    std = diag.std(unbiased=False)
    return {
        f"trace_{prefix}": float(total.item()),
        f"diag_mean_{prefix}": float(mean.item()),
        f"diag_std_{prefix}": float(std.item()),
        f"diag_cv_{prefix}": float((std / mean.clamp_min(eps)).item()),
        f"diag_entropy_{prefix}": float(entropy.item()),
        f"diag_entropy_normalized_{prefix}": float((entropy / math.log(max(dim, 2))).item()),
        f"diag_effective_rank_{prefix}": float(torch.exp(entropy).item()),
        f"diag_effective_rank_fraction_{prefix}": float(torch.exp(entropy).item() / dim),
        f"finite_check_{prefix}": bool(torch.isfinite(diag).all().item()),
    }


def _output_curvature_energy_points(*, config: dict[str, Any]) -> list[int]:
    raw = config.get("output_curvature_energy_points")
    if raw is None:
        raw = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    return sorted({int(item) for item in raw if int(item) > 0})


def _quant_damage(
    *,
    weight: Any,
    x: Any,
    bits: list[int],
    config: dict[str, Any],
    row_chunk_size: int,
) -> dict[str, Any]:
    import torch

    device = x.device
    w = weight.to(device=device, dtype=torch.float32)
    diag = x.square().mean(dim=0)
    symmetric = bool(config.get("damage_symmetric", False))
    default_group_size = int(config.get("damage_group_size", 32))
    group_size_by_bit = {int(k): int(v) for k, v in dict(config.get("damage_group_size_by_bit") or {}).items()}

    plain_signal = 0.0
    diag_signal = 0.0
    act_signal = 0.0
    accum = {
        bit: {"plain": 0.0, "diag": 0.0, "act": 0.0}
        for bit in bits
    }
    for start in range(0, int(w.shape[0]), row_chunk_size):
        w_chunk = w[start : start + row_chunk_size]
        plain_signal += float(w_chunk.square().sum().item())
        diag_signal += float((w_chunk.square() * diag).sum().item())
        y = x.matmul(w_chunk.t())
        act_signal += float(y.square().sum().item())
        del y
        for bit in bits:
            group_size = group_size_by_bit.get(bit, default_group_size)
            q = _dequantize_groupwise(
                w_chunk,
                bits=bit,
                group_size=group_size,
                symmetric=symmetric,
            )
            err = w_chunk - q
            accum[bit]["plain"] += float(err.square().sum().item())
            accum[bit]["diag"] += float((err.square() * diag).sum().item())
            err_y = x.matmul(err.t())
            accum[bit]["act"] += float(err_y.square().sum().item())
            del q, err, err_y

    out: dict[str, Any] = {}
    for bit in bits:
        plain = accum[bit]["plain"] / max(plain_signal, 1.0e-30)
        diag_rel = accum[bit]["diag"] / max(diag_signal, 1.0e-30)
        act_rel = accum[bit]["act"] / max(act_signal, 1.0e-30)
        out[f"plain_rel_error_q{bit}"] = plain
        out[f"diag_hessian_rel_error_q{bit}"] = diag_rel
        out[f"activation_rel_error_q{bit}"] = act_rel
        out[f"hessian_rel_error_q{bit}"] = act_rel
        out[f"full_diag_H_error_gap_q{bit}"] = act_rel / max(diag_rel, 1.0e-30)
    if 4 in bits and 5 in bits:
        out["error_reduction_q4_to_q5"] = out["hessian_rel_error_q4"] - out["hessian_rel_error_q5"]
        out["byte_efficiency_q4_to_q5"] = out["error_reduction_q4_to_q5"]
    if 5 in bits and 6 in bits:
        out["error_reduction_q5_to_q6"] = out["hessian_rel_error_q5"] - out["hessian_rel_error_q6"]
        out["byte_efficiency_q5_to_q6"] = out["error_reduction_q5_to_q6"]
    return out


def _weighted_quant_damage(
    *,
    weight: Any,
    x: Any,
    weights_by_label: dict[str, Any],
    bits: list[int],
    symmetric: bool,
    default_group_size: int,
    group_size_by_bit: dict[int, int],
    row_chunk_size: int,
) -> dict[str, Any]:
    import torch

    device = x.device
    w = weight.to(device=device, dtype=torch.float32)
    labels = list(weights_by_label)
    weights = {
        label: weights_by_label[label].to(device=device, dtype=torch.float32).reshape(-1).clamp_min(0.0)
        for label in labels
    }
    signals = {label: 0.0 for label in labels}
    accum = {
        label: {bit: 0.0 for bit in bits}
        for label in labels
    }
    for start in range(0, int(w.shape[0]), row_chunk_size):
        w_chunk = w[start : start + row_chunk_size]
        y = x.matmul(w_chunk.t()).square()
        for label, token_weight in weights.items():
            signals[label] += float((y * token_weight.unsqueeze(1)).sum().item())
        del y
        for bit in bits:
            group_size = group_size_by_bit.get(int(bit), default_group_size)
            q = _dequantize_groupwise(
                w_chunk,
                bits=int(bit),
                group_size=group_size,
                symmetric=symmetric,
            )
            err = w_chunk - q
            err_y = x.matmul(err.t()).square()
            for label, token_weight in weights.items():
                accum[label][int(bit)] += float((err_y * token_weight.unsqueeze(1)).sum().item())
            del q, err, err_y
    out: dict[str, Any] = {}
    for label in labels:
        for bit in bits:
            out[f"hessian_rel_error_q{int(bit)}_{label}"] = (
                accum[label][int(bit)] / max(signals[label], 1.0e-30)
            )
    return out


def _weighted_hessian_summary(
    *,
    x: Any,
    weights_by_label: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {}
    device = x.device
    x = x.to(dtype=torch.float32)
    for label, raw_weight in weights_by_label.items():
        weight = raw_weight.to(device=device, dtype=torch.float32).reshape(-1).clamp_min(0.0)
        if int(weight.numel()) != int(x.shape[0]):
            out[f"weighted_error_{label}"] = (
                f"weight length {int(weight.numel())} does not match tokens {int(x.shape[0])}"
            )
            continue
        stats = _weighted_hessian_summary_one(x=x, weight=weight, config=config)
        for key, value in stats.items():
            out[f"weighted_{key}_{label}"] = value
    return out


def _weighted_hessian_summary_one(*, x: Any, weight: Any, config: dict[str, Any]) -> dict[str, Any]:
    import torch

    tokens = int(x.shape[0])
    dim = int(x.shape[1])
    eps = 1.0e-30
    weight = weight.to(dtype=torch.float32).clamp_min(0.0)
    positive = weight > 0
    used = int(positive.sum().item())
    if tokens <= 0 or dim <= 0 or used <= 0:
        return {
            "dim": dim,
            "num_tokens_used": tokens,
            "positive_weight_tokens": used,
            "weight_sum": 0.0,
            "finite_check": False,
        }

    x_pos = x[positive]
    w_pos = weight[positive]
    weight_sum = w_pos.sum().clamp_min(eps)
    norm_w = w_pos / weight_sum
    diag = (x_pos.square() * norm_w.unsqueeze(1)).sum(dim=0)
    trace = float(diag.sum().item())
    median_diag = float(torch.median(diag).item()) if diag.numel() else 0.0
    diag_probs = diag / diag.sum().clamp_min(eps)
    diag_entropy = _torch_entropy(diag_probs)
    mean = diag.mean()
    std = diag.std(unbiased=False)
    out: dict[str, Any] = {
        "dim": dim,
        "num_tokens_used": tokens,
        "positive_weight_tokens": used,
        "weight_sum": float(weight_sum.item()),
        "trace": trace,
        "trace_per_dim": trace / max(dim, 1),
        "diag_mean": float(mean.item()),
        "diag_std": float(std.item()),
        "diag_cv": float((std / mean.clamp_min(eps)).item()),
        "min_diag": float(diag.min().item()),
        "max_diag": float(diag.max().item()),
        "max_diag_over_median_diag": float(diag.max().item() / max(median_diag, eps)),
        "diag_entropy": float(diag_entropy.item()),
        "diag_entropy_normalized": float((diag_entropy / math.log(max(dim, 2))).item()),
        "diag_effective_rank": float(torch.exp(diag_entropy).item()),
        "diag_effective_rank_fraction": float(torch.exp(diag_entropy).item() / max(dim, 1)),
        "finite_check": bool(torch.isfinite(x_pos).all().item() and torch.isfinite(diag).all().item()),
    }

    svd_tokens = min(int(config.get("hessian_svd_tokens", 256)), used)
    top_k = int(config.get("hessian_top_k", 8))
    if svd_tokens > 1 and top_k > 0:
        try:
            xs = x_pos[:svd_tokens]
            ws = w_pos[:svd_tokens]
            ws = ws / ws.sum().clamp_min(eps)
            xs = xs * ws.sqrt().unsqueeze(1)
            svd_device = str(config.get("hessian_svd_device") or xs.device)
            if svd_device != str(xs.device):
                xs = xs.to(device=svd_device)
            singular = torch.linalg.svdvals(xs)
            eigs_full = singular.square()
            eigs_topk = eigs_full[:top_k]
            eig_sum = eigs_full.sum().clamp_min(eps)
            probs = eigs_full / eig_sum
            spectrum_entropy = _torch_entropy(probs)
            topk_sum = eigs_topk.sum().clamp_min(eps)
            topk_entropy = _torch_entropy(eigs_topk / topk_sum)
            lambda_1 = float(eigs_full[0].item()) if eigs_full.numel() else 0.0
            lambda_2 = float(eigs_full[1].item()) if eigs_full.numel() > 1 else 0.0
            for idx in _spectrum_points(config=config):
                out[f"lambda_{idx}"] = float(eigs_full[idx - 1].item()) if eigs_full.numel() >= idx else None
                out[f"energy_at_{idx}"] = (
                    float((eigs_full[:idx].sum() / eig_sum).item())
                    if eigs_full.numel() >= idx
                    else None
                )
            out.update(
                {
                    "anisotropy": lambda_1 * dim / max(trace, eps),
                    "stable_rank_H": trace / max(lambda_1, eps),
                    "stable_rank_window_H": float((eig_sum / max(lambda_1, eps)).item()),
                    "effective_rank_H": float(torch.exp(spectrum_entropy).item()),
                    "effective_rank_fraction_H": float(
                        torch.exp(spectrum_entropy).item() / max(int(eigs_full.numel()), 1)
                    ),
                    "effective_rank_topk_H": float(torch.exp(topk_entropy).item()),
                    "spectrum_entropy_H": float(spectrum_entropy.item()),
                    "spectrum_entropy_normalized_H": float(
                        (spectrum_entropy / math.log(max(int(eigs_full.numel()), 2))).item()
                    ),
                    "spectral_gap_H": lambda_1 / max(lambda_2, eps),
                    "condition_proxy_k": lambda_1 / max(float(eigs_topk[-1].item()), eps),
                    "trace_svd_window": float(eig_sum.item()),
                    "trace_svd_window_per_dim": float(eig_sum.item() / max(dim, 1)),
                    "eigen_tokens_used": svd_tokens,
                    "eigen_count": int(eigs_full.numel()),
                    "eigen_top_k": int(eigs_topk.numel()),
                    "eigen_device": str(eigs_full.device),
                }
            )
        except Exception as exc:
            out["eigen_error"] = repr(exc)

    out.update(_weighted_activation_jaccard_halves(x_pos, w_pos, config=config))
    sample_dim = min(int(config.get("hessian_dim_sample", 512)), dim)
    sample_tokens = min(int(config.get("hessian_structure_tokens", 512)), used)
    if sample_dim > 1 and sample_tokens > 1:
        try:
            stride = max((dim + sample_dim - 1) // sample_dim, 1)
            dim_idx = torch.arange(0, dim, stride, dtype=torch.long, device=x_pos.device)[:sample_dim]
            xs = x_pos[:sample_tokens].index_select(1, dim_idx)
            ws = w_pos[:sample_tokens]
            ws = ws / ws.sum().clamp_min(eps)
            h = xs.t().matmul(xs * ws.unsqueeze(1))
            h = 0.5 * (h + h.t())
            norm = h.norm().clamp_min(eps)
            diag_h = torch.diag(torch.diag(h))
            out["symmetry_error"] = float((h - h.t()).norm().item() / norm.item())
            out["offdiag_energy"] = float((h - diag_h).norm().item() / norm.item())
            for block in (64, 128):
                out[f"blockdiag_energy_ratio_{block}"] = _blockdiag_energy_ratio(h, block)
            out["structure_dim_sample"] = sample_dim
            out["structure_tokens_used"] = sample_tokens
        except Exception as exc:
            out["structure_error"] = repr(exc)
    return out


def _dequantize_groupwise(weight: Any, *, bits: int, group_size: int, symmetric: bool) -> Any:
    import torch

    if group_size <= 0 or group_size >= int(weight.shape[1]):
        group_size = int(weight.shape[1])
    cols = int(weight.shape[1])
    pad = (-cols) % group_size
    if pad:
        padded = torch.nn.functional.pad(weight, (0, pad))
    else:
        padded = weight
    grouped = padded.reshape(padded.shape[0], -1, group_size)
    if symmetric:
        qmax = float((1 << (bits - 1)) - 1)
        scale = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-8) / qmax
        q = torch.round(grouped / scale).clamp(-qmax, qmax)
        out = q * scale
    else:
        qmax = float((1 << bits) - 1)
        min_v = grouped.amin(dim=-1, keepdim=True)
        max_v = grouped.amax(dim=-1, keepdim=True)
        scale = (max_v - min_v).clamp_min(1.0e-8) / qmax
        q = torch.round((grouped - min_v) / scale).clamp(0, qmax)
        out = q * scale + min_v
    out = out.reshape(padded.shape[0], padded.shape[1])
    return out[:, :cols]


def _hessian_summary(x_cpu: Any, *, config: dict[str, Any]) -> dict[str, Any]:
    import torch

    x = x_cpu.to(dtype=torch.float32)
    tokens = int(x.shape[0])
    dim = int(x.shape[1])
    diag = x.square().mean(dim=0)
    trace = float(diag.sum().item())
    median_diag = float(torch.median(diag).item()) if diag.numel() else 0.0
    diag_probs = diag / diag.sum().clamp_min(1.0e-30)
    diag_entropy = _torch_entropy(diag_probs)
    out: dict[str, Any] = {
        "dim": dim,
        "num_tokens_used": tokens,
        "trace": trace,
        "trace_per_dim": trace / max(dim, 1),
        "diag_mean": float(diag.mean().item()),
        "diag_std": float(diag.std(unbiased=False).item()),
        "diag_cv": float(diag.std(unbiased=False).item() / diag.mean().clamp_min(1.0e-30).item()),
        "min_diag": float(diag.min().item()),
        "max_diag": float(diag.max().item()),
        "max_diag_over_median_diag": float(diag.max().item() / max(median_diag, 1.0e-30)),
        "diag_entropy": float(diag_entropy.item()),
        "diag_entropy_normalized": float((diag_entropy / math.log(max(dim, 2))).item()),
        "diag_effective_rank": float(torch.exp(diag_entropy).item()),
        "diag_effective_rank_fraction": float(torch.exp(diag_entropy).item() / max(dim, 1)),
        "finite_check": bool(torch.isfinite(x).all().item() and torch.isfinite(diag).all().item()),
    }
    svd_tokens = min(int(config.get("hessian_svd_tokens", 256)), tokens)
    top_k = int(config.get("hessian_top_k", 8))
    if svd_tokens > 1 and top_k > 0:
        try:
            xs = x[:svd_tokens]
            svd_device = str(config.get("hessian_svd_device") or xs.device)
            if svd_device != str(xs.device):
                xs = xs.to(device=svd_device)
            singular = torch.linalg.svdvals(xs)
            eigs_full = singular.square() / max(svd_tokens, 1)
            eigs_topk = eigs_full[:top_k]
            eig_sum = eigs_full.sum().clamp_min(1.0e-30)
            probs = eigs_full / eig_sum
            spectrum_entropy = _torch_entropy(probs)
            topk_sum = eigs_topk.sum().clamp_min(1.0e-30)
            topk_entropy = _torch_entropy(eigs_topk / topk_sum)
            lambda_1 = float(eigs_full[0].item()) if eigs_full.numel() else 0.0
            lambda_2 = float(eigs_full[1].item()) if eigs_full.numel() > 1 else 0.0
            spectrum_points = _spectrum_points(config=config)
            for idx in spectrum_points:
                out[f"lambda_{idx}"] = float(eigs_full[idx - 1].item()) if eigs_full.numel() >= idx else None
                if eigs_full.numel() >= idx:
                    out[f"energy_at_{idx}"] = float((eigs_full[:idx].sum() / eig_sum).item())
                else:
                    out[f"energy_at_{idx}"] = None
            out.update(
                {
                    "anisotropy": lambda_1 * dim / max(trace, 1.0e-30),
                    "stable_rank_H": trace / max(lambda_1, 1.0e-30),
                    "stable_rank_window_H": float((eig_sum / max(lambda_1, 1.0e-30)).item()),
                    "effective_rank_H": float(torch.exp(spectrum_entropy).item()),
                    "effective_rank_fraction_H": float(torch.exp(spectrum_entropy).item() / max(int(eigs_full.numel()), 1)),
                    "effective_rank_topk_H": float(torch.exp(topk_entropy).item()),
                    "spectrum_entropy_H": float(spectrum_entropy.item()),
                    "spectrum_entropy_normalized_H": float(
                        (spectrum_entropy / math.log(max(int(eigs_full.numel()), 2))).item()
                    ),
                    "spectral_gap_H": lambda_1 / max(lambda_2, 1.0e-30),
                    "condition_proxy_k": lambda_1 / max(float(eigs_topk[-1].item()), 1.0e-30),
                    "trace_svd_window": float(eig_sum.item()),
                    "trace_svd_window_per_dim": float(eig_sum.item() / max(dim, 1)),
                    "eigen_tokens_used": svd_tokens,
                    "eigen_count": int(eigs_full.numel()),
                    "eigen_top_k": int(eigs_topk.numel()),
                    "eigen_device": str(eigs_full.device),
                }
            )
        except Exception as exc:
            out["eigen_error"] = repr(exc)
    out.update(_activation_jaccard_halves(x, config=config))
    sample_dim = min(int(config.get("hessian_dim_sample", 512)), dim)
    sample_tokens = min(int(config.get("hessian_structure_tokens", 512)), tokens)
    if sample_dim > 1 and sample_tokens > 1:
        try:
            stride = max((dim + sample_dim - 1) // sample_dim, 1)
            dim_idx = torch.arange(0, dim, stride, dtype=torch.long)[:sample_dim]
            xs = x[:sample_tokens].index_select(1, dim_idx)
            h = xs.t().matmul(xs) / max(sample_tokens, 1)
            h = 0.5 * (h + h.t())
            norm = h.norm().clamp_min(1.0e-30)
            diag_h = torch.diag(torch.diag(h))
            out["symmetry_error"] = float((h - h.t()).norm().item() / norm.item())
            out["offdiag_energy"] = float((h - diag_h).norm().item() / norm.item())
            for block in (64, 128):
                out[f"blockdiag_energy_ratio_{block}"] = _blockdiag_energy_ratio(h, block)
            out["structure_dim_sample"] = sample_dim
            out["structure_tokens_used"] = sample_tokens
        except Exception as exc:
            out["structure_error"] = repr(exc)
    return out


def _torch_entropy(probs: Any) -> Any:
    return -(probs * probs.clamp_min(1.0e-30).log()).sum()


def _spectrum_points(*, config: dict[str, Any]) -> list[int]:
    raw = config.get("hessian_energy_points")
    if raw is None:
        raw = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    return sorted({int(item) for item in raw if int(item) > 0})


def _activation_jaccard_halves(x: Any, *, config: dict[str, Any]) -> dict[str, Any]:
    import torch

    tokens = int(x.shape[0])
    dim = int(x.shape[1])
    if tokens < 4 or dim < 2:
        return {}
    raw_pcts = config.get("activation_jaccard_pcts")
    if raw_pcts is None:
        raw_pcts = [0.01, 0.05, 0.10]
    pcts = [float(item) for item in raw_pcts if float(item) > 0.0]
    if not pcts:
        return {}
    midpoint = tokens // 2
    first_score = x[:midpoint].square().mean(dim=0)
    second_score = x[midpoint:].square().mean(dim=0)
    out: dict[str, Any] = {}
    for pct in pcts:
        k = min(max(int(math.ceil(dim * pct)), 1), dim)
        first_idx = torch.topk(first_score, k=k, largest=True).indices
        second_idx = torch.topk(second_score, k=k, largest=True).indices
        first_mask = torch.zeros(dim, dtype=torch.bool)
        second_mask = torch.zeros(dim, dtype=torch.bool)
        first_mask[first_idx.cpu()] = True
        second_mask[second_idx.cpu()] = True
        inter = int((first_mask & second_mask).sum().item())
        union = int((first_mask | second_mask).sum().item())
        label = _pct_label(pct)
        out[f"top{label}_active_dim_jaccard_halves"] = inter / max(union, 1)
        out[f"top{label}_active_dim_count"] = k
    return out


def _weighted_activation_jaccard_halves(x: Any, weight: Any, *, config: dict[str, Any]) -> dict[str, Any]:
    import torch

    tokens = int(x.shape[0])
    dim = int(x.shape[1])
    if tokens < 4 or dim < 2:
        return {}
    raw_pcts = config.get("activation_jaccard_pcts")
    if raw_pcts is None:
        raw_pcts = [0.01, 0.05, 0.10]
    pcts = [float(item) for item in raw_pcts if float(item) > 0.0]
    if not pcts:
        return {}
    midpoint = tokens // 2
    first_w = weight[:midpoint].to(dtype=torch.float32).clamp_min(0.0)
    second_w = weight[midpoint:].to(dtype=torch.float32).clamp_min(0.0)
    first_score = (
        x[:midpoint].square() * (first_w / first_w.sum().clamp_min(1.0e-30)).unsqueeze(1)
    ).sum(dim=0)
    second_score = (
        x[midpoint:].square() * (second_w / second_w.sum().clamp_min(1.0e-30)).unsqueeze(1)
    ).sum(dim=0)
    out: dict[str, Any] = {}
    for pct in pcts:
        k = min(max(int(math.ceil(dim * pct)), 1), dim)
        first_idx = torch.topk(first_score, k=k, largest=True).indices
        second_idx = torch.topk(second_score, k=k, largest=True).indices
        first_mask = torch.zeros(dim, dtype=torch.bool)
        second_mask = torch.zeros(dim, dtype=torch.bool)
        first_mask[first_idx.cpu()] = True
        second_mask[second_idx.cpu()] = True
        inter = int((first_mask & second_mask).sum().item())
        union = int((first_mask | second_mask).sum().item())
        label = _pct_label(pct)
        out[f"top{label}_active_dim_jaccard_halves"] = inter / max(union, 1)
        out[f"top{label}_active_dim_count"] = k
    return out


def _pct_label(pct: float) -> str:
    value = pct * 100.0
    if abs(value - round(value)) < 1.0e-9:
        return f"{int(round(value))}pct"
    text = f"{value:.2f}".rstrip("0").rstrip(".").replace(".", "p")
    return f"{text}pct"


def _blockdiag_energy_ratio(h: Any, block_size: int) -> float:
    import torch

    pieces = []
    for start in range(0, int(h.shape[0]), block_size):
        block = h[start : start + block_size, start : start + block_size]
        pieces.append(block.square().sum())
    block_energy = torch.stack(pieces).sum().sqrt()
    return float(block_energy.item() / max(float(h.norm().item()), 1.0e-30))


def _weight_stats(weight: Any, *, max_values: int) -> dict[str, Any]:
    import torch

    detached = weight.detach()
    sample = _sample_flat(detached, max_values=max_values).to(dtype=torch.float32)
    abs_sample = sample.abs()
    mean = sample.mean()
    std = sample.std(unbiased=False).clamp_min(1.0e-30)
    centered = sample - mean
    p50 = torch.quantile(abs_sample, 0.50).clamp_min(1.0e-30)
    p99 = torch.quantile(abs_sample, 0.99)
    p999 = torch.quantile(abs_sample, 0.999)
    median_abs = torch.median(abs_sample).clamp_min(1.0e-30)
    row_weight = _sample_rows(detached, max_rows=1024).to(dtype=torch.float32)
    row_norms = row_weight.norm(dim=1)
    row_probs = row_norms / row_norms.sum().clamp_min(1.0e-30)
    abs_probs = abs_sample / abs_sample.sum().clamp_min(1.0e-30)
    row_norm_entropy = _torch_entropy(row_probs)
    abs_weight_entropy = _torch_entropy(abs_probs)
    quant_sample = _sample_rows(detached, max_rows=256).to(dtype=torch.float32)
    group_scale_mean, group_scale_std = _sample_group_scale_stats(quant_sample)
    sym_err = _sample_rtn_relative_error(sample, bits=4, symmetric=True)
    asym_err = _sample_rtn_relative_error(sample, bits=4, symmetric=False)
    out = {
        "mean": float(mean.item()),
        "std": float(std.item()),
        "kurtosis": float((centered.pow(4).mean() / std.pow(4)).item()),
        "mean_abs_over_std": float(sample.abs().mean().item() / std.item()),
        "abs_mean_over_std": float(mean.abs().item() / std.item()),
        "max_abs_over_median_abs": float(abs_sample.max().item() / median_abs.item()),
        "p99_abs_over_p50_abs": float(p99.item() / p50.item()),
        "p999_abs_over_p50_abs": float(p999.item() / p50.item()),
        "tail_mass_abs_gt_3std": float((abs_sample > 3.0 * std).to(torch.float32).mean().item()),
        "tail_mass_abs_gt_5std": float((abs_sample > 5.0 * std).to(torch.float32).mean().item()),
        "row_norm_entropy": float(row_norm_entropy.item()),
        "row_norm_entropy_normalized": float((row_norm_entropy / math.log(max(int(row_probs.numel()), 2))).item()),
        "row_norm_effective_rank": float(torch.exp(row_norm_entropy).item()),
        "row_norm_effective_rank_fraction": float(torch.exp(row_norm_entropy).item() / max(int(row_probs.numel()), 1)),
        "abs_weight_entropy": float(abs_weight_entropy.item()),
        "abs_weight_entropy_normalized": float((abs_weight_entropy / math.log(max(int(abs_probs.numel()), 2))).item()),
        "abs_weight_effective_rank_fraction": float(torch.exp(abs_weight_entropy).item() / max(int(abs_probs.numel()), 1)),
        "group_scale_mean": group_scale_mean,
        "group_scale_std": group_scale_std,
        "group_scale_cv": group_scale_std / max(group_scale_mean, 1.0e-30),
        "symmetric_q_error": sym_err,
        "asymmetric_q_error": asym_err,
        "sym_asym_error_ratio": sym_err / max(asym_err, 1.0e-30),
    }
    thresholds = {
        "mse": 0.0025,
        "row": 0.01,
    }
    sweep = _sample_rate_distortion(quant_sample, bits=[2, 3, 4, 5, 6, 8])
    out.update(sweep)
    out["b_req_mse"] = _required_bits(sweep, "relative_mse_asymmetric_q", thresholds["mse"])
    out["b_req_asym"] = out["b_req_mse"]
    out["b_req_row"] = _required_bits(sweep, "p95_row_relative_mse_q", thresholds["row"])
    return out


def _sample_flat(weight: Any, *, max_values: int) -> Any:
    flat = weight.reshape(-1)
    max_values = max(int(max_values), 1)
    if int(flat.numel()) <= max_values:
        return flat
    stride = max((int(flat.numel()) + max_values - 1) // max_values, 1)
    return flat[::stride][:max_values]


def _sample_rows(weight: Any, *, max_rows: int) -> Any:
    if int(weight.ndim) < 2:
        return weight.reshape(1, -1)
    max_rows = max(int(max_rows), 1)
    rows = int(weight.shape[0])
    if rows <= max_rows:
        return weight
    stride = max((rows + max_rows - 1) // max_rows, 1)
    return weight[::stride][:max_rows]


def _sample_group_scale_stats(weight: Any, *, group_size: int = 32, max_rows: int = 256) -> tuple[float, float]:
    import torch

    rows = min(int(weight.shape[0]), max_rows)
    w = weight[:rows]
    cols = int(w.shape[1])
    pad = (-cols) % group_size
    if pad:
        w = torch.nn.functional.pad(w, (0, pad))
    grouped = w.reshape(w.shape[0], -1, group_size)
    scales = grouped.abs().amax(dim=-1).reshape(-1)
    return float(scales.mean().item()), float(scales.std(unbiased=False).item())


def _sample_rtn_relative_error(sample: Any, *, bits: int, symmetric: bool) -> float:
    import torch

    x = sample.reshape(1, -1)
    q = _dequantize_groupwise(x, bits=bits, group_size=min(32, int(x.shape[1])), symmetric=symmetric)
    return float((x - q).square().sum().item() / max(float(x.square().sum().item()), 1.0e-30))


def _sample_rate_distortion(weight: Any, *, bits: list[int]) -> dict[str, Any]:
    import torch

    rows = min(int(weight.shape[0]), 256)
    cols = min(int(weight.shape[1]), 2048)
    w = weight[:rows, :cols]
    signal = w.square().sum().clamp_min(1.0e-30)
    out: dict[str, Any] = {}
    for bit in bits:
        q_sym = _dequantize_groupwise(w, bits=bit, group_size=min(32, cols), symmetric=True)
        q_asym = _dequantize_groupwise(w, bits=bit, group_size=min(32, cols), symmetric=False)
        row_signal = w.square().sum(dim=1).clamp_min(1.0e-30)
        row_err = (w - q_asym).square().sum(dim=1) / row_signal
        out[f"relative_mse_symmetric_q{bit}"] = float((w - q_sym).square().sum().item() / signal.item())
        out[f"relative_mse_asymmetric_q{bit}"] = float((w - q_asym).square().sum().item() / signal.item())
        out[f"p95_row_relative_mse_q{bit}"] = float(torch.quantile(row_err, 0.95).item())
        out[f"max_row_relative_mse_q{bit}"] = float(row_err.max().item())
    return out


def _required_bits(sweep: dict[str, Any], prefix: str, threshold: float) -> int | None:
    for bit in (2, 3, 4, 5, 6, 8):
        value = sweep.get(f"{prefix}{bit}")
        if value is not None and float(value) <= threshold:
            return bit
    return None


def _load_assignment_maps(*, model: Any, config: dict[str, Any]) -> tuple[dict[str, dict[str, int | None]], dict[str, Any]]:
    maps: dict[str, dict[str, int | None]] = {}
    meta: dict[str, Any] = {}
    for source in config.get("assignment_sources") or []:
        label = _safe_label(str(source["name"]))
        kind = str(source.get("kind") or "weight_schedule")
        if kind == "weight_schedule":
            assignment, source_meta = _assignment_from_weight_schedule(model=model, source=source)
        elif kind == "gguf_metadata":
            assignment, source_meta = _assignment_from_gguf_metadata(source=source)
        else:
            raise ValueError(f"Unsupported assignment source kind: {kind!r}")
        maps[label] = assignment
        meta[label] = source_meta
    return maps, meta


def _assignment_from_weight_schedule(*, model: Any, source: dict[str, Any]) -> tuple[dict[str, int | None], dict[str, Any]]:
    import yaml
    from pipeline.quantization.module_schedule import build_weight_scheduled_module_groups

    config_path = Path(str(source["config_path"]))
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    quantize_use = str(source["quantize_use"])
    qcfg = dict(raw["quantize"][quantize_use])
    selected = _select_weight_modules(model=model, config=qcfg)
    base_config = {
        "weights_scheme": dict(qcfg["weights"]),
        "weights_granularity": dict(qcfg["weights"].get("granularity") or {}),
    }
    groups, schedule_meta = build_weight_scheduled_module_groups(
        model=model,
        config=qcfg,
        except_layers=[],
        base_config=base_config,
        named_modules=selected,
    )
    assignment = {name: None for name, _module in selected}
    for group in groups:
        bit = int(group["schedule"]["weights"]["n_bit"])
        for module_name in group["schedule"]["module_names"]:
            assignment[module_name] = bit
    return assignment, {
        "kind": "weight_schedule",
        "config_path": str(config_path),
        "quantize_use": quantize_use,
        "schedule_meta": schedule_meta,
    }


def _assignment_from_gguf_metadata(*, source: dict[str, Any]) -> tuple[dict[str, int | None], dict[str, Any]]:
    metadata_path = Path(str(source["metadata_path"]))
    if not metadata_path.exists():
        return {}, {
            "kind": "gguf_metadata",
            "metadata_path": str(metadata_path),
            "missing": True,
        }
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    assignment: dict[str, int | None] = {}
    for item in payload.get("converted") or []:
        hf_name = item.get("hf_name")
        if not isinstance(hf_name, str) or not hf_name.endswith(".weight"):
            continue
        module_name = hf_name[: -len(".weight")]
        assignment[module_name] = _bits_from_gguf_type(str(item.get("gguf_tensor_type") or ""))
    return assignment, {
        "kind": "gguf_metadata",
        "metadata_path": str(metadata_path),
        "converted_count": len(payload.get("converted") or []),
    }


def _select_weight_modules(*, model: Any, config: dict[str, Any]) -> list[tuple[str, Any]]:
    include = resolve_included_module_names(config)
    exclude = resolve_excluded_module_names(config, exclude_lm_head_default=True)
    extra_patterns = {str(pattern) for pattern in (config.get("extra_weight_module_patterns") or [])}
    selected = []
    for name, module in model.named_modules():
        if not name:
            continue
        if not is_included_module_name(name, include):
            continue
        if is_excluded_module_name(name, exclude):
            continue
        weight = getattr(module, "weight", None)
        data = getattr(weight, "data", weight)
        if data is None or not hasattr(data, "ndim") or int(data.ndim) != 2:
            continue
        is_linear = module.__class__.__name__ == "Linear"
        is_extra = any(fnmatch.fnmatchcase(name.lower(), pattern.lower()) for pattern in extra_patterns)
        if is_linear or is_extra:
            selected.append((name, module))
    return selected


def _bits_from_gguf_type(tensor_type: str) -> int | None:
    text = tensor_type.upper()
    if "Q8" in text:
        return 8
    if "Q6" in text:
        return 6
    if "Q5" in text:
        return 5
    if "Q4" in text or "IQ4" in text:
        return 4
    if "Q3" in text or "IQ3" in text:
        return 3
    if "Q2" in text or "IQ2" in text:
        return 2
    return None


def _build_top_offenders(
    *,
    tensor_rows: list[dict[str, Any]],
    hessian_rows: list[dict[str, Any]],
    output_curvature_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    output_curvature_rows = output_curvature_rows or []
    return {
        "top_hessian_rel_error_q4": _top_rows(tensor_rows, "hessian_rel_error_q4", descending=True),
        "top_full_diag_gap_q4": _top_rows(tensor_rows, "full_diag_H_error_gap_q4", descending=True),
        "top_byte_efficiency_q4_to_q5": _top_rows(tensor_rows, "byte_efficiency_q4_to_q5", descending=True),
        "top_byte_efficiency_q5_to_q6": _top_rows(tensor_rows, "byte_efficiency_q5_to_q6", descending=True),
        "top_hessian_anisotropy": _top_rows(hessian_rows, "anisotropy", descending=True, name_key="input_site_name"),
        "top_output_corr_offdiag_G": _top_rows(
            output_curvature_rows,
            "corr_offdiag_energy_G",
            descending=True,
        ),
        "top_output_raw_offdiag_G": _top_rows(
            output_curvature_rows,
            "raw_offdiag_energy_G",
            descending=True,
        ),
        "top_output_effective_rank_G": _top_rows(
            output_curvature_rows,
            "effective_rank_fraction_G",
            descending=True,
        ),
        "top_output_emp_weighted_A_q4": _top_rows(
            output_curvature_rows,
            "hessian_rel_error_q4_A_emp",
            descending=True,
        ),
        "top_output_true_scalar_A_q4": _top_rows(
            output_curvature_rows,
            "hessian_rel_error_q4_A_true_scalar",
            descending=True,
        ),
        "top_output_normed_grad_offdiag": _top_rows(
            output_curvature_rows,
            "corr_offdiag_energy_G_emp_norm",
            descending=True,
        ),
        "ple_rows": [
            row for row in tensor_rows
            if str(row.get("module_family")) == "PLE"
        ][:200],
    }


def _top_rows(
    rows: list[dict[str, Any]],
    key: str,
    *,
    descending: bool,
    name_key: str = "module_name",
    limit: int = 30,
) -> list[dict[str, Any]]:
    usable = [row for row in rows if isinstance(row.get(key), (int, float)) and math.isfinite(float(row[key]))]
    usable.sort(key=lambda row: float(row[key]), reverse=descending)
    return [
        {
            "name": row.get(name_key),
            "data_source": row.get("data_source"),
            "layer_index": row.get("layer_index"),
            "module_family": row.get("module_family") or row.get("site_family"),
            key: row.get(key),
        }
        for row in usable[:limit]
    ]


def _write_top_offenders_markdown(path: Path, top: dict[str, Any]) -> None:
    lines = ["# Gemma 4 Internal Diagnostics Top Offenders", ""]
    for section, rows in top.items():
        if not isinstance(rows, list):
            continue
        lines.extend([f"## {section}", "", "| name | source | layer | family | value |", "|---|---|---:|---|---:|"])
        metric_key = None
        for row in rows:
            metric_key = next(
                (key for key in row if key not in {"name", "data_source", "layer_index", "module_family"}),
                metric_key,
            )
            value = row.get(metric_key) if metric_key else None
            lines.append(
                f"| `{row.get('name')}` | {row.get('data_source')} | {row.get('layer_index')} | "
                f"{row.get('module_family')} | {_format_float(value)} |"
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _module_family(name: str) -> str:
    if "per_layer" in name or "layer_embed" in name or "embed_tokens_per_layer" in name:
        return "PLE"
    if ".self_attn." in name:
        return "attention"
    if ".mlp." in name:
        return "FFN"
    if "embed_tokens" in name:
        return "embeddings"
    if name == "lm_head" or name.endswith(".lm_head"):
        return "lm_head"
    return "other"


def _module_short_name(name: str) -> str:
    for suffix in _SITE_BY_SUFFIX:
        if name.endswith(suffix):
            return suffix.rsplit(".", 1)[-1]
    return name.rsplit(".", 1)[-1]


def _layer_index(name: str) -> int | None:
    match = _LAYER_RE.search(name)
    return int(match.group(1)) if match else None


def _attention_type(*, model: Any, module_name: str) -> str | None:
    layer_index = _layer_index(module_name)
    if layer_index is None:
        return None
    return _attention_type_by_layer(model=model, layer_index=layer_index)


def _attention_type_by_layer(*, model: Any, layer_index: int) -> str | None:
    config = getattr(getattr(model, "model", None), "language_model", None)
    config = getattr(config, "config", None) or getattr(model, "config", None)
    layer_types = getattr(config, "layer_types", None)
    if layer_types is None or layer_index >= len(layer_types):
        return None
    layer_type = str(layer_types[layer_index])
    if "sliding" in layer_type or "local" in layer_type:
        return "local"
    if "full" in layer_type or "global" in layer_type:
        return "global"
    return layer_type


def _safe_label(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z_]+", "_", value).strip("_").lower()


def _format_float(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.6g}"
    return ""


def _json_sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_sanitize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_sanitize(item) for item in value]
    if isinstance(value, tuple):
        return [_json_sanitize(item) for item in value]
    if isinstance(value, (str, bool)) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    try:
        import torch

        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                return _json_sanitize(float(value.item()))
            return [_json_sanitize(item) for item in value.detach().cpu().tolist()]
    except Exception:
        pass
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(_json_sanitize(payload), indent=2, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_json_sanitize(row), sort_keys=True) + "\n")
