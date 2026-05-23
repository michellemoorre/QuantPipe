from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

import pipeline.logging as log
from pipeline.quantization.module_schedule import build_weight_scheduled_module_groups
from pipeline.quantization.qlip import (
    is_weights_only_config,
    prepare_model_for_quantization,
    resolve_activation_config,
    resolve_excluded_linear_layer_names,
)
from pipeline.selectors import (
    filter_named_modules,
    iter_named_linear_modules,
    is_excluded_module_name,
    is_included_module_name,
    resolve_excluded_module_names,
    resolve_included_module_names,
    validate_protected_module_selection,
)


@dataclass
class _ImatrixEntry:
    sum2: torch.Tensor
    count: int = 0


def describe_llama_k_quantization(config: dict[str, Any]) -> str:
    schedule_cfg = config.get("weight_schedule")
    if schedule_cfg:
        bits = [
            int(
                ((schedule_cfg.get("default") or {}).get("weights") or {}).get("n_bit")
                or config["weights"]["n_bit"]
            )
        ]
        bits.extend(
            int((group.get("weights") or {})["n_bit"])
            for group in (schedule_cfg.get("groups") or [])
        )
        bit_text = "/".join(f"W{bit}" for bit in sorted(set(bits)))
    else:
        bit_text = f"W{int(config['weights']['n_bit'])}"
    imatrix_cfg = config.get("imatrix") or {}
    imatrix_text = "imatrix" if bool(imatrix_cfg.get("enabled", True)) else "no-imatrix"
    preconditioner_cfg = config.get("preconditioner") or {}
    preconditioner_text = ""
    if (
        str(preconditioner_cfg.get("method") or "").lower() == "awq"
        and bool(preconditioner_cfg.get("enabled", True))
    ):
        preconditioner_text = "+awq-preconditioned"
    return f"{bit_text}  |  llama-k materialized {imatrix_text}{preconditioner_text}"


def run_llama_k_quantization(
    model: Any,
    config: dict[str, Any],
    calibration_batches: list[dict[str, Any]],
    device: str,
) -> tuple[Any, dict[str, Any]]:
    if not is_weights_only_config(config):
        raise ValueError("llama_k currently supports weights-only quantization.")

    weights_cfg = config["weights"]
    activations_cfg = resolve_activation_config(config)
    except_layers = resolve_excluded_linear_layer_names(model, config)
    selected_modules = _select_llama_k_modules(model, config=config, except_layers=except_layers)
    selection_guard = validate_protected_module_selection(
        model,
        selected_modules,
        config,
        action="quantize",
    )

    preflight_meta = prepare_model_for_quantization(model)
    shared_kwargs = {
        "weights_scheme": {
            "type": weights_cfg["type"],
            "n_bit": int(weights_cfg["n_bit"]),
            "symmetric": bool(weights_cfg["symmetric"]),
        },
        "weights_granularity": weights_cfg["granularity"],
        "activations_scheme": {
            "type": activations_cfg["type"],
            "n_bit": int(activations_cfg["n_bit"]),
            "symmetric": bool(activations_cfg["symmetric"]),
        },
        "activations_granularity": activations_cfg["granularity"],
        "placement": config.get("placement", "input"),
        "quantization_mode": "static",
        "calibration_iterations": len(calibration_batches),
    }
    module_groups, schedule_meta = build_weight_scheduled_module_groups(
        model=model,
        config=config,
        except_layers=except_layers,
        base_config=shared_kwargs,
        named_modules=selected_modules,
    )
    if not module_groups:
        module_groups = [
            {
                "name": "default",
                "modules": [module for _name, module in selected_modules],
                "config": dict(shared_kwargs),
                "schedule": {
                    "weights": {
                        "type": weights_cfg["type"],
                        "n_bit": int(weights_cfg["n_bit"]),
                        "symmetric": bool(weights_cfg["symmetric"]),
                        "granularity": weights_cfg["granularity"],
                    },
                    "module_names": [name for name, _module in selected_modules],
                },
            }
        ]

    name_by_module = {id(module): name for name, module in selected_modules}
    selected_by_name = dict(selected_modules)
    preconditioner_cfg = config.get("preconditioner") or {}
    awq_scales: dict[str, torch.Tensor] = {}
    preconditioner_meta: dict[str, Any] = {"enabled": False}
    if (
        str(preconditioner_cfg.get("method") or "").lower() == "awq"
        and bool(preconditioner_cfg.get("enabled", True))
    ):
        if not calibration_batches:
            raise ValueError("llama_k AWQ preconditioner requires calibration batches.")
        awq_scales, preconditioner_meta = _collect_awq_preconditioner(
            model=model,
            module_groups=module_groups,
            name_by_module=name_by_module,
            calibration_batches=calibration_batches,
            device=device,
            awq_cfg=preconditioner_cfg,
        )

    imatrix_cfg = config.get("imatrix") or {}
    use_imatrix = bool(imatrix_cfg.get("enabled", True))
    imatrix_data: dict[str, torch.Tensor] = {}
    imatrix_meta: dict[str, Any] = {"enabled": use_imatrix}
    if use_imatrix:
        if not calibration_batches:
            raise ValueError("llama_k imatrix quantization requires calibration batches.")
        imatrix_data, imatrix_meta = collect_input_imatrix(
            model=model,
            modules=selected_by_name,
            calibration_batches=calibration_batches,
            device=device,
            eps=float(imatrix_cfg.get("eps", 1.0e-8)),
        )

    k_cfg = dict(config.get("k_quant") or {})
    quant_meta = _quantize_module_groups(
        module_groups=module_groups,
        name_by_module=name_by_module,
        imatrix_data=imatrix_data,
        use_imatrix=use_imatrix,
        awq_scales=awq_scales,
        k_cfg=k_cfg,
    )

    meta: dict[str, Any] = {
        "backend": "torch",
        "method": "llama_k",
        "quantization_mode": "materialized",
        "weights_only": True,
        "weights": {
            "type": weights_cfg["type"],
            "n_bit": int(weights_cfg["n_bit"]),
            "symmetric": bool(weights_cfg["symmetric"]),
            "granularity": weights_cfg["granularity"],
        },
        "activations": None,
        "except_layers": except_layers,
        "calibration_iterations": (
            len(calibration_batches)
            if use_imatrix or bool(preconditioner_meta.get("enabled"))
            else 0
        ),
        "model_preflight": preflight_meta,
        "imatrix": imatrix_meta,
        "k_quant": quant_meta,
    }
    if preconditioner_meta.get("enabled"):
        meta["preconditioner"] = preconditioner_meta
    if schedule_meta is not None:
        meta["weight_schedule"] = schedule_meta
    if selection_guard["protected_module_patterns"]:
        meta["selection_guard"] = selection_guard
    return model, meta


def collect_input_imatrix(
    *,
    model: Any,
    modules: dict[str, torch.nn.Module],
    calibration_batches: list[dict[str, Any]],
    device: str,
    eps: float = 1.0e-8,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    entries: dict[str, _ImatrixEntry] = {}
    handles = []

    def _make_hook(module_name: str):
        def _hook(_module: torch.nn.Module, inputs: tuple[Any, ...]) -> None:
            if not inputs:
                return
            x = inputs[0]
            if not isinstance(x, torch.Tensor) or x.numel() == 0:
                return
            if not torch.is_floating_point(x):
                return
            flat = x.detach().reshape(-1, x.shape[-1]).to(torch.float32)
            entry = entries.get(module_name)
            if entry is None:
                entry = _ImatrixEntry(torch.zeros(flat.shape[-1], device=flat.device))
                entries[module_name] = entry
            entry.sum2 += flat.square().sum(dim=0)
            entry.count += int(flat.shape[0])

        return _hook

    for name, module in modules.items():
        handles.append(module.register_forward_pre_hook(_make_hook(name)))

    try:
        with torch.no_grad():
            for batch in log.progress(
                calibration_batches,
                "imatrix calibration",
                total=len(calibration_batches),
            ):
                batch = {key: value.to(device) for key, value in batch.items()}
                model(**batch)
    finally:
        for handle in handles:
            handle.remove()

    imatrix: dict[str, torch.Tensor] = {}
    skipped: list[str] = []
    for name in modules:
        entry = entries.get(name)
        if entry is None or entry.count <= 0:
            skipped.append(name)
            continue
        imatrix[name] = (entry.sum2 / float(entry.count)).clamp_min(eps).detach()

    return imatrix, {
        "enabled": True,
        "module_count": len(modules),
        "collected_count": len(imatrix),
        "missing_modules": skipped[:50],
        "missing_count": len(skipped),
        "calibration_batches": len(calibration_batches),
    }


def _select_llama_k_modules(
    model: Any,
    *,
    config: dict[str, Any],
    except_layers: list[str],
) -> list[tuple[str, torch.nn.Module]]:
    selected = filter_named_modules(
        iter_named_linear_modules(model),
        exclude=set(except_layers),
    )
    selected_by_name = dict(selected)

    extra_patterns = {str(pattern) for pattern in (config.get("extra_weight_module_patterns") or [])}
    if not extra_patterns:
        return selected

    include = resolve_included_module_names(config)
    exclude = resolve_excluded_module_names(config, exclude_lm_head_default=False)
    for name, module in model.named_modules():
        if not name or name in selected_by_name:
            continue
        if not is_included_module_name(name, include):
            continue
        if is_excluded_module_name(name, exclude):
            continue
        if not is_included_module_name(name, extra_patterns):
            continue
        weight = getattr(module, "weight", None)
        if isinstance(weight, torch.nn.Parameter):
            weight = weight.data
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            continue
        selected.append((name, module))
        selected_by_name[name] = module

    return selected


def _collect_awq_preconditioner(
    *,
    model: Any,
    module_groups: list[dict[str, Any]],
    name_by_module: dict[int, str],
    calibration_batches: list[dict[str, Any]],
    device: str,
    awq_cfg: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    try:
        from qlip_algorithms.quantization.awq import AWQ
    except ImportError as exc:  # pragma: no cover - exercised in container
        raise RuntimeError("QLIP AWQ is required for llama_k AWQ preconditioning.") from exc
    from torch.nn.utils import parametrize

    linears_by_name: dict[str, torch.nn.Linear] = {}
    skipped_non_linear: list[str] = []
    managers: list[Any] = []
    original_weights: dict[str, torch.Tensor] = {}
    group_meta: list[dict[str, Any]] = []

    try:
        for group in module_groups:
            group_modules: list[torch.nn.Linear] = []
            module_names = list((group.get("schedule") or {}).get("module_names") or [])
            for index, module in enumerate(group["modules"]):
                name = module_names[index] if index < len(module_names) else name_by_module.get(id(module), "")
                if not isinstance(module, torch.nn.Linear):
                    if name:
                        skipped_non_linear.append(name)
                    continue
                group_modules.append(module)
                linears_by_name[name] = module
                original_weights.setdefault(name, module.weight.detach().clone())

            if not group_modules:
                continue

            group_config = group["config"]
            setup_result = AWQ.setup_modules(
                modules=group_modules,
                weights_scheme=_coerce_quant_scheme(group_config["weights_scheme"]),
                weights_granularity=_coerce_quant_granularity(group_config["weights_granularity"]),
                activations_scheme=None,
                activations_granularity=group_config.get("activations_granularity", "per-batch"),
                quantization_mode="static",
                calibration_iterations=len(calibration_batches),
                n_grid=int(awq_cfg.get("n_grid", 20)),
                max_cached_batches=int(awq_cfg.get("max_cached_batches", 16)),
                need_sync=bool(awq_cfg.get("need_sync", False)),
            )
            managers_dict = setup_result[0]
            if not isinstance(managers_dict, dict):
                raise TypeError("AWQ.setup_modules must return a managers dict.")
            for manager in managers_dict.values():
                if manager is not None:
                    managers.append(manager)
            group_meta.append(
                {
                    "name": group["name"],
                    "count": len(group_modules),
                    "weights_n_bit": int(group_config["weights_scheme"]["n_bit"]),
                }
            )

        with torch.no_grad():
            for batch in log.progress(
                calibration_batches,
                "awq preconditioner calibration",
                total=len(calibration_batches),
            ):
                batch = {key: value.to(device) for key, value in batch.items()}
                model(**batch)

        scales: dict[str, torch.Tensor] = {}
        missing_scales: list[str] = []
        for name, module in linears_by_name.items():
            input_adapter = getattr(module, "input_adapter", None)
            scale = getattr(input_adapter, "equalization_scale", None)
            if not isinstance(scale, torch.Tensor):
                missing_scales.append(name)
                continue
            scales[name] = scale.detach().to(torch.float32).cpu()
    finally:
        for manager in managers:
            remove = getattr(manager, "remove", None)
            if callable(remove):
                try:
                    remove(leave_parametrized=False)
                except TypeError:
                    remove()
        for module in linears_by_name.values():
            handle = getattr(module, "_awq_auto_hook_handle", None)
            if handle is not None:
                try:
                    handle.remove()
                except Exception:
                    pass
                module._awq_auto_hook_handle = None
            if parametrize.is_parametrized(module, "weight"):
                parametrize.remove_parametrizations(module, "weight", leave_parametrized=False)
        for name, original in original_weights.items():
            module = linears_by_name.get(name)
            if module is None:
                continue
            with torch.no_grad():
                module.weight.copy_(original.to(device=module.weight.device, dtype=module.weight.dtype))

    return scales, {
        "enabled": True,
        "method": "awq",
        "module_count": len(linears_by_name),
        "collected_count": len(scales),
        "missing_modules": missing_scales[:50],
        "missing_count": len(missing_scales),
        "skipped_non_linear_modules": skipped_non_linear[:50],
        "skipped_non_linear_count": len(skipped_non_linear),
        "calibration_batches": len(calibration_batches),
        "n_grid": int(awq_cfg.get("n_grid", 20)),
        "max_cached_batches": int(awq_cfg.get("max_cached_batches", 16)),
        "module_groups": group_meta,
    }


def _coerce_quant_scheme(scheme: Any) -> Any:
    if scheme is None or not isinstance(scheme, dict):
        return scheme
    from qlip.quantization.qconfigs import QuantScheme

    return QuantScheme(
        str(scheme["type"]),
        int(scheme["n_bit"]),
        bool(scheme["symmetric"]),
    )


def _coerce_quant_granularity(granularity: Any) -> Any:
    if not isinstance(granularity, dict):
        return granularity
    from qlip.quantization.qconfigs import QuantGranularity

    return QuantGranularity(
        str(granularity["type"]),
        int(granularity.get("axis", 0)),
        int(granularity.get("block_size", 64)),
    )


def _quantize_module_groups(
    *,
    module_groups: list[dict[str, Any]],
    name_by_module: dict[int, str],
    imatrix_data: dict[str, torch.Tensor],
    use_imatrix: bool,
    awq_scales: dict[str, torch.Tensor],
    k_cfg: dict[str, Any],
) -> dict[str, Any]:
    row_chunk_size = int(k_cfg.get("row_chunk_size", 128))
    n_steps = int(k_cfg.get("n_steps", 16))
    scale_quantization = bool(k_cfg.get("scale_quantization", True))
    superblock_size = (
        int(k_cfg.get("superblock_size", 256) or 256) if scale_quantization else None
    )
    side_q_bits = int(k_cfg.get("side_q_bits", 6))
    if scale_quantization:
        _validate_side_q_bits(side_q_bits)
    weight_mode = str(k_cfg.get("weight_mode", "llama"))

    records: list[dict[str, Any]] = []
    total_params = 0
    quantized_modules = 0

    for group in module_groups:
        group_config = group["config"]
        weights_scheme = group_config["weights_scheme"]
        weights_granularity = group_config["weights_granularity"]
        n_bit = int(weights_scheme["n_bit"])
        symmetric = bool(weights_scheme.get("symmetric", False))
        block_size = _resolve_block_size(weights_granularity)
        module_names = list((group.get("schedule") or {}).get("module_names") or [])

        for index, module in enumerate(log.progress(group["modules"], f"quantize {group['name']}")):
            name = module_names[index] if index < len(module_names) else name_by_module.get(id(module), "")
            weight = getattr(module, "weight", None)
            if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
                continue
            importance = imatrix_data.get(name) if use_imatrix else None
            awq_scale = awq_scales.get(name)
            quant_weight = weight.detach()
            if awq_scale is not None:
                quant_weight, importance, inverse_awq_scale = _apply_awq_preconditioner(
                    module_name=name,
                    weight=quant_weight,
                    importance=importance,
                    scale=awq_scale,
                )
            else:
                inverse_awq_scale = None
            quantized = quantize_weight_llama_k(
                quant_weight,
                n_bit=n_bit,
                block_size=block_size,
                symmetric=symmetric,
                importance=importance,
                n_steps=n_steps,
                scale_quantization=scale_quantization,
                superblock_size=superblock_size,
                side_q_bits=side_q_bits,
                row_chunk_size=row_chunk_size,
                weight_mode=weight_mode,
            )
            if inverse_awq_scale is not None:
                quantized = quantized * inverse_awq_scale
            with torch.no_grad():
                weight.copy_(quantized.to(device=weight.device, dtype=weight.dtype))
            quantized_modules += 1
            total_params += int(weight.numel())
            records.append(
                {
                    "name": name,
                    "shape": list(weight.shape),
                    "n_bit": n_bit,
                    "symmetric": symmetric,
                    "block_size": block_size,
                    "used_imatrix": importance is not None,
                    "awq_preconditioned": awq_scale is not None,
                }
            )

    return {
        "fit": "qkx3" if not k_cfg.get("fit") else str(k_cfg["fit"]),
        "weight_mode": weight_mode,
        "n_steps": n_steps,
        "scale_quantization": scale_quantization,
        "superblock_size": superblock_size,
        "side_q_bits": side_q_bits if scale_quantization else None,
        "row_chunk_size": row_chunk_size,
        "quantized_modules": quantized_modules,
        "quantized_parameters": total_params,
        "modules": records,
    }


def _apply_awq_preconditioner(
    *,
    module_name: str,
    weight: torch.Tensor,
    importance: torch.Tensor | None,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    if scale.ndim != 1:
        scale = scale.reshape(-1)
    if int(scale.numel()) != int(weight.shape[1]):
        raise RuntimeError(
            "AWQ preconditioner scale shape does not match Linear input dimension for "
            f"{module_name}: scale={tuple(scale.shape)} weight={tuple(weight.shape)}"
        )
    if torch.any(scale == 0):
        raise RuntimeError(f"AWQ preconditioner scale contains zeros for {module_name}.")
    scale = scale.to(device=weight.device, dtype=torch.float32)
    scale_view = scale.to(dtype=weight.dtype).view(1, -1)
    scaled_weight = weight * scale_view
    adjusted_importance = None
    if importance is not None:
        adjusted_importance = importance.to(device=weight.device, dtype=torch.float32) / scale.square()
    inverse_scale = (1.0 / scale).to(device=weight.device, dtype=weight.dtype).view(1, -1)
    return scaled_weight, adjusted_importance, inverse_scale


def _resolve_block_size(granularity: Any) -> int:
    if isinstance(granularity, dict):
        block_size = int(granularity.get("block_size", 64))
    else:
        block_size = int(getattr(granularity, "block_size", 64))
    if block_size <= 0:
        raise ValueError(f"llama_k block_size must be positive, got {block_size}.")
    return block_size


def quantize_weight_llama_k(
    weight: torch.Tensor,
    *,
    n_bit: int,
    block_size: int,
    symmetric: bool,
    importance: torch.Tensor | None,
    n_steps: int = 16,
    scale_quantization: bool = True,
    superblock_size: int | None = 256,
    side_q_bits: int = 6,
    row_chunk_size: int = 128,
    weight_mode: str = "llama",
) -> torch.Tensor:
    if weight.ndim != 2:
        raise ValueError(f"llama_k expects 2D Linear weights, got shape {tuple(weight.shape)}.")
    if n_bit < 2 or n_bit > 8:
        raise ValueError(f"llama_k supports 2..8 bit integer weights, got {n_bit}.")
    if scale_quantization:
        _validate_side_q_bits(side_q_bits)
        resolved_superblock_size = int(superblock_size or 256)
        if resolved_superblock_size <= 0:
            raise ValueError(f"superblock_size must be positive, got {resolved_superblock_size}.")
        if resolved_superblock_size % block_size != 0:
            raise ValueError(
                "superblock_size must be divisible by block_size, got "
                f"{resolved_superblock_size}/{block_size}."
            )
    else:
        resolved_superblock_size = block_size

    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    padded_in = _round_up(in_features, resolved_superblock_size if scale_quantization else block_size)
    if importance is not None and int(importance.numel()) != in_features:
        raise ValueError(
            f"imatrix size mismatch: got {int(importance.numel())}, expected {in_features}."
        )

    output_chunks: list[torch.Tensor] = []
    for row_start in range(0, out_features, row_chunk_size):
        row_end = min(out_features, row_start + row_chunk_size)
        chunk = weight[row_start:row_end].to(torch.float32)
        if padded_in != in_features:
            pad = torch.zeros(
                (chunk.shape[0], padded_in - in_features),
                device=chunk.device,
                dtype=chunk.dtype,
            )
            chunk = torch.cat([chunk, pad], dim=1)

        if importance is not None:
            imp = importance.to(device=chunk.device, dtype=torch.float32)
            if padded_in != in_features:
                imp = torch.cat(
                    [
                        imp,
                        torch.ones(padded_in - in_features, device=chunk.device, dtype=imp.dtype),
                    ]
                )
        else:
            imp = None

        if symmetric:
            dequant = _quantize_symmetric_blocks(
                chunk,
                n_bit=n_bit,
                block_size=block_size,
                importance=imp,
                n_steps=n_steps,
                scale_quantization=scale_quantization,
                superblock_size=resolved_superblock_size,
                side_q_bits=side_q_bits,
                weight_mode=weight_mode,
            )
        else:
            dequant = _quantize_affine_blocks(
                chunk,
                n_bit=n_bit,
                block_size=block_size,
                importance=imp,
                n_steps=n_steps,
                scale_quantization=scale_quantization,
                superblock_size=resolved_superblock_size,
                side_q_bits=side_q_bits,
                weight_mode=weight_mode,
            )
        output_chunks.append(dequant[:, :in_features].to(dtype=weight.dtype))
    return torch.cat(output_chunks, dim=0)


def quantize_weight_llama_k_with_payload(
    weight: torch.Tensor,
    *,
    n_bit: int,
    block_size: int,
    symmetric: bool,
    importance: torch.Tensor | None,
    n_steps: int = 16,
    scale_quantization: bool = True,
    superblock_size: int | None = 256,
    side_q_bits: int = 6,
    row_chunk_size: int = 128,
    weight_mode: str = "llama",
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Quantize a 2D weight and keep the unpacked codes/side-channel state.

    This is intentionally a training/checkpoint payload, not a final compact
    GGUF byte layout. It preserves the components needed to fine-tune side
    scales and to later emit a real packed format without re-inferring codes
    from dequantized weights.
    """

    if weight.ndim != 2:
        raise ValueError(f"llama_k expects 2D Linear weights, got shape {tuple(weight.shape)}.")
    if n_bit < 2 or n_bit > 8:
        raise ValueError(f"llama_k supports 2..8 bit integer weights, got {n_bit}.")
    if scale_quantization:
        _validate_side_q_bits(side_q_bits)
        resolved_superblock_size = int(superblock_size or 256)
        if resolved_superblock_size <= 0:
            raise ValueError(f"superblock_size must be positive, got {resolved_superblock_size}.")
        if resolved_superblock_size % block_size != 0:
            raise ValueError(
                "superblock_size must be divisible by block_size, got "
                f"{resolved_superblock_size}/{block_size}."
            )
    else:
        resolved_superblock_size = block_size

    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    padded_in = _round_up(in_features, resolved_superblock_size if scale_quantization else block_size)
    if importance is not None and int(importance.numel()) != in_features:
        raise ValueError(
            f"imatrix size mismatch: got {int(importance.numel())}, expected {in_features}."
        )

    output_chunks: list[torch.Tensor] = []
    code_chunks: list[torch.Tensor] = []
    scale_q_chunks: list[torch.Tensor] = []
    scale_d_chunks: list[torch.Tensor] = []
    min_q_chunks: list[torch.Tensor] = []
    min_d_chunks: list[torch.Tensor] = []
    group_scale_chunks: list[torch.Tensor] = []
    group_min_chunks: list[torch.Tensor] = []

    for row_start in range(0, out_features, row_chunk_size):
        row_end = min(out_features, row_start + row_chunk_size)
        chunk = weight[row_start:row_end].to(torch.float32)
        if padded_in != in_features:
            pad = torch.zeros(
                (chunk.shape[0], padded_in - in_features),
                device=chunk.device,
                dtype=chunk.dtype,
            )
            chunk = torch.cat([chunk, pad], dim=1)

        if importance is not None:
            imp = importance.to(device=chunk.device, dtype=torch.float32)
            if padded_in != in_features:
                imp = torch.cat(
                    [
                        imp,
                        torch.ones(padded_in - in_features, device=chunk.device, dtype=imp.dtype),
                    ]
                )
        else:
            imp = None

        if symmetric:
            dequant, payload = _quantize_symmetric_blocks_with_payload(
                chunk,
                n_bit=n_bit,
                block_size=block_size,
                importance=imp,
                n_steps=n_steps,
                scale_quantization=scale_quantization,
                superblock_size=resolved_superblock_size,
                side_q_bits=side_q_bits,
                weight_mode=weight_mode,
            )
        else:
            dequant, payload = _quantize_affine_blocks_with_payload(
                chunk,
                n_bit=n_bit,
                block_size=block_size,
                importance=imp,
                n_steps=n_steps,
                scale_quantization=scale_quantization,
                superblock_size=resolved_superblock_size,
                side_q_bits=side_q_bits,
                weight_mode=weight_mode,
            )
        output_chunks.append(dequant[:, :in_features].to(dtype=weight.dtype))
        code_chunks.append(payload["codes"].detach().cpu())
        group_scale_chunks.append(payload["group_scales"].detach().cpu())
        if "group_mins" in payload:
            group_min_chunks.append(payload["group_mins"].detach().cpu())
        if "scale_q" in payload:
            scale_q_chunks.append(payload["scale_q"].detach().cpu())
            scale_d_chunks.append(payload["scale_d"].detach().cpu())
        if "min_q" in payload:
            min_q_chunks.append(payload["min_q"].detach().cpu())
            min_d_chunks.append(payload["min_d"].detach().cpu())

    packed_payload: dict[str, Any] = {
        "format": "torsionquant_llama_k_weight_v1",
        "shape": (out_features, in_features),
        "padded_in_features": padded_in,
        "n_bit": int(n_bit),
        "block_size": int(block_size),
        "symmetric": bool(symmetric),
        "scale_quantization": bool(scale_quantization),
        "superblock_size": int(resolved_superblock_size),
        "side_q_bits": int(side_q_bits) if scale_quantization else None,
        "weight_mode": str(weight_mode),
        "codes": torch.cat(code_chunks, dim=0).contiguous(),
        "group_scales": torch.cat(group_scale_chunks, dim=0).contiguous(),
    }
    if group_min_chunks:
        packed_payload["group_mins"] = torch.cat(group_min_chunks, dim=0).contiguous()
    if scale_q_chunks:
        packed_payload["scale_q"] = torch.cat(scale_q_chunks, dim=0).contiguous()
        packed_payload["scale_d"] = torch.cat(scale_d_chunks, dim=0).contiguous()
    if min_q_chunks:
        packed_payload["min_q"] = torch.cat(min_q_chunks, dim=0).contiguous()
        packed_payload["min_d"] = torch.cat(min_d_chunks, dim=0).contiguous()
    return torch.cat(output_chunks, dim=0), packed_payload


def quantize_llama_k_group_params(
    *,
    scales: torch.Tensor,
    mins: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    groups_per_super: int,
    side_q_bits: int = 6,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Quantize per-group scale/min side channels with llama-k style metadata.

    ``scales`` and optional ``mins`` are shaped as ``[rows, groups]``. The
    returned tensors are dequantized fp32/fp16-like values suitable for fake
    quantization that matches the compressed side-channel precision.
    """

    if scales.ndim != 2:
        raise ValueError(f"Expected 2D scales, got {tuple(scales.shape)}.")
    _validate_side_q_bits(side_q_bits)
    if weights is None:
        weights = torch.ones_like(scales)
    else:
        weights = weights.to(device=scales.device, dtype=scales.dtype)
    if weights.shape != scales.shape:
        raise ValueError(
            "llama-k side-channel weights shape mismatch: "
            f"{tuple(weights.shape)} vs {tuple(scales.shape)}."
        )
    if mins is None:
        return _quantize_symmetric_scales(
            scales=scales,
            groups_per_super=groups_per_super,
        )
    if mins.shape != scales.shape:
        raise ValueError(
            f"llama-k side-channel mins shape mismatch: {tuple(mins.shape)} vs {tuple(scales.shape)}."
        )
    return _quantize_affine_scale_min(
        scales=scales,
        mins=mins.to(device=scales.device, dtype=scales.dtype),
        weights=weights,
        groups_per_super=groups_per_super,
        side_q_bits=side_q_bits,
    )


def _quantize_affine_blocks_with_payload(
    matrix: torch.Tensor,
    *,
    n_bit: int,
    block_size: int,
    importance: torch.Tensor | None,
    n_steps: int,
    scale_quantization: bool,
    superblock_size: int,
    side_q_bits: int,
    weight_mode: str,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    qmax = (1 << n_bit) - 1
    rows, in_features = matrix.shape
    blocks = matrix.reshape(rows, in_features // block_size, block_size)
    weights = _make_block_weights(blocks, importance, block_size=block_size, weight_mode=weight_mode)
    codes, scales, mins = _make_qkx3_quants(
        blocks,
        weights,
        qmax=qmax,
        n_steps=n_steps,
    )
    payload: dict[str, torch.Tensor] = {
        "codes": codes.round().clamp(0, qmax).to(torch.uint8),
    }
    if scale_quantization:
        groups_per_super = superblock_size // block_size
        scales, mins, side_payload = _quantize_affine_scale_min_with_payload(
            scales=scales,
            mins=mins,
            weights=weights.sum(dim=-1),
            groups_per_super=groups_per_super,
            side_q_bits=side_q_bits,
        )
        payload.update(side_payload)
    codes = torch.round((blocks + mins.unsqueeze(-1)) / scales.unsqueeze(-1).clamp_min(1.0e-30))
    codes = codes.clamp(0, qmax)
    payload["codes"] = codes.to(torch.uint8)
    payload["group_scales"] = scales
    payload["group_mins"] = mins
    return (codes * scales.unsqueeze(-1) - mins.unsqueeze(-1)).reshape_as(matrix), payload


def _quantize_symmetric_blocks_with_payload(
    matrix: torch.Tensor,
    *,
    n_bit: int,
    block_size: int,
    importance: torch.Tensor | None,
    n_steps: int,
    scale_quantization: bool,
    superblock_size: int,
    side_q_bits: int,
    weight_mode: str,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    qmax = 1 << (n_bit - 1)
    rows, in_features = matrix.shape
    blocks = matrix.reshape(rows, in_features // block_size, block_size)
    weights = _make_block_weights(blocks, importance, block_size=block_size, weight_mode=weight_mode)
    codes, scales = _make_qx_quants(blocks, weights, qmax=qmax, n_steps=n_steps)
    payload: dict[str, torch.Tensor] = {}
    if scale_quantization:
        groups_per_super = superblock_size // block_size
        scales, side_payload = _quantize_symmetric_scales_with_payload(
            scales=scales,
            groups_per_super=groups_per_super,
        )
        payload.update(side_payload)
    codes = torch.round(blocks / _clamp_abs_min(scales.unsqueeze(-1), 1.0e-30))
    codes = codes.clamp(-qmax, qmax - 1)
    payload["codes"] = codes.to(torch.int8)
    payload["group_scales"] = scales
    return (codes * scales.unsqueeze(-1)).reshape_as(matrix), payload


def _quantize_affine_blocks(
    matrix: torch.Tensor,
    *,
    n_bit: int,
    block_size: int,
    importance: torch.Tensor | None,
    n_steps: int,
    scale_quantization: bool,
    superblock_size: int,
    side_q_bits: int,
    weight_mode: str,
) -> torch.Tensor:
    qmax = (1 << n_bit) - 1
    rows, in_features = matrix.shape
    blocks = matrix.reshape(rows, in_features // block_size, block_size)
    weights = _make_block_weights(blocks, importance, block_size=block_size, weight_mode=weight_mode)
    codes, scales, mins = _make_qkx3_quants(
        blocks,
        weights,
        qmax=qmax,
        n_steps=n_steps,
    )
    if scale_quantization:
        groups_per_super = superblock_size // block_size
        scales, mins = _quantize_affine_scale_min(
            scales=scales,
            mins=mins,
            weights=weights.sum(dim=-1),
            groups_per_super=groups_per_super,
            side_q_bits=side_q_bits,
        )
    codes = torch.round((blocks + mins.unsqueeze(-1)) / scales.unsqueeze(-1).clamp_min(1.0e-30))
    codes = codes.clamp(0, qmax)
    return (codes * scales.unsqueeze(-1) - mins.unsqueeze(-1)).reshape_as(matrix)


def _quantize_symmetric_blocks(
    matrix: torch.Tensor,
    *,
    n_bit: int,
    block_size: int,
    importance: torch.Tensor | None,
    n_steps: int,
    scale_quantization: bool,
    superblock_size: int,
    side_q_bits: int,
    weight_mode: str,
) -> torch.Tensor:
    qmax = 1 << (n_bit - 1)
    rows, in_features = matrix.shape
    blocks = matrix.reshape(rows, in_features // block_size, block_size)
    weights = _make_block_weights(blocks, importance, block_size=block_size, weight_mode=weight_mode)
    codes, scales = _make_qx_quants(blocks, weights, qmax=qmax, n_steps=n_steps)
    if scale_quantization:
        groups_per_super = superblock_size // block_size
        scales = _quantize_symmetric_scales(
            scales=scales,
            groups_per_super=groups_per_super,
        )
    codes = torch.round(blocks / _clamp_abs_min(scales.unsqueeze(-1), 1.0e-30))
    codes = codes.clamp(-qmax, qmax - 1)
    return (codes * scales.unsqueeze(-1)).reshape_as(matrix)


def _make_block_weights(
    blocks: torch.Tensor,
    importance: torch.Tensor | None,
    *,
    block_size: int,
    weight_mode: str,
) -> torch.Tensor:
    if importance is None:
        if weight_mode == "uniform":
            return torch.ones_like(blocks)
        sigma2 = 2.0 * blocks.square().mean(dim=-1, keepdim=True)
        return torch.sqrt(sigma2 + blocks.square()).clamp_min(1.0e-12)

    base = importance.reshape(1, -1, block_size).expand_as(blocks)
    if weight_mode == "imatrix":
        return base.clamp_min(1.0e-12)
    if weight_mode == "uniform":
        return torch.ones_like(blocks)
    sigma2 = 2.0 * blocks.square().mean(dim=-1, keepdim=True)
    return (base * torch.sqrt(sigma2 + blocks.square())).clamp_min(1.0e-12)


def _make_qkx3_quants(
    x: torch.Tensor,
    weights: torch.Tensor,
    *,
    qmax: int,
    n_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_min = torch.minimum(x.amin(dim=-1, keepdim=True), torch.zeros((), device=x.device))
    x_max = x.amax(dim=-1, keepdim=True)
    span = x_max - x_min
    active = span > 1.0e-30
    iscale = torch.where(active, float(qmax) / span.clamp_min(1.0e-30), torch.zeros_like(span))
    codes = torch.round(iscale * (x - x_min)).clamp(0, qmax)
    scale = torch.where(active, 1.0 / iscale.clamp_min(1.0e-30), torch.zeros_like(iscale))
    best_min = x_min
    best_scale = scale
    best_codes = codes
    best_error = (weights * (scale * codes + x_min - x).square()).sum(dim=-1, keepdim=True)

    sum_w = weights.sum(dim=-1, keepdim=True).clamp_min(1.0e-30)
    sum_x = (weights * x).sum(dim=-1, keepdim=True)
    steps = max(0, int(n_steps))
    for idx in range(steps + 1):
        trial_iscale = (-0.9 + 0.05 * idx + float(qmax)) / span.clamp_min(1.0e-30)
        trial_codes = torch.round(trial_iscale * (x - x_min)).clamp(0, qmax)
        sum_l = (weights * trial_codes).sum(dim=-1, keepdim=True)
        sum_l2 = (weights * trial_codes.square()).sum(dim=-1, keepdim=True)
        sum_xl = (weights * trial_codes * x).sum(dim=-1, keepdim=True)
        denom = sum_w * sum_l2 - sum_l.square()
        valid = active & (denom > 1.0e-30)
        trial_scale = (sum_w * sum_xl - sum_x * sum_l) / denom.clamp_min(1.0e-30)
        trial_min = (sum_l2 * sum_x - sum_l * sum_xl) / denom.clamp_min(1.0e-30)
        positive_min = trial_min > 0
        fallback_scale = sum_xl / sum_l2.clamp_min(1.0e-30)
        trial_scale = torch.where(positive_min, fallback_scale, trial_scale)
        trial_min = torch.where(positive_min, torch.zeros_like(trial_min), trial_min)
        trial_error = (
            weights * (trial_scale * trial_codes + trial_min - x).square()
        ).sum(dim=-1, keepdim=True)
        update = valid & (trial_error < best_error)
        best_error = torch.where(update, trial_error, best_error)
        best_scale = torch.where(update, trial_scale, best_scale)
        best_min = torch.where(update, trial_min, best_min)
        best_codes = torch.where(update, trial_codes, best_codes)

    return best_codes, best_scale.squeeze(-1).clamp_min(0), (-best_min).squeeze(-1).clamp_min(0)


def _make_qx_quants(
    x: torch.Tensor,
    weights: torch.Tensor,
    *,
    qmax: int,
    n_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    abs_x = x.abs()
    max_idx = abs_x.argmax(dim=-1, keepdim=True)
    signed_max = x.gather(-1, max_idx)
    active = signed_max.abs() > 1.0e-30

    def _candidate(offset: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        denom = _clamp_abs_min(signed_max, 1.0e-30)
        iscale = -(float(qmax) + offset) / denom
        codes = torch.round(iscale * x).clamp(-qmax, qmax - 1)
        sum_lx = (weights * x * codes).sum(dim=-1, keepdim=True)
        sum_l2 = (weights * codes.square()).sum(dim=-1, keepdim=True)
        scale = sum_lx / sum_l2.clamp_min(1.0e-30)
        score = scale * sum_lx
        return codes, scale, score

    best_codes, best_scale, best_score = _candidate(0.0)
    steps = max(0, int(n_steps))
    for idx in range(-steps, steps + 1):
        if idx == 0:
            continue
        codes, scale, score = _candidate(0.1 * idx)
        update = active & (score > best_score)
        best_codes = torch.where(update, codes, best_codes)
        best_scale = torch.where(update, scale, best_scale)
        best_score = torch.where(update, score, best_score)
    best_scale = torch.where(active, best_scale, torch.zeros_like(best_scale))
    return best_codes, best_scale.squeeze(-1)


def _quantize_affine_scale_min(
    *,
    scales: torch.Tensor,
    mins: torch.Tensor,
    weights: torch.Tensor,
    groups_per_super: int,
    side_q_bits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, groups = scales.shape
    if groups % groups_per_super != 0:
        raise ValueError(f"group count {groups} is not divisible by {groups_per_super}.")
    qmax = _side_qmax(side_q_bits)
    shape = (rows, groups // groups_per_super, groups_per_super)
    scale_q, scale_d = _make_qp_quants(scales.reshape(shape), weights.reshape(shape), qmax=qmax)
    min_q, min_d = _make_qp_quants(mins.reshape(shape), weights.reshape(shape), qmax=qmax)
    scale_d = scale_d.to(torch.bfloat16).float()
    min_d = min_d.to(torch.bfloat16).float()
    return (
        (scale_q * scale_d.unsqueeze(-1)).reshape_as(scales).clamp_min(0),
        (min_q * min_d.unsqueeze(-1)).reshape_as(mins).clamp_min(0),
    )


def _quantize_affine_scale_min_with_payload(
    *,
    scales: torch.Tensor,
    mins: torch.Tensor,
    weights: torch.Tensor,
    groups_per_super: int,
    side_q_bits: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    rows, groups = scales.shape
    if groups % groups_per_super != 0:
        raise ValueError(f"group count {groups} is not divisible by {groups_per_super}.")
    qmax = _side_qmax(side_q_bits)
    shape = (rows, groups // groups_per_super, groups_per_super)
    scale_q, scale_d = _make_qp_quants(scales.reshape(shape), weights.reshape(shape), qmax=qmax)
    min_q, min_d = _make_qp_quants(mins.reshape(shape), weights.reshape(shape), qmax=qmax)
    scale_d = scale_d.to(torch.bfloat16).float()
    min_d = min_d.to(torch.bfloat16).float()
    scale_dequant = (scale_q * scale_d.unsqueeze(-1)).reshape_as(scales).clamp_min(0)
    min_dequant = (min_q * min_d.unsqueeze(-1)).reshape_as(mins).clamp_min(0)
    return scale_dequant, min_dequant, {
        "scale_q": scale_q.to(torch.uint8).contiguous(),
        "scale_d": scale_d.squeeze(-1).to(torch.bfloat16).contiguous(),
        "min_q": min_q.to(torch.uint8).contiguous(),
        "min_d": min_d.squeeze(-1).to(torch.bfloat16).contiguous(),
        "side_q_bits": torch.tensor(int(side_q_bits), dtype=torch.int16),
    }


def _make_qp_quants(
    x: torch.Tensor,
    weights: torch.Tensor,
    *,
    qmax: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_x = x.amax(dim=-1, keepdim=True)
    active = max_x > 1.0e-30
    best_iscale = torch.where(active, float(qmax) / max_x.clamp_min(1.0e-30), torch.zeros_like(max_x))
    best_codes = torch.round(best_iscale * x).clamp(0, qmax)
    best_scale = torch.where(active, 1.0 / best_iscale.clamp_min(1.0e-30), torch.zeros_like(best_iscale))
    best_error = (weights * (x - best_scale * best_codes).square()).sum(dim=-1, keepdim=True)

    for idx in range(-4, 5):
        if idx == 0:
            continue
        trial_iscale = (0.1 * idx + float(qmax)) / max_x.clamp_min(1.0e-30)
        trial_codes = torch.round(trial_iscale * x).clamp(0, qmax)
        trial_scale = 1.0 / trial_iscale.clamp_min(1.0e-30)
        trial_error = (weights * (x - trial_scale * trial_codes).square()).sum(
            dim=-1,
            keepdim=True,
        )
        update = active & (trial_error < best_error)
        best_error = torch.where(update, trial_error, best_error)
        best_iscale = torch.where(update, trial_iscale, best_iscale)
        best_codes = torch.where(update, trial_codes, best_codes)

    codes = torch.round(best_iscale * x).clamp(0, qmax)
    sum_lx = (weights * x * codes).sum(dim=-1)
    sum_l2 = (weights * codes.square()).sum(dim=-1)
    scale = torch.where(sum_l2 > 1.0e-30, sum_lx / sum_l2.clamp_min(1.0e-30), torch.zeros_like(sum_l2))
    return codes, scale


def _quantize_symmetric_scales(
    *,
    scales: torch.Tensor,
    groups_per_super: int,
) -> torch.Tensor:
    rows, groups = scales.shape
    if groups % groups_per_super != 0:
        raise ValueError(f"group count {groups} is not divisible by {groups_per_super}.")
    shaped = scales.reshape(rows, groups // groups_per_super, groups_per_super)
    abs_scales = shaped.abs()
    max_idx = abs_scales.argmax(dim=-1, keepdim=True)
    max_scale = shaped.gather(-1, max_idx)
    active = max_scale.abs() > 1.0e-30
    iscale = -128.0 / _clamp_abs_min(max_scale, 1.0e-30)
    q = torch.round(iscale * shaped).clamp(-128, 127)
    d = torch.where(active, 1.0 / _clamp_abs_min(iscale, 1.0e-30), torch.zeros_like(iscale))
    d = d.to(torch.bfloat16).float()
    return (q * d).reshape_as(scales)


def _quantize_symmetric_scales_with_payload(
    *,
    scales: torch.Tensor,
    groups_per_super: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    rows, groups = scales.shape
    if groups % groups_per_super != 0:
        raise ValueError(f"group count {groups} is not divisible by {groups_per_super}.")
    shaped = scales.reshape(rows, groups // groups_per_super, groups_per_super)
    abs_scales = shaped.abs()
    max_idx = abs_scales.argmax(dim=-1, keepdim=True)
    max_scale = shaped.gather(-1, max_idx)
    active = max_scale.abs() > 1.0e-30
    iscale = -128.0 / _clamp_abs_min(max_scale, 1.0e-30)
    q = torch.round(iscale * shaped).clamp(-128, 127)
    d = torch.where(active, 1.0 / _clamp_abs_min(iscale, 1.0e-30), torch.zeros_like(iscale))
    d = d.to(torch.bfloat16).float()
    return (q * d).reshape_as(scales), {
        "scale_q": q.to(torch.int8).contiguous(),
        "scale_d": d.squeeze(-1).to(torch.bfloat16).contiguous(),
    }


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def _validate_side_q_bits(side_q_bits: int) -> None:
    if int(side_q_bits) < 1 or int(side_q_bits) > 8:
        raise ValueError(f"side_q_bits must be in [1, 8], got {side_q_bits}.")


def _side_qmax(side_q_bits: int) -> int:
    _validate_side_q_bits(side_q_bits)
    return (1 << int(side_q_bits)) - 1


def _clamp_abs_min(tensor: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.where(
        tensor >= 0,
        tensor.clamp_min(eps),
        tensor.clamp_max(-eps),
    )
