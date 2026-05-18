"""Standalone OBR execution for one transformer layer."""

from __future__ import annotations

import copy
import fnmatch
import gc
import time
from dataclasses import dataclass
from typing import Any

import torch

from .config import StandaloneConfig
from .obr import OBRWrapper
from .quantization import WeightQuantizer


SEQUENTIAL_GROUPS = [
    ["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"],
    ["self_attn.o_proj"],
    ["mlp.up_proj", "mlp.gate_proj"],
    ["mlp.down_proj"],
]


@dataclass(frozen=True)
class LayerRunnerOptions:
    selected_groups: set[int]
    selected_modules: set[str] | None = None
    compare_samples: int = 0
    forward_batch_size: int = 1
    profile_stdout: bool = False


@torch.no_grad()
def run_layer_obr(
    base_layer: torch.nn.Module,
    inps: torch.Tensor,
    cache: dict[str, torch.Tensor | None],
    config: StandaloneConfig,
    device: torch.device,
    *,
    label: str,
    backend_runner,
    options: LayerRunnerOptions,
    kfac_output_curvature_diag_by_module: dict[str, torch.Tensor] | None = None,
    kfac_output_curvature_by_module: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
    """Compress a single layer with the standalone OBR backend."""

    layer = copy.deepcopy(base_layer).to(device)
    reference_layer = copy.deepcopy(base_layer).to(device)
    layer.eval()
    reference_layer.eval()

    result: dict[str, object] = {"label": label, "groups": []}
    use_qep = float(config.compression.qep_alpha) != 0.0

    total_start = time.perf_counter()
    for group_index, group_names in enumerate(SEQUENTIAL_GROUPS):
        if group_index not in options.selected_groups:
            continue
        names = _filter_group_modules(group_names, options.selected_modules)
        if not names:
            continue

        wrappers: dict[str, OBRWrapper] = {}
        target_inputs: dict[str, torch.Tensor] = {}
        handles = []
        reference_handles = []
        for module_name in names:
            module = resolve_module(layer, module_name)
            wrapper = OBRWrapper(module)
            wrapper.quantizer = configure_weight_quantizer(config, module_name)
            wrapper.name = module_name
            if (
                kfac_output_curvature_diag_by_module is not None
                and module_name in kfac_output_curvature_diag_by_module
            ):
                wrapper.kfac_output_curvature_diag = kfac_output_curvature_diag_by_module[
                    module_name
                ]
            if (
                kfac_output_curvature_by_module is not None
                and module_name in kfac_output_curvature_by_module
            ):
                wrapper.kfac_output_curvature = kfac_output_curvature_by_module[module_name]
            wrappers[module_name] = wrapper

            def capture_target(_, inp, _out, module_name=module_name):
                target_inputs[module_name] = inp[0].data

            def add_batch(_, inp, out, module_name=module_name):
                wrappers[module_name].add_batch(
                    inp[0].data,
                    out.data,
                    target_inp=target_inputs.get(module_name) if use_qep else None,
                )

            handles.append(module.register_forward_hook(add_batch))
            if use_qep:
                reference_module = resolve_module(reference_layer, module_name)
                reference_handles.append(reference_module.register_forward_hook(capture_target))

        sync_device(device)
        collect_start = time.perf_counter()
        for sample_idx in range(config.calibration.nsamples):
            target_inputs.clear()
            sample = inps[sample_idx].unsqueeze(0)
            kwargs = layer_kwargs(cache, 1)
            if use_qep:
                reference_layer(sample, **kwargs)
            layer(sample, **kwargs)
        sync_device(device)
        collect_s = time.perf_counter() - collect_start

        for handle in handles:
            handle.remove()
        for handle in reference_handles:
            handle.remove()

        module_results = []
        solve_start = time.perf_counter()
        for module_name, wrapper in wrappers.items():
            module_start = time.perf_counter()
            backend_runner(wrapper, config.backend, **obr_kwargs(config))
            sync_device(device)
            method_s = time.perf_counter() - module_start
            module_result = {"module": module_name, "method_s": method_s}
            if hasattr(wrapper, "kfac_output_curvature_diag"):
                module_result["kfac_output_curvature_diag"] = _tensor_summary(
                    wrapper.kfac_output_curvature_diag
                )
            if hasattr(wrapper, "kfac_output_curvature"):
                module_result["kfac_output_curvature"] = _output_curvature_summary(
                    wrapper.kfac_output_curvature
                )
            module_results.append(module_result)
            wrapper.free()
        sync_device(device)
        solve_s = time.perf_counter() - solve_start

        if options.profile_stdout:
            print(
                "OBR_STANDALONE_ONE_BLOCK "
                f"label={label} group={group_index} modules={','.join(names)} "
                f"collect_s={collect_s:.6f} solve_s={solve_s:.6f}",
                flush=True,
            )
        result["groups"].append(
            {
                "group_index": group_index,
                "modules": names,
                "collect_s": collect_s,
                "solve_s": solve_s,
                "module_results": module_results,
            }
        )

    output_vs_fp = compare_layer_outputs(
        reference_layer,
        layer,
        inps,
        cache,
        device,
        compare_samples=options.compare_samples,
        forward_batch_size=options.forward_batch_size,
    )
    state = floating_state_dict(layer)
    result["solve_s"] = sum(float(group["solve_s"]) for group in result["groups"])
    result["collect_s"] = sum(float(group["collect_s"]) for group in result["groups"])
    result["total_s"] = time.perf_counter() - total_start
    result["output_vs_fp"] = output_vs_fp
    result["module_sparsity"] = module_sparsity(layer)

    layer = layer.cpu()
    reference_layer = reference_layer.cpu()
    del layer
    del reference_layer
    cleanup_memory()
    return result, state


def _tensor_summary(tensor: torch.Tensor) -> dict[str, float]:
    values = tensor.detach().float()
    return {
        "min": float(values.min().item()),
        "max": float(values.max().item()),
        "mean": float(values.mean().item()),
        "numel": float(values.numel()),
    }


def _matrix_summary(tensor: torch.Tensor) -> dict[str, float]:
    values = tensor.detach().float()
    diag = values.diagonal()
    return {
        "min": float(values.min().item()),
        "max": float(values.max().item()),
        "mean": float(values.mean().item()),
        "diag_min": float(diag.min().item()),
        "diag_max": float(diag.max().item()),
        "diag_mean": float(diag.mean().item()),
        "numel": float(values.numel()),
    }


def _output_curvature_summary(curvature: torch.Tensor | str) -> dict[str, float | str]:
    if isinstance(curvature, torch.Tensor):
        return _matrix_summary(curvature)
    return {"kind": str(curvature)}


def obr_kwargs(config: StandaloneConfig) -> dict[str, object]:
    sparsity_ratio = config.compression.sparsity_ratio
    if sparsity_ratio is None:
        sparsity_ratio = 0.5
    return {
        "percdamp": config.compression.percdamp,
        "sparsity_ratio": sparsity_ratio,
        "prune_n": config.compression.prune_n,
        "prune_m": config.compression.prune_m,
        "obr_alpha": config.compression.obr_alpha,
        "obr_alpha_final": config.compression.obr_alpha_final,
        "obr_rtn": config.compression.obr_rtn,
        "split_mode": "retained",
        "gptq_quant_mode": config.compression.gptq_quant_mode,
        "permutation_mode": config.compression.permutation,
        "permutation_reverse": config.compression.permutation_reverse,
        "quant_fit_mode": config.compression.quant_fit_mode,
        "qep_alpha": config.compression.qep_alpha,
        "pruning_only": config.compression.pruning_only,
        "prune_score_mode": config.compression.prune_score,
        "ria_alpha": config.compression.ria_alpha,
        "debug_sync": config.compression.debug_sync,
    }


def module_weight_spec(config: StandaloneConfig, module_name: str) -> dict[str, Any]:
    specs = config.compression.module_weight_specs or {}
    spec: dict[str, Any] = {}
    if module_name in specs:
        spec = dict(specs[module_name])
    else:
        module_lower = module_name.lower()
        for pattern, pattern_spec in specs.items():
            if fnmatch.fnmatchcase(module_lower, str(pattern).lower()):
                spec = dict(pattern_spec)

    granularity = spec.get("granularity") if isinstance(spec.get("granularity"), dict) else {}
    bits = int(spec.get("n_bit", spec.get("bits", spec.get("w_bits", config.compression.w_bits))))
    symmetric = bool(
        spec.get(
            "symmetric",
            spec.get("sym", spec.get("w_symmetric", config.compression.w_symmetric)),
        )
    )
    group_size = int(
        spec.get(
            "group_size",
            spec.get(
                "block_size",
                granularity.get("block_size", config.compression.w_groupsize),
            ),
        )
    )
    return {
        "n_bit": bits,
        "symmetric": symmetric,
        "group_size": group_size,
    }


def configure_weight_quantizer(config: StandaloneConfig, module_name: str) -> WeightQuantizer:
    spec = module_weight_spec(config, module_name)
    quantizer = WeightQuantizer()
    quantizer.configure(
        spec["n_bit"],
        perchannel=True,
        sym=spec["symmetric"],
        mse=config.compression.w_clip,
        weight_groupsize=spec["group_size"],
    )
    return quantizer


@torch.no_grad()
def compare_layer_outputs(
    left_layer: torch.nn.Module,
    right_layer: torch.nn.Module,
    inps: torch.Tensor,
    cache: dict[str, torch.Tensor | None],
    device: torch.device,
    *,
    compare_samples: int = 0,
    forward_batch_size: int = 1,
) -> dict[str, float]:
    left_layer.eval()
    right_layer.eval()
    total = inps.shape[0]
    if compare_samples > 0:
        total = min(total, compare_samples)
    batch_size = max(1, forward_batch_size)

    sq_sum = 0.0
    ref_sq_sum = 0.0
    abs_sum = 0.0
    max_abs = 0.0
    count = 0
    start = time.perf_counter()
    for begin in range(0, total, batch_size):
        end = min(begin + batch_size, total)
        kwargs = layer_kwargs(cache, end - begin)
        left = left_layer(inps[begin:end], **kwargs)[0]
        right = right_layer(inps[begin:end], **kwargs)[0]
        diff = left.float() - right.float()
        sq_sum += diff.pow(2).sum().item()
        ref_sq_sum += left.float().pow(2).sum().item()
        abs_sum += diff.abs().sum().item()
        max_abs = max(max_abs, diff.abs().max().item())
        count += diff.numel()
    sync_device(device)
    mse = sq_sum / max(count, 1)
    relative_mse = sq_sum / max(ref_sq_sum, torch.finfo(torch.float32).eps)
    return {
        "samples": float(total),
        "numel": float(count),
        "mse": mse,
        "rmse": mse**0.5,
        "relative_mse": relative_mse,
        "relative_rmse": relative_mse**0.5,
        "mae": abs_sum / max(count, 1),
        "max_abs": max_abs,
        "seconds": time.perf_counter() - start,
    }


def layer_kwargs(cache: dict[str, torch.Tensor | None], batch_size: int) -> dict[str, torch.Tensor]:
    kwargs = {}
    attention_mask = expand_batch_tensor(cache.get("attention_mask"), batch_size)
    position_ids = expand_batch_tensor(cache.get("position_ids"), batch_size)
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    if position_ids is not None:
        kwargs["position_ids"] = position_ids
    return kwargs


def expand_batch_tensor(tensor: torch.Tensor | None, batch_size: int) -> torch.Tensor | None:
    if tensor is None or tensor.ndim == 0 or tensor.shape[0] == batch_size:
        return tensor
    if tensor.shape[0] == 1:
        return tensor.expand((batch_size,) + tuple(tensor.shape[1:]))
    return tensor


def resolve_module(layer: torch.nn.Module, name: str) -> torch.nn.Module:
    module = layer
    for part in name.split("."):
        module = getattr(module, part)
    return module


def selected_group_indices(raw: str) -> set[int]:
    if not raw:
        return set(range(len(SEQUENTIAL_GROUPS)))
    groups = {int(item.strip()) for item in raw.split(",") if item.strip()}
    unknown = sorted(group for group in groups if group < 0 or group >= len(SEQUENTIAL_GROUPS))
    if unknown:
        raise ValueError(f"Unknown group indices: {unknown}")
    return groups


def selected_module_names(raw: str) -> set[str] | None:
    if not raw:
        return None
    known = {name for group in SEQUENTIAL_GROUPS for name in group}
    modules = {item.strip() for item in raw.split(",") if item.strip()}
    unknown = sorted(modules - known)
    if unknown:
        raise ValueError(f"Unknown module names: {unknown}")
    return modules


def floating_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
        if torch.is_floating_point(value)
    }


def module_sparsity(layer: torch.nn.Module) -> dict[str, float]:
    sparsity = {}
    for group in SEQUENTIAL_GROUPS:
        for name in group:
            weight = resolve_module(layer, name).weight.detach()
            sparsity[name] = float((weight == 0).float().mean().item())
    return sparsity


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def cleanup_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _filter_group_modules(group_names: list[str], selected_modules: set[str] | None) -> list[str]:
    if selected_modules is None:
        return list(group_names)
    return [name for name in group_names if name in selected_modules]
