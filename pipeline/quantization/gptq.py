from __future__ import annotations

import gc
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
    get_named_module,
    iter_named_linear_modules,
    is_excluded_module_name,
    is_included_module_name,
    resolve_excluded_module_names,
    resolve_included_module_names,
    validate_protected_module_selection,
)


SEQUENTIAL_LAYER_GROUPS = [
    ("attn_kvq", ["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"]),
    ("attn_out", ["self_attn.o_proj"]),
    ("mlp_gate_up", ["mlp.up_proj", "mlp.gate_proj"]),
    ("mlp_down", ["mlp.down_proj"]),
]


@dataclass
class _HessianStats:
    hessian: torch.Tensor | None = None
    samples: int = 0


@dataclass(frozen=True)
class _LayerInputSample:
    hidden_state: torch.Tensor
    args_tail: tuple[Any, ...]
    kwargs: dict[str, Any]


class _StopForward(Exception):
    pass


class _WeightQuantizer:
    """Standalone OBR-derived groupwise weight quantizer used by GPTQ."""

    def __init__(self) -> None:
        self.bits = 16
        self.sym = True
        self.mse = False
        self.norm = 2.4
        self.grid = 100
        self.maxshrink = 0.8
        self.weight_groupsize = -1
        self.maxq = torch.tensor(0)
        self.scale = torch.zeros(1)
        self.zero = torch.zeros(1)

    def configure(
        self,
        *,
        bits: int,
        sym: bool,
        mse: bool = False,
        norm: float = 2.4,
        grid: int = 100,
        maxshrink: float = 0.8,
        weight_groupsize: int = -1,
    ) -> None:
        self.bits = int(bits)
        self.sym = bool(sym)
        self.mse = bool(mse)
        self.norm = float(norm)
        self.grid = int(grid)
        self.maxshrink = float(maxshrink)
        self.weight_groupsize = int(weight_groupsize)
        if self.sym:
            self.maxq = torch.tensor(2 ** (self.bits - 1) - 1)
        else:
            self.maxq = torch.tensor(2**self.bits - 1)

    def find_params(self, x: torch.Tensor) -> None:
        if self.bits == 16:
            return
        if x.ndim != 2:
            raise ValueError(f"GPTQ weight quantizer expects a 2D tensor, got {tuple(x.shape)}.")
        if self.weight_groupsize <= 0:
            self._find_params_per_row(x)
            return
        if x.shape[-1] % self.weight_groupsize != 0:
            raise ValueError(
                "GPTQ groupwise quantization requires in_features divisible by group size: "
                f"{x.shape[-1]} / {self.weight_groupsize}."
            )
        self._find_params_groupwise(x)

    def fake_quantize(self, x: torch.Tensor) -> torch.Tensor:
        x_dtype = x.dtype
        if self.bits >= 16:
            return x
        scale = self.scale.to(x.device)
        if self.sym:
            maxq = self.maxq.to(x.device)
            q = torch.clamp(torch.round(x / scale), -(maxq + 1), maxq)
            return (scale * q).to(x_dtype)
        zero = self.zero.to(x.device)
        maxq = self.maxq.to(x.device)
        q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
        return (scale * (q - zero)).to(x_dtype)

    def _find_params_groupwise(self, x: torch.Tensor) -> None:
        init_shape = x.shape
        x_grouped = x.reshape(
            x.shape[-2],
            x.shape[-1] // self.weight_groupsize,
            self.weight_groupsize,
        )
        xmax = torch.amax(x_grouped, dim=-1, keepdim=True)
        xmin = torch.amin(x_grouped, dim=-1, keepdim=True)

        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax).clamp(min=1.0e-5)
            scale = xmax / self.maxq.to(x.device)
            zero = torch.zeros_like(scale)
        else:
            empty = (xmin == 0) & (xmax == 0)
            xmin = torch.where(empty, torch.full_like(xmin, -1), xmin)
            xmax = torch.where(empty, torch.full_like(xmax, +1), xmax)
            scale = (xmax - xmin).clamp(min=1.0e-5) / self.maxq.to(x.device)
            zero = torch.round(-xmin / scale)

        scale = scale.repeat(1, 1, self.weight_groupsize)
        zero = zero.repeat(1, 1, self.weight_groupsize)
        if self.mse:
            scale, zero = self._shrink_groupwise(x_grouped, xmin, xmax, scale, zero)

        self.scale = scale.reshape(init_shape)
        self.zero = zero.reshape(init_shape)

    def _find_params_per_row(self, x: torch.Tensor) -> None:
        dev = x.device
        flat = x.flatten(1)
        tmp = torch.zeros(flat.shape[0], device=dev)
        xmin = torch.minimum(flat.min(1)[0], tmp)
        xmax = torch.maximum(flat.max(1)[0], tmp)
        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax).clamp(min=1.0e-5)
            self.scale = (xmax / self.maxq.to(dev)).reshape(-1, 1)
            self.zero = torch.zeros_like(self.scale)
        else:
            empty = (xmin == 0) & (xmax == 0)
            xmin = torch.where(empty, torch.full_like(xmin, -1), xmin)
            xmax = torch.where(empty, torch.full_like(xmax, +1), xmax)
            scale = (xmax - xmin).clamp(min=1.0e-5) / self.maxq.to(dev)
            self.scale = scale.reshape(-1, 1)
            self.zero = torch.round(-xmin / scale).reshape(-1, 1)

    def _shrink_groupwise(
        self,
        x_grouped: torch.Tensor,
        xmin: torch.Tensor,
        xmax: torch.Tensor,
        scale: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        best = torch.full(
            [x_grouped.shape[0], x_grouped.shape[1]],
            float("inf"),
            device=x_grouped.device,
            dtype=x_grouped.dtype,
        )
        best_scale = scale
        best_zero = zero
        maxq = self.maxq.to(x_grouped.device)
        for idx in range(int(self.maxshrink * self.grid)):
            shrink = 1 - idx / self.grid
            xmin1 = shrink * xmin
            xmax1 = shrink * xmax
            if self.sym:
                scale1 = (xmax1 / maxq).repeat(1, 1, self.weight_groupsize)
                zero1 = torch.zeros_like(scale1)
                q = torch.clamp(torch.round(x_grouped / scale1), -(maxq + 1), maxq)
                dequant = scale1 * q
            else:
                scale1 = ((xmax1 - xmin1) / maxq).repeat(1, 1, self.weight_groupsize)
                zero1 = torch.round(-xmin1 / ((xmax1 - xmin1) / maxq)).repeat(
                    1,
                    1,
                    self.weight_groupsize,
                )
                q = torch.clamp(torch.round(x_grouped / scale1) + zero1, 0, maxq)
                dequant = scale1 * (q - zero1)
            err = (dequant - x_grouped).abs().pow(self.norm).sum(dim=-1)
            update = err < best
            if torch.any(update):
                best = torch.where(update, err, best)
                best_scale = torch.where(update.unsqueeze(-1), scale1, best_scale)
                best_zero = torch.where(update.unsqueeze(-1), zero1, best_zero)
        return best_scale, best_zero


def describe_gptq_quantization(config: dict[str, Any]) -> str:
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
    gptq_cfg = config.get("gptq") or {}
    group_text = "sequential" if bool(gptq_cfg.get("sequential_groups", True)) else "single-pass"
    return f"{bit_text}  |  GPTQ materialized layerwise {group_text}"


def run_gptq_quantization(
    model: Any,
    config: dict[str, Any],
    calibration_batches: list[dict[str, Any]],
    device: str,
) -> tuple[Any, dict[str, Any]]:
    if not is_weights_only_config(config):
        raise ValueError("torch/gptq currently supports weights-only quantization.")
    if not calibration_batches:
        raise ValueError("torch/gptq requires calibration batches.")

    weights_cfg = config["weights"]
    activations_cfg = resolve_activation_config(config)
    except_layers = resolve_excluded_linear_layer_names(model, config)
    selected_modules = _select_gptq_modules(model, config=config, except_layers=except_layers)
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
    config_by_name = _build_config_by_name(
        selected_modules=selected_modules,
        default_config=shared_kwargs,
        module_groups=module_groups,
    )

    layers_prefix, layers = _resolve_decoder_layers(model)
    selected_by_name = dict(selected_modules)
    linears_by_name = {
        name: module
        for name, module in selected_by_name.items()
        if isinstance(module, torch.nn.Linear)
    }

    gptq_cfg = config.get("gptq") or {}
    blocksize = int(gptq_cfg.get("blocksize", 128))
    percdamp = float(gptq_cfg.get("percdamp", 0.01))
    mse = bool(gptq_cfg.get("mse", False))
    hessian_device = str(gptq_cfg.get("hessian_device", "module"))
    cache_device = str(gptq_cfg.get("cache_device", "cpu"))
    rtn_row_chunk_size = int(gptq_cfg.get("rtn_row_chunk_size", 128))
    sequential_groups = bool(gptq_cfg.get("sequential_groups", True))

    records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    total_params = 0

    layer_owned_names = {
        name
        for name in linears_by_name
        if _is_under_decoder_layers(name, layers_prefix)
    }
    extra_names = [
        name
        for name in selected_by_name
        if name not in layer_owned_names
    ]
    for name in log.progress(extra_names, "gptq rtn fallback weights"):
        module = selected_by_name[name]
        weight = getattr(module, "weight", None)
        if isinstance(weight, torch.nn.Parameter):
            weight = weight.data
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            skipped.append({"name": name, "reason": "missing_2d_weight"})
            continue
        quant_info = _rtn_quantize_weight_inplace(
            weight=weight,
            module_config=config_by_name[name],
            mse=mse,
            row_chunk_size=rtn_row_chunk_size,
        )
        total_params += int(weight.numel())
        records.append(
            {
                "name": name,
                "shape": list(weight.shape),
                "method": "rtn_fallback",
                **quant_info,
            }
        )

    previous_use_cache = _set_model_use_cache(model, False)
    try:
        layer_samples = _capture_decoder_inputs(
            model=model,
            first_layer=layers[0],
            calibration_batches=calibration_batches,
            device=device,
            cache_device=cache_device,
        )
    finally:
        _restore_model_use_cache(model, previous_use_cache)

    initial_capture_count = len(layer_samples)
    hessian_forward_count = 0
    propagation_forward_count = 0
    for layer_index, _layer in enumerate(log.progress(layers, "gptq layers")):
        layer_prefix = f"{layers_prefix}.{layer_index}"
        layer_linears = {
            name: linears_by_name[name]
            for name in sorted(layer_owned_names)
            if name.startswith(layer_prefix + ".")
        }
        if layer_linears:
            for group_name, group_names in _ordered_layer_groups(
                layer_prefix=layer_prefix,
                module_names=layer_linears.keys(),
                sequential_groups=sequential_groups,
            ):
                collectors = _collect_layer_hessians(
                    layer=_layer,
                    modules={name: layer_linears[name] for name in group_names},
                    device=device,
                    samples=layer_samples,
                    hessian_device=hessian_device,
                    progress_label=f"gptq calibration L{layer_index} {group_name}",
                )
                hessian_forward_count += len(layer_samples)
                for name in group_names:
                    module = layer_linears[name]
                    stats = collectors.get(name)
                    if stats is None or stats.hessian is None or stats.samples <= 0:
                        skipped.append({"name": name, "reason": "missing_hessian"})
                        continue
                    weight = module.weight
                    qweight, quant_info = quantize_weight_gptq(
                        weight,
                        hessian=stats.hessian,
                        samples=stats.samples,
                        module_config=config_by_name[name],
                        blocksize=blocksize,
                        percdamp=percdamp,
                        mse=mse,
                    )
                    with torch.no_grad():
                        weight.copy_(qweight.to(device=weight.device, dtype=weight.dtype))
                    total_params += int(weight.numel())
                    records.append(
                        {
                            "name": name,
                            "shape": list(weight.shape),
                            "method": "gptq",
                            "group": group_name,
                            "samples": stats.samples,
                            **quant_info,
                        }
                    )
                _cleanup_memory()
        layer_samples = _propagate_layer_samples(
            layer=_layer,
            samples=layer_samples,
            device=device,
            cache_device=cache_device,
            progress_label=f"gptq propagate L{layer_index}",
        )
        propagation_forward_count += len(layer_samples)
        _cleanup_memory()

    meta: dict[str, Any] = {
        "backend": "torch",
        "method": "gptq",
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
        "calibration_iterations": len(calibration_batches),
        "model_preflight": preflight_meta,
        "gptq": {
            "blocksize": blocksize,
            "percdamp": percdamp,
            "mse": mse,
            "hessian_device": hessian_device,
            "cache_device": cache_device,
            "rtn_row_chunk_size": rtn_row_chunk_size,
            "sequential_groups": sequential_groups,
            "calibration_mode": "decoder_layer_cache",
            "initial_decoder_input_captures": initial_capture_count,
            "hessian_layer_forwards": hessian_forward_count,
            "propagation_layer_forwards": propagation_forward_count,
            "quantized_modules": len(records),
            "quantized_parameters": total_params,
            "skipped_modules": skipped[:50],
            "skipped_count": len(skipped),
            "modules": records,
        },
    }
    if schedule_meta is not None:
        meta["weight_schedule"] = schedule_meta
    if selection_guard["protected_module_patterns"]:
        meta["selection_guard"] = selection_guard
    return model, meta


def quantize_weight_gptq(
    weight: torch.Tensor,
    *,
    hessian: torch.Tensor,
    samples: int,
    module_config: dict[str, Any],
    blocksize: int,
    percdamp: float,
    mse: bool,
) -> tuple[torch.Tensor, dict[str, Any]]:
    weights_scheme = module_config["weights_scheme"]
    n_bit = int(weights_scheme["n_bit"])
    symmetric = bool(weights_scheme.get("symmetric", True))
    block_size = _resolve_block_size(module_config["weights_granularity"])
    if n_bit >= 16:
        return weight.detach().clone(), {
            "n_bit": n_bit,
            "symmetric": symmetric,
            "block_size": block_size,
            "damp": 0.0,
        }

    W = weight.detach().to(torch.float32).clone()
    H = (hessian.to(device=W.device, dtype=torch.float32) / max(samples, 1)).clone()
    if H.shape != (W.shape[1], W.shape[1]):
        raise ValueError(
            "GPTQ Hessian shape mismatch: "
            f"got {tuple(H.shape)}, expected {(W.shape[1], W.shape[1])}."
        )

    diag = torch.diag(H)
    dead = diag <= 0
    if torch.any(dead):
        H[dead, dead] = 1.0
        W[:, dead] = 0.0
    live_diag = torch.diag(H)
    damp = float(percdamp) * float(live_diag.mean().item())
    Hinv = _inverse_hessian_cholesky(H, damp)

    quantizer = _make_quantizer(
        weight=W,
        n_bit=n_bit,
        symmetric=symmetric,
        block_size=block_size,
        mse=mse,
    )
    quantized = _gptq_quantize_with_params(
        W,
        quantizer=quantizer,
        hessian_inverse_chol=Hinv,
        blocksize=blocksize,
    )
    return quantized.to(dtype=weight.dtype), {
        "n_bit": n_bit,
        "symmetric": symmetric,
        "block_size": block_size,
        "damp": damp,
        "dead_columns": int(dead.sum().item()),
    }


def _rtn_quantize_weight_inplace(
    *,
    weight: torch.Tensor,
    module_config: dict[str, Any],
    mse: bool,
    row_chunk_size: int,
) -> dict[str, Any]:
    weights_scheme = module_config["weights_scheme"]
    n_bit = int(weights_scheme["n_bit"])
    symmetric = bool(weights_scheme.get("symmetric", True))
    block_size = _resolve_block_size(module_config["weights_granularity"])
    resolved_row_chunk_size = max(1, int(row_chunk_size))
    if n_bit < 16:
        with torch.no_grad():
            for row_start in range(0, int(weight.shape[0]), resolved_row_chunk_size):
                row_end = min(int(weight.shape[0]), row_start + resolved_row_chunk_size)
                chunk = weight[row_start:row_end].detach().to(torch.float32)
                quantizer = _make_quantizer(
                    weight=chunk,
                    n_bit=n_bit,
                    symmetric=symmetric,
                    block_size=block_size,
                    mse=mse,
                )
                quantized = quantizer.fake_quantize(chunk)
                weight[row_start:row_end].copy_(
                    quantized.to(device=weight.device, dtype=weight.dtype)
                )
                del chunk, quantized, quantizer
    return {
        "n_bit": n_bit,
        "symmetric": symmetric,
        "block_size": block_size,
        "row_chunk_size": resolved_row_chunk_size,
    }


def _make_quantizer(
    *,
    weight: torch.Tensor,
    n_bit: int,
    symmetric: bool,
    block_size: int,
    mse: bool,
) -> _WeightQuantizer:
    quantizer = _WeightQuantizer()
    quantizer.configure(
        bits=n_bit,
        sym=symmetric,
        mse=mse,
        weight_groupsize=block_size,
    )
    quantizer.find_params(weight)
    return quantizer


def _gptq_quantize_with_params(
    W: torch.Tensor,
    *,
    quantizer: _WeightQuantizer,
    hessian_inverse_chol: torch.Tensor,
    blocksize: int,
) -> torch.Tensor:
    columns = W.shape[1]
    row_count = W.shape[0]
    scale_matrix = _rowwise_param_matrix(quantizer.scale, row_count, W.device)
    zero_matrix = _rowwise_param_matrix(quantizer.zero, row_count, W.device)
    maxq = quantizer.maxq.to(W.device)

    Q = torch.zeros_like(W)
    W_work = W.clone()
    Hinv = hessian_inverse_chol.to(device=W.device, dtype=torch.float32)
    for i1 in range(0, columns, blocksize):
        i2 = min(i1 + blocksize, columns)
        count = i2 - i1
        W1 = W_work[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        for i in range(count):
            col_idx = i1 + i
            w = W1[:, i]
            d = Hinv1[i, i].clamp_min(1.0e-12)
            q = _quantize_column_with_params(
                quantizer,
                w,
                col_idx,
                scale_matrix,
                zero_matrix,
                maxq,
            )
            Q1[:, i] = q
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1

        Q[:, i1:i2] = Q1
        W_work[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
    return Q


def _quantize_column_with_params(
    quantizer: _WeightQuantizer,
    w: torch.Tensor,
    col_idx: int,
    scale_matrix: torch.Tensor,
    zero_matrix: torch.Tensor,
    maxq: torch.Tensor,
) -> torch.Tensor:
    scale = _column_param(scale_matrix, col_idx)
    if quantizer.sym:
        q = torch.clamp(torch.round(w / scale), -(maxq + 1), maxq)
        return (scale * q).to(w.dtype)
    zero = _column_param(zero_matrix, col_idx)
    q = torch.clamp(torch.round(w / scale) + zero, 0, maxq)
    return (scale * (q - zero)).to(w.dtype)


def _inverse_hessian_cholesky(H: torch.Tensor, damp: float) -> torch.Tensor:
    diag = torch.arange(H.shape[0], device=H.device)
    base = H.clone()
    last_error: Exception | None = None
    for multiplier in (1.0, 10.0, 100.0, 1000.0):
        trial = base.clone()
        trial[diag, diag] += float(damp) * multiplier
        try:
            chol = torch.linalg.cholesky(trial)
            inv = torch.cholesky_inverse(chol)
            return torch.linalg.cholesky(inv, upper=True)
        except RuntimeError as exc:
            last_error = exc
    raise RuntimeError("GPTQ Hessian Cholesky failed after damp escalation.") from last_error


def _rowwise_param_matrix(param: torch.Tensor, row_count: int, device: torch.device) -> torch.Tensor:
    param = param.to(device)
    if param.numel() == 1:
        return param.reshape(1, 1).expand(row_count, 1)
    return param.reshape(row_count, -1)


def _column_param(param_matrix: torch.Tensor, col_idx: int) -> torch.Tensor:
    if param_matrix.shape[1] == 1:
        return param_matrix[:, 0]
    return param_matrix[:, col_idx]


def _capture_decoder_inputs(
    *,
    model: Any,
    first_layer: torch.nn.Module,
    calibration_batches: list[dict[str, Any]],
    device: str,
    cache_device: str,
) -> list[_LayerInputSample]:
    samples: list[_LayerInputSample] = []

    def _save_sample(args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if not args or not isinstance(args[0], torch.Tensor):
            raise RuntimeError("GPTQ first decoder layer did not receive tensor hidden_states.")
        hidden_state = _detach_cache_value(args[0], cache_device=cache_device)
        if not isinstance(hidden_state, torch.Tensor):
            raise RuntimeError("GPTQ could not cache first decoder layer hidden_states.")
        kwargs = _sanitize_layer_kwargs(kwargs)
        samples.append(
            _LayerInputSample(
                hidden_state=hidden_state,
                args_tail=tuple(
                    _detach_cache_value(value, cache_device=cache_device)
                    for value in args[1:]
                ),
                kwargs={
                    key: _detach_cache_value(value, cache_device=cache_device)
                    for key, value in kwargs.items()
                },
            )
        )

    def _hook_with_kwargs(
        _module: torch.nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        _save_sample(args, kwargs)
        raise _StopForward

    def _hook_without_kwargs(_module: torch.nn.Module, args: tuple[Any, ...]) -> None:
        _save_sample(args, {})
        raise _StopForward

    try:
        handle = first_layer.register_forward_pre_hook(_hook_with_kwargs, with_kwargs=True)
    except TypeError:  # pragma: no cover - older PyTorch fallback
        handle = first_layer.register_forward_pre_hook(_hook_without_kwargs)

    try:
        with torch.no_grad():
            for batch in log.progress(
                calibration_batches,
                "gptq capture decoder inputs",
                total=len(calibration_batches),
            ):
                batch = {key: value.to(device) for key, value in batch.items()}
                try:
                    model(**batch)
                except _StopForward:
                    continue
                raise RuntimeError("GPTQ first decoder layer hook was not reached.")
    finally:
        handle.remove()

    if len(samples) != len(calibration_batches):
        raise RuntimeError(
            "GPTQ decoder input capture count mismatch: "
            f"{len(samples)} / {len(calibration_batches)}."
        )
    return samples


def _collect_layer_hessians(
    *,
    layer: torch.nn.Module,
    modules: dict[str, torch.nn.Linear],
    device: str,
    samples: list[_LayerInputSample],
    hessian_device: str,
    progress_label: str,
) -> dict[str, _HessianStats]:
    stats = {name: _HessianStats() for name in modules}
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
            flat = x.detach().reshape(-1, x.shape[-1])
            target_device = flat.device if hessian_device == "module" else torch.device(hessian_device)
            flat = flat.to(device=target_device, dtype=torch.float32)
            entry = stats[module_name]
            if entry.hessian is None:
                entry.hessian = torch.zeros(
                    (flat.shape[-1], flat.shape[-1]),
                    device=flat.device,
                    dtype=torch.float32,
                )
            entry.hessian.addmm_(flat.t(), flat)
            entry.samples += int(flat.shape[0])

        return _hook

    for name, module in modules.items():
        handles.append(module.register_forward_pre_hook(_make_hook(name)))

    try:
        with torch.no_grad():
            for sample in log.progress(
                samples,
                progress_label,
                total=len(samples),
            ):
                output = _forward_layer_sample(layer, sample, device=device)
                del output
    finally:
        for handle in handles:
            handle.remove()
    return stats


def _propagate_layer_samples(
    *,
    layer: torch.nn.Module,
    samples: list[_LayerInputSample],
    device: str,
    cache_device: str,
    progress_label: str,
) -> list[_LayerInputSample]:
    next_samples: list[_LayerInputSample] = []
    with torch.no_grad():
        for sample in log.progress(samples, progress_label, total=len(samples)):
            output = _forward_layer_sample(layer, sample, device=device)
            hidden_state = _extract_layer_hidden_state(output)
            cached_hidden = _detach_cache_value(hidden_state, cache_device=cache_device)
            if not isinstance(cached_hidden, torch.Tensor):
                raise RuntimeError("GPTQ could not cache propagated decoder hidden_states.")
            next_samples.append(
                _LayerInputSample(
                    hidden_state=cached_hidden,
                    args_tail=sample.args_tail,
                    kwargs=sample.kwargs,
                )
            )
    return next_samples


def _sanitize_layer_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for key, value in kwargs.items():
        key_lower = key.lower()
        if key_lower == "use_cache":
            clean[key] = False
        elif key_lower in {"past_key_value", "past_key_values", "layer_past"}:
            clean[key] = None
        elif "cache" in key_lower and key_lower != "cache_position":
            clean[key] = None
        else:
            clean[key] = value
    return clean


def _forward_layer_sample(
    layer: torch.nn.Module,
    sample: _LayerInputSample,
    *,
    device: str,
) -> Any:
    hidden_state = sample.hidden_state.to(device)
    args_tail = tuple(_move_cache_value(value, device=device) for value in sample.args_tail)
    kwargs = {
        key: _move_cache_value(value, device=device)
        for key, value in sample.kwargs.items()
    }
    return layer(hidden_state, *args_tail, **kwargs)


def _extract_layer_hidden_state(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise RuntimeError(f"GPTQ could not extract hidden_states from layer output {type(output)!r}.")


def _detach_cache_value(value: Any, *, cache_device: str) -> Any:
    if isinstance(value, torch.Tensor):
        target_device = value.device if cache_device == "module" else torch.device(cache_device)
        return value.detach().to(device=target_device).clone()
    if isinstance(value, tuple):
        return tuple(_detach_cache_value(item, cache_device=cache_device) for item in value)
    if isinstance(value, list):
        return [_detach_cache_value(item, cache_device=cache_device) for item in value]
    if isinstance(value, dict):
        return {
            key: _detach_cache_value(item, cache_device=cache_device)
            for key, item in value.items()
        }
    return value


def _move_cache_value(value: Any, *, device: str) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_move_cache_value(item, device=device) for item in value)
    if isinstance(value, list):
        return [_move_cache_value(item, device=device) for item in value]
    if isinstance(value, dict):
        return {
            key: _move_cache_value(item, device=device)
            for key, item in value.items()
        }
    return value


def _set_model_use_cache(model: Any, value: bool) -> bool | None:
    config = getattr(model, "config", None)
    if config is None or not hasattr(config, "use_cache"):
        return None
    previous = bool(getattr(config, "use_cache"))
    setattr(config, "use_cache", bool(value))
    return previous


def _restore_model_use_cache(model: Any, previous: bool | None) -> None:
    if previous is None:
        return
    config = getattr(model, "config", None)
    if config is not None and hasattr(config, "use_cache"):
        setattr(config, "use_cache", previous)


def _select_gptq_modules(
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


def _build_config_by_name(
    *,
    selected_modules: list[tuple[str, Any]],
    default_config: dict[str, Any],
    module_groups: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    config_by_name = {name: dict(default_config) for name, _module in selected_modules}
    for group in module_groups:
        module_names = list((group.get("schedule") or {}).get("module_names") or [])
        for module_name in module_names:
            config_by_name[module_name] = dict(group["config"])
    return config_by_name


def _resolve_decoder_layers(model: Any) -> tuple[str, list[torch.nn.Module]]:
    for prefix in (
        "model.language_model.layers",
        "language_model.layers",
        "model.layers",
        "layers",
    ):
        try:
            layers = get_named_module(model, prefix)
        except AttributeError:
            continue
        if isinstance(layers, torch.nn.ModuleList):
            return prefix, list(layers)
        if isinstance(layers, (list, tuple)) and all(
            isinstance(layer, torch.nn.Module) for layer in layers
        ):
            return prefix, list(layers)
    raise ValueError(
        "torch/gptq could not find decoder layers. Tried model.language_model.layers, "
        "language_model.layers, model.layers, layers."
    )


def _is_under_decoder_layers(name: str, layers_prefix: str) -> bool:
    rest = name.removeprefix(layers_prefix + ".")
    if rest == name:
        return False
    first = rest.split(".", 1)[0]
    return first.isdigit()


def _ordered_layer_groups(
    *,
    layer_prefix: str,
    module_names: Any,
    sequential_groups: bool,
) -> list[tuple[str, list[str]]]:
    names = set(module_names)
    if not sequential_groups:
        return [("all", sorted(names))]

    ordered: list[tuple[str, list[str]]] = []
    assigned: set[str] = set()
    for group_name, suffixes in SEQUENTIAL_LAYER_GROUPS:
        group = [
            f"{layer_prefix}.{suffix}"
            for suffix in suffixes
            if f"{layer_prefix}.{suffix}" in names
        ]
        if group:
            ordered.append((group_name, group))
            assigned.update(group)
    rest = sorted(names - assigned)
    if rest:
        ordered.append(("other", rest))
    return ordered


def _resolve_block_size(granularity: Any) -> int:
    if isinstance(granularity, dict):
        block_size = int(granularity.get("block_size", 64))
    else:
        block_size = int(getattr(granularity, "block_size", 64))
    if block_size <= 0:
        raise ValueError(f"GPTQ block_size must be positive, got {block_size}.")
    return block_size


def _cleanup_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
