from __future__ import annotations

import copy
import gc
import math
from dataclasses import dataclass
from typing import Any

import torch

import pipeline.logging as log
from pipeline.quantization.llama_k import (
    quantize_llama_k_group_params,
    quantize_weight_llama_k,
    quantize_weight_llama_k_with_payload,
)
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
    qep_cross: torch.Tensor | None = None
    samples: float = 0.0
    token_count: int = 0
    sequence_count: int = 0


@dataclass(frozen=True)
class _TokenWeightSample:
    weights: torch.Tensor
    normalizer: float


@dataclass(frozen=True)
class _FisherWeightConfig:
    mc_samples: int = 1
    seed: int = 42
    clip_quantile: float | None = None
    mix_with_token: float = 0.0
    diagnostics: bool = True
    pareto_diagnostics: bool = False
    store_module_summaries: bool = False


@dataclass(frozen=True)
class _QEPConfig:
    alpha: float = 0.0
    reference: str = "layer_fp"

    @property
    def enabled(self) -> bool:
        return self.alpha != 0.0


@dataclass(frozen=True)
class _AsymmetricCalibrationConfig:
    variant: str = "gptq"
    alpha: float = 0.25
    rescomp_alpha: float = 0.25
    rescomp_mode: str = "auto"

    @property
    def enabled(self) -> bool:
        return self.variant in {"gptaq", "gptaq_rescomp"}

    @property
    def rescomp_enabled(self) -> bool:
        return self.variant == "gptaq_rescomp"


@dataclass(frozen=True)
class _OBRQuantCorrectionConfig:
    enabled: bool = False
    alpha: float = 0.5
    beta: float = 0.5
    sweeps: int = 1
    superblock_size: int = 0
    selection: str = "hessian_error"
    sign: str = "auto"
    accept_only_improved: bool = True


@dataclass(frozen=True)
class _OBRQuantOrderConfig:
    enabled: bool = False
    alpha: float = 0.5
    superblock_size: int = 0
    selection: str = "hessian_error"
    direction: str = "high_first"


@dataclass(frozen=True)
class _GPTQGaugeConfig:
    enabled: bool = False
    ffn_hidden_permutation: dict[str, Any] | None = None
    ffn_hidden_scale: dict[str, Any] | None = None
    norm_input_scale: dict[str, Any] | None = None


@dataclass(frozen=True)
class _LayerInputSample:
    hidden_state: torch.Tensor
    args_tail: tuple[Any, ...]
    kwargs: dict[str, Any]
    position_embeddings_by_type: dict[str, Any]
    attention_mask_by_type: dict[str, Any]
    per_layer_inputs: torch.Tensor | None


def _resolve_hessian_aggregation(raw: Any) -> str:
    value = str(raw or "token").lower().replace("-", "_")
    aliases = {
        "uniform": "token",
        "sample_mean": "maca",
        "length_normalized": "maca",
        "fisher": "fisher_emp",
        "fisher_empirical": "fisher_emp",
        "empirical_fisher": "fisher_emp",
        "true_fisher": "fisher_true",
        "fisher_true_scalar": "fisher_true",
        "true_scalar": "fisher_true",
        "predictive_variance_scalar": "fisher_true",
        "fisher_mc": "fisher_true_mc",
        "true_fisher_mc": "fisher_true_mc",
        "mc_fisher": "fisher_true_mc",
        "fisher_empirical_maca": "fisher_emp_maca",
    }
    value = aliases.get(value, value)
    if value not in {
        "token",
        "maca",
        "fisher_emp",
        "fisher_true",
        "fisher_true_mc",
        "fisher_emp_maca",
    }:
        raise ValueError(
            "Unsupported gptq.hessian_aggregation: "
            f"{raw!r}. Use token, maca, fisher_emp, fisher_true, fisher_true_mc, "
            "or fisher_emp_maca."
        )
    return value


def _is_empirical_fisher_hessian_aggregation(value: str) -> bool:
    return value in {"fisher_emp", "fisher_emp_maca"}


def _is_true_fisher_hessian_aggregation(value: str) -> bool:
    return value == "fisher_true"


def _is_true_mc_fisher_hessian_aggregation(value: str) -> bool:
    return value == "fisher_true_mc"


def _uses_module_fisher_weights(value: str) -> bool:
    return _is_empirical_fisher_hessian_aggregation(value) or _is_true_mc_fisher_hessian_aggregation(value)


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
        q = torch.clamp(torch.round(x / scale + zero), 0, maxq)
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
    act_order_text = " + act-order" if _resolve_act_order(gptq_cfg) else ""
    rtn_backend = _resolve_rtn_backend(gptq_cfg)
    rtn_text = "" if rtn_backend == "native" else f" + {rtn_backend}-rtn"
    fallback_rtn_backend = _resolve_fallback_rtn_backend(gptq_cfg)
    fallback_text = (
        ""
        if fallback_rtn_backend == rtn_backend
        else f" + {fallback_rtn_backend}-fallback"
    )
    qep_cfg = _resolve_qep_config(gptq_cfg)
    asym_cfg = _resolve_asymmetric_calibration_config(gptq_cfg)
    qep_text = "" if not qep_cfg.enabled else f" + qep(alpha={qep_cfg.alpha:g})"
    asym_text = ""
    if asym_cfg.variant == "gptaq":
        asym_text = f" + gptaq(alpha={asym_cfg.alpha:g})"
    elif asym_cfg.variant == "gptaq_rescomp":
        asym_text = (
            f" + gptaq(alpha={asym_cfg.alpha:g})"
            f" + rescomp(alpha={asym_cfg.rescomp_alpha:g})"
        )
    obr_order_cfg = _resolve_obr_quant_order_config(gptq_cfg)
    obr_order_text = ""
    if obr_order_cfg.enabled:
        obr_order_text = (
            f" + obr-order(alpha={obr_order_cfg.alpha:g},"
            f" {obr_order_cfg.direction})"
        )
    obr_quant_cfg = _resolve_obr_quant_correction_config(gptq_cfg)
    obr_quant_text = ""
    if obr_quant_cfg.enabled:
        obr_quant_text = (
            f" + obr-quant(alpha={obr_quant_cfg.alpha:g},"
            f" beta={obr_quant_cfg.beta:g}, sweeps={obr_quant_cfg.sweeps})"
        )
    gauge_cfg = _resolve_gptq_gauge_config(gptq_cfg)
    gauge_text = ""
    if gauge_cfg.enabled:
        parts: list[str] = []
        if gauge_cfg.ffn_hidden_permutation is not None:
            parts.append(
                "ffn-perm="
                + str(gauge_cfg.ffn_hidden_permutation.get("kind", "down_col_norm_balanced"))
            )
        if gauge_cfg.ffn_hidden_scale is not None:
            parts.append(
                "ffn-scale="
                + str(gauge_cfg.ffn_hidden_scale.get("kind", "down_col_norm"))
            )
        if gauge_cfg.norm_input_scale is not None:
            parts.append(
                "norm-scale="
                + str(gauge_cfg.norm_input_scale.get("sites", "all"))
            )
        gauge_text = " + gauge(" + ",".join(parts) + ")"
    return (
        f"{bit_text}  |  GPTQ materialized layerwise "
        f"{group_text}{act_order_text}{qep_text}{asym_text}"
        f"{obr_order_text}{obr_quant_text}{gauge_text}{rtn_text}{fallback_text}"
    )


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
    decoder_parent = _resolve_decoder_parent(model, layers_prefix)
    selected_by_name = dict(selected_modules)
    linears_by_name = {
        name: module
        for name, module in selected_by_name.items()
        if isinstance(module, torch.nn.Linear)
    }

    gptq_cfg = config.get("gptq") or {}
    diagnostics_only = bool(gptq_cfg.get("diagnostics_only", False))
    blocksize = int(gptq_cfg.get("blocksize", 128))
    percdamp = float(gptq_cfg.get("percdamp", 0.01))
    mse = bool(gptq_cfg.get("mse", False))
    hessian_device = str(gptq_cfg.get("hessian_device", "module"))
    cache_device = str(gptq_cfg.get("cache_device", "cpu"))
    hessian_aggregation = _resolve_hessian_aggregation(gptq_cfg.get("hessian_aggregation", "token"))
    fisher_weight_cfg = _resolve_fisher_weight_config(
        gptq_cfg,
        hessian_aggregation=hessian_aggregation,
    )
    rtn_row_chunk_size = int(gptq_cfg.get("rtn_row_chunk_size", 128))
    sequential_groups = bool(gptq_cfg.get("sequential_groups", True))
    act_order = _resolve_act_order(gptq_cfg)
    rtn_backend = _resolve_rtn_backend(gptq_cfg)
    fallback_rtn_backend = _resolve_fallback_rtn_backend(gptq_cfg)
    qep_cfg = _resolve_qep_config(gptq_cfg)
    asym_cfg = _resolve_asymmetric_calibration_config(gptq_cfg)
    obr_order_cfg = _resolve_obr_quant_order_config(gptq_cfg)
    obr_quant_cfg = _resolve_obr_quant_correction_config(gptq_cfg)
    gauge_cfg = _resolve_gptq_gauge_config(gptq_cfg)
    k_cfg = _resolve_k_quant_config(config, default_row_chunk_size=rtn_row_chunk_size)
    capture_packed_checkpoint = _resolve_save_packed_checkpoint(config)
    packed_modules: dict[str, Any] = {}

    records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    gauge_records: list[dict[str, Any]] = []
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
    if not diagnostics_only:
        for name in log.progress(extra_names, "gptq rtn fallback weights"):
            module = selected_by_name[name]
            weight = getattr(module, "weight", None)
            if isinstance(weight, torch.nn.Parameter):
                weight = weight.data
            if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
                skipped.append({"name": name, "reason": "missing_2d_weight"})
                continue
            quant_info, packed_payload = _rtn_quantize_weight_inplace(
                weight=weight,
                module_config=config_by_name[name],
                mse=mse,
                row_chunk_size=rtn_row_chunk_size,
                rtn_backend=fallback_rtn_backend,
                k_cfg=k_cfg,
                capture_payload=capture_packed_checkpoint,
            )
            if packed_payload is not None:
                packed_modules[name] = packed_payload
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
            decoder_parent=decoder_parent,
            first_layer=layers[0],
            calibration_batches=calibration_batches,
            device=device,
            cache_device=cache_device,
        )
    finally:
        _restore_model_use_cache(model, previous_use_cache)

    initial_capture_count = len(layer_samples)
    module_fisher_weights: dict[str, list[_TokenWeightSample]] | None = None
    fisher_weight_diagnostics: dict[str, Any] | None = None
    empirical_fisher_backward_count = 0
    true_mc_fisher_backward_count = 0
    true_fisher_weights: list[_TokenWeightSample] | None = None
    true_fisher_forward_count = 0
    if _is_empirical_fisher_hessian_aggregation(hessian_aggregation):
        previous_use_cache = _set_model_use_cache(model, False)
        try:
            module_fisher_weights = _collect_empirical_fisher_weights(
                model=model,
                decoder_parent=decoder_parent,
                layers=layers,
                modules={
                    name: linears_by_name[name]
                    for name in sorted(layer_owned_names)
                },
                samples=layer_samples,
                calibration_batches=calibration_batches,
                device=device,
                cache_device=cache_device,
            )
        finally:
            _restore_model_use_cache(model, previous_use_cache)
        module_fisher_weights, fisher_weight_diagnostics = _postprocess_module_fisher_weights(
            module_fisher_weights,
            config=fisher_weight_cfg,
            kind="empirical_output_grad",
        )
        empirical_fisher_backward_count = len(calibration_batches)
    elif _is_true_mc_fisher_hessian_aggregation(hessian_aggregation):
        previous_use_cache = _set_model_use_cache(model, False)
        try:
            module_fisher_weights = _collect_true_mc_fisher_weights(
                model=model,
                decoder_parent=decoder_parent,
                layers=layers,
                modules={
                    name: linears_by_name[name]
                    for name in sorted(layer_owned_names)
                },
                samples=layer_samples,
                calibration_batches=calibration_batches,
                device=device,
                cache_device=cache_device,
                fisher_cfg=fisher_weight_cfg,
            )
        finally:
            _restore_model_use_cache(model, previous_use_cache)
        module_fisher_weights, fisher_weight_diagnostics = _postprocess_module_fisher_weights(
            module_fisher_weights,
            config=fisher_weight_cfg,
            kind="true_mc_output_grad",
        )
        true_mc_fisher_backward_count = len(calibration_batches) * fisher_weight_cfg.mc_samples
    elif _is_true_fisher_hessian_aggregation(hessian_aggregation):
        previous_use_cache = _set_model_use_cache(model, False)
        try:
            true_fisher_weights = _collect_true_fisher_weights(
                model=model,
                decoder_parent=decoder_parent,
                layers=layers,
                samples=layer_samples,
                calibration_batches=calibration_batches,
                device=device,
                cache_device=cache_device,
            )
        finally:
            _restore_model_use_cache(model, previous_use_cache)
        true_fisher_forward_count = len(calibration_batches)

    if diagnostics_only:
        meta: dict[str, Any] = {
            "backend": "torch",
            "method": "gptq",
            "quantization_mode": "diagnostics_only",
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
                "diagnostics_only": True,
                "blocksize": blocksize,
                "percdamp": percdamp,
                "mse": mse,
                "hessian_device": hessian_device,
                "hessian_aggregation": hessian_aggregation,
                "cache_device": cache_device,
                "rtn_row_chunk_size": rtn_row_chunk_size,
                "rtn_backend": rtn_backend,
                "fallback_rtn_backend": fallback_rtn_backend,
                "sequential_groups": sequential_groups,
                "act_order": act_order,
                "qep": {
                    "enabled": qep_cfg.enabled,
                    "alpha": qep_cfg.alpha,
                    "reference": qep_cfg.reference,
                    "reference_layer_forwards": 0,
                },
                "asymmetric_calibration": {
                    "variant": asym_cfg.variant,
                    "enabled": asym_cfg.enabled,
                    "alpha": asym_cfg.alpha,
                    "rescomp_enabled": asym_cfg.rescomp_enabled,
                    "rescomp_alpha": asym_cfg.rescomp_alpha,
                    "rescomp_mode": _resolve_rescomp_update_mode(
                        asym_cfg.rescomp_mode,
                        int(weights_cfg["n_bit"]),
                    )
                    if asym_cfg.rescomp_enabled
                    else "none",
                    "reference_layer_forwards": 0,
                },
                "obr_quant_order": {
                    "enabled": obr_order_cfg.enabled,
                    "alpha": obr_order_cfg.alpha,
                    "superblock_size": obr_order_cfg.superblock_size,
                    "selection": obr_order_cfg.selection,
                    "direction": obr_order_cfg.direction,
                },
                "obr_quant_correction": {
                    "enabled": obr_quant_cfg.enabled,
                    "alpha": obr_quant_cfg.alpha,
                    "beta": obr_quant_cfg.beta,
                    "sweeps": obr_quant_cfg.sweeps,
                    "superblock_size": obr_quant_cfg.superblock_size,
                    "selection": obr_quant_cfg.selection,
                    "sign": obr_quant_cfg.sign,
                    "accept_only_improved": obr_quant_cfg.accept_only_improved,
                },
                "gauge": _gptq_gauge_meta(gauge_cfg, gauge_records),
                "calibration_mode": "decoder_layer_cache",
                "initial_decoder_input_captures": initial_capture_count,
                "hessian_layer_forwards": 0,
                "empirical_fisher_backward_passes": empirical_fisher_backward_count,
                "true_mc_fisher_backward_passes": true_mc_fisher_backward_count,
                "true_fisher_forward_passes": true_fisher_forward_count,
                "fisher_weight_config": {
                    "mc_samples": fisher_weight_cfg.mc_samples,
                    "seed": fisher_weight_cfg.seed,
                    "clip_quantile": fisher_weight_cfg.clip_quantile,
                    "mix_with_token": fisher_weight_cfg.mix_with_token,
                    "diagnostics": fisher_weight_cfg.diagnostics,
                    "pareto_diagnostics": fisher_weight_cfg.pareto_diagnostics,
                    "store_module_summaries": fisher_weight_cfg.store_module_summaries,
                },
                "fisher_weight_diagnostics": fisher_weight_diagnostics,
                "propagation_layer_forwards": 0,
                "quantized_modules": 0,
                "quantized_parameters": 0,
                "skipped_modules": skipped[:50],
                "skipped_count": len(skipped),
                "modules": [],
            },
        }
        if schedule_meta is not None:
            meta["weight_schedule"] = schedule_meta
        if selection_guard["protected_module_patterns"]:
            meta["selection_guard"] = selection_guard
        if rtn_backend == "llama_k" or fallback_rtn_backend == "llama_k":
            meta["gptq"]["llama_k_rtn"] = _llama_k_rtn_meta(k_cfg)
        return model, meta

    hessian_forward_count = 0
    reference_forward_count = 0
    propagation_forward_count = 0
    for layer_index, _layer in enumerate(log.progress(layers, "gptq layers")):
        layer_prefix = f"{layers_prefix}.{layer_index}"
        layer_linears = {
            name: linears_by_name[name]
            for name in sorted(layer_owned_names)
            if name.startswith(layer_prefix + ".")
        }
        if layer_linears:
            down_name = f"{layer_prefix}.mlp.down_proj"
            default_gauge_group_size = blocksize
            if down_name in config_by_name:
                default_gauge_group_size = _resolve_block_size(
                    config_by_name[down_name]["weights_granularity"]
                )
            gauge_info = _apply_gptq_gauge_to_layer(
                _layer,
                layer_index=layer_index,
                layer_prefix=layer_prefix,
                config=gauge_cfg,
                default_group_size=default_gauge_group_size,
            )
            if gauge_info.get("applied"):
                gauge_records.append(gauge_info)
            reference_layer = _make_reference_layer(
                _layer,
                qep_cfg=qep_cfg,
                asym_cfg=asym_cfg,
                device=device,
            )
            try:
                for group_name, group_names in _ordered_layer_groups(
                    layer_prefix=layer_prefix,
                    module_names=layer_linears.keys(),
                    sequential_groups=sequential_groups,
                ):
                    collectors = _collect_layer_hessians(
                        model=model,
                        layer=_layer,
                        reference_layer=reference_layer,
                        layer_prefix=layer_prefix,
                        layers=layers,
                        decoder_parent=decoder_parent,
                        layer_index=layer_index,
                        modules={name: layer_linears[name] for name in group_names},
                        device=device,
                        samples=layer_samples,
                        calibration_batches=calibration_batches,
                        hessian_device=hessian_device,
                        hessian_aggregation=hessian_aggregation,
                        module_fisher_weights=module_fisher_weights,
                        true_fisher_weights=true_fisher_weights,
                        progress_label=f"gptq calibration L{layer_index} {group_name}",
                    )
                    hessian_forward_count += len(layer_samples)
                    if reference_layer is not None:
                        reference_forward_count += len(layer_samples)
                    for name in group_names:
                        module = layer_linears[name]
                        stats = collectors.get(name)
                        if stats is None or stats.hessian is None or stats.samples <= 0:
                            skipped.append({"name": name, "reason": "missing_hessian"})
                            continue
                        if (qep_cfg.enabled or asym_cfg.enabled) and stats.qep_cross is None:
                            raise RuntimeError(
                                f"Reference calibration enabled but missing reference inputs for {name}."
                            )
                        weight = module.weight
                        qweight, quant_info, packed_payload = quantize_weight_gptq(
                            weight,
                            hessian=stats.hessian,
                            qep_cross=stats.qep_cross,
                            samples=stats.samples,
                            module_config=config_by_name[name],
                            blocksize=blocksize,
                            percdamp=percdamp,
                            mse=mse,
                            act_order=act_order,
                            qep_cfg=qep_cfg,
                            asym_cfg=asym_cfg,
                            obr_order_cfg=obr_order_cfg,
                            obr_quant_cfg=obr_quant_cfg,
                            rtn_backend=rtn_backend,
                            k_cfg=k_cfg,
                            capture_payload=capture_packed_checkpoint,
                        )
                        if packed_payload is not None:
                            packed_modules[name] = packed_payload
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
                                "token_count": stats.token_count,
                                "sequence_count": stats.sequence_count,
                                **quant_info,
                            }
                        )
                    _cleanup_memory()
            finally:
                del reference_layer
        layer_samples = _propagate_layer_samples(
            layer=_layer,
            decoder_parent=decoder_parent,
            layer_index=layer_index,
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
            "hessian_aggregation": hessian_aggregation,
            "cache_device": cache_device,
            "rtn_row_chunk_size": rtn_row_chunk_size,
            "rtn_backend": rtn_backend,
            "fallback_rtn_backend": fallback_rtn_backend,
            "sequential_groups": sequential_groups,
            "act_order": act_order,
            "qep": {
                "enabled": qep_cfg.enabled,
                "alpha": qep_cfg.alpha,
                "reference": qep_cfg.reference,
                "reference_layer_forwards": reference_forward_count if qep_cfg.enabled else 0,
            },
            "asymmetric_calibration": {
                "variant": asym_cfg.variant,
                "enabled": asym_cfg.enabled,
                "alpha": asym_cfg.alpha,
                "rescomp_enabled": asym_cfg.rescomp_enabled,
                "rescomp_alpha": asym_cfg.rescomp_alpha,
                "rescomp_mode": _resolve_rescomp_update_mode(
                    asym_cfg.rescomp_mode,
                    int(weights_cfg["n_bit"]),
                )
                if asym_cfg.rescomp_enabled
                else "none",
                "reference_layer_forwards": reference_forward_count if asym_cfg.enabled else 0,
            },
            "obr_quant_order": {
                "enabled": obr_order_cfg.enabled,
                "alpha": obr_order_cfg.alpha,
                "superblock_size": obr_order_cfg.superblock_size,
                "selection": obr_order_cfg.selection,
                "direction": obr_order_cfg.direction,
            },
            "obr_quant_correction": {
                "enabled": obr_quant_cfg.enabled,
                "alpha": obr_quant_cfg.alpha,
                "beta": obr_quant_cfg.beta,
                "sweeps": obr_quant_cfg.sweeps,
                "superblock_size": obr_quant_cfg.superblock_size,
                "selection": obr_quant_cfg.selection,
                "sign": obr_quant_cfg.sign,
                "accept_only_improved": obr_quant_cfg.accept_only_improved,
            },
            "gauge": _gptq_gauge_meta(gauge_cfg, gauge_records),
            "calibration_mode": "decoder_layer_cache",
            "initial_decoder_input_captures": initial_capture_count,
            "hessian_layer_forwards": hessian_forward_count,
            "empirical_fisher_backward_passes": empirical_fisher_backward_count,
            "true_mc_fisher_backward_passes": true_mc_fisher_backward_count,
            "true_fisher_forward_passes": true_fisher_forward_count,
            "fisher_weight_config": {
                "mc_samples": fisher_weight_cfg.mc_samples,
                "seed": fisher_weight_cfg.seed,
                "clip_quantile": fisher_weight_cfg.clip_quantile,
                "mix_with_token": fisher_weight_cfg.mix_with_token,
                "diagnostics": fisher_weight_cfg.diagnostics,
                "pareto_diagnostics": fisher_weight_cfg.pareto_diagnostics,
                "store_module_summaries": fisher_weight_cfg.store_module_summaries,
            },
            "fisher_weight_diagnostics": fisher_weight_diagnostics,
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
    if rtn_backend == "llama_k" or fallback_rtn_backend == "llama_k":
        meta["gptq"]["llama_k_rtn"] = _llama_k_rtn_meta(k_cfg)
    if capture_packed_checkpoint:
        meta["packed_quant_checkpoint"] = {
            "enabled": True,
            "format": "torsionquant_packed_gptq_v1",
            "module_count": len(packed_modules),
        }
        meta["_packed_quant_checkpoint"] = {
            "format": "torsionquant_packed_gptq_v1",
            "method": "gptq",
            "weights": dict(meta["weights"]),
            "gptq": {
                "blocksize": blocksize,
                "percdamp": percdamp,
                "mse": mse,
                "rtn_backend": rtn_backend,
                "fallback_rtn_backend": fallback_rtn_backend,
                "k_quant": dict(k_cfg),
            },
            "modules": packed_modules,
        }
    return model, meta


def quantize_weight_gptq(
    weight: torch.Tensor,
    *,
    hessian: torch.Tensor,
    qep_cross: torch.Tensor | None = None,
    samples: float,
    module_config: dict[str, Any],
    blocksize: int,
    percdamp: float,
    mse: bool,
    act_order: bool = False,
    qep_cfg: _QEPConfig | None = None,
    asym_cfg: _AsymmetricCalibrationConfig | None = None,
    obr_order_cfg: _OBRQuantOrderConfig | None = None,
    obr_quant_cfg: _OBRQuantCorrectionConfig | None = None,
    rtn_backend: str = "native",
    k_cfg: dict[str, Any] | None = None,
    capture_payload: bool = False,
) -> tuple[torch.Tensor, dict[str, Any], dict[str, Any] | None]:
    qep_cfg = qep_cfg or _QEPConfig()
    asym_cfg = asym_cfg or _AsymmetricCalibrationConfig()
    obr_order_cfg = obr_order_cfg or _OBRQuantOrderConfig()
    obr_quant_cfg = obr_quant_cfg or _OBRQuantCorrectionConfig()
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
            "act_order": bool(act_order),
            "act_order_columns": 0,
            "rtn_backend": "native",
            "qep": {
                "enabled": False,
                "alpha": qep_cfg.alpha,
                "reference": qep_cfg.reference,
            },
            "asymmetric_calibration": {
                "variant": asym_cfg.variant,
                "enabled": False,
                "alpha": asym_cfg.alpha,
                "rescomp_enabled": False,
                "rescomp_alpha": asym_cfg.rescomp_alpha,
                "rescomp_mode": "none",
            },
            "obr_quant_order": {
                "enabled": obr_order_cfg.enabled,
                "applied": False,
                "reason": "bits>=16",
            },
            "obr_quant_correction": {
                "enabled": obr_quant_cfg.enabled,
                "applied": False,
                "reason": "bits>=16",
            },
        }, None

    W_original = weight.detach().to(torch.float32).clone()
    W = W_original.clone()
    H = (hessian.to(device=W.device, dtype=torch.float32) / max(float(samples), 1.0)).clone()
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
        W_original[:, dead] = 0.0
    live_diag = torch.diag(H)
    damp = float(percdamp) * float(live_diag.mean().item())

    qep_info: dict[str, Any] = {
        "enabled": qep_cfg.enabled,
        "alpha": qep_cfg.alpha,
        "reference": qep_cfg.reference,
    }
    if qep_cfg.enabled:
        if qep_cross is None:
            raise RuntimeError("QEP enabled but qep_cross stats are missing.")
        delta_qep = _compute_qep_delta(
            W,
            hessian=H,
            qep_cross=qep_cross,
            samples=samples,
            damp=damp,
            alpha=qep_cfg.alpha,
        )
        W.add_(delta_qep)
        qep_norm = float(delta_qep.norm().item())
        weight_norm = float(W.norm().item())
        qep_info.update(
            {
                "delta_norm": qep_norm,
                "relative_delta_norm": qep_norm / max(weight_norm, 1.0e-12),
            }
        )
        del delta_qep

    asym_info: dict[str, Any] = {
        "variant": asym_cfg.variant,
        "enabled": asym_cfg.enabled,
        "alpha": asym_cfg.alpha,
        "rescomp_enabled": asym_cfg.rescomp_enabled,
        "rescomp_alpha": asym_cfg.rescomp_alpha,
        "rescomp_mode": _resolve_rescomp_update_mode(asym_cfg.rescomp_mode, n_bit)
        if asym_cfg.rescomp_enabled
        else "none",
    }
    gptaq_cross: torch.Tensor | None = None
    if asym_cfg.enabled:
        if qep_cross is None:
            raise RuntimeError("GPTAQ enabled but reference cross-stats are missing.")
        gptaq_cross = (
            qep_cross.to(device=W.device, dtype=torch.float32) / max(float(samples), 1.0)
        ).clone()
        if gptaq_cross.shape != H.shape:
            raise ValueError(
                "GPTAQ cross-stat shape mismatch: "
                f"got {tuple(gptaq_cross.shape)}, expected {tuple(H.shape)}."
            )
        if torch.any(dead):
            gptaq_cross[dead, :] = 0.0
            gptaq_cross[:, dead] = 0.0

    natural_order = torch.arange(W.shape[1], device=W.device)
    column_order = natural_order
    act_order_columns = int(W.shape[1]) if act_order else 0
    if act_order:
        order_diag = live_diag.to(device=W.device, dtype=torch.float32).clone()
        if torch.any(dead):
            order_diag[dead.to(device=W.device)] = -float("inf")
        perm = torch.argsort(order_diag, descending=True)
        if not torch.equal(perm, natural_order):
            W = W[:, perm].contiguous()
            W_original = W_original[:, perm].contiguous()
            H = H[perm][:, perm].contiguous()
            if gptaq_cross is not None:
                gptaq_cross = gptaq_cross[perm][:, perm].contiguous()
            column_order = column_order[perm]
            act_order_columns = int(perm.numel())

    obr_order_perm, obr_order_info = _build_obr_quant_order_perm(
        W,
        hessian=H,
        n_bit=n_bit,
        symmetric=symmetric,
        block_size=block_size,
        mse=mse,
        k_cfg=k_cfg or {},
        config=obr_order_cfg,
    )
    if obr_order_perm is not None:
        W = W[:, obr_order_perm].contiguous()
        W_original = W_original[:, obr_order_perm].contiguous()
        H = H[obr_order_perm][:, obr_order_perm].contiguous()
        if gptaq_cross is not None:
            gptaq_cross = gptaq_cross[obr_order_perm][:, obr_order_perm].contiguous()
        column_order = column_order[obr_order_perm]

    Hinv = _inverse_hessian_cholesky(H, damp)
    gptaq_p1: torch.Tensor | None = None
    rescomp_p2: torch.Tensor | None = None
    if asym_cfg.enabled:
        if gptaq_cross is None:
            raise RuntimeError("GPTAQ enabled but normalized cross-stat is missing.")
        gptaq_p1, rescomp_p2 = _asymmetric_calibration_matrices(
            hessian=H,
            hessian_inverse_chol=Hinv,
            drift_cross=gptaq_cross,
            alpha=asym_cfg.alpha,
            rescomp_alpha=asym_cfg.rescomp_alpha,
            rescomp=asym_cfg.rescomp_enabled,
        )
        asym_info.update(
            {
                "p1_norm": float(gptaq_p1.norm().item()),
                "p2_norm": float(rescomp_p2.norm().item()) if rescomp_p2 is not None else 0.0,
                "cross_norm": float(gptaq_cross.norm().item()),
            }
        )

    quantizer = _make_quantizer(
        weight=W,
        n_bit=n_bit,
        symmetric=symmetric,
        block_size=block_size,
        mse=mse,
    )
    param_quant_info = _apply_gptq_k_param_quantization(
        quantizer,
        W,
        k_cfg=k_cfg or {},
    )
    quantized = _gptq_quantize_with_params(
        W,
        quantizer=quantizer,
        hessian_inverse_chol=Hinv,
        blocksize=blocksize,
        gptaq_p1=gptaq_p1,
        rescomp_p2=rescomp_p2,
        original_weight=W_original if rescomp_p2 is not None else None,
        rescomp_mode=asym_cfg.rescomp_mode,
    )
    quantized, obr_quant_info = _apply_obr_quant_correction(
        W,
        quantized,
        hessian=H,
        n_bit=n_bit,
        symmetric=symmetric,
        block_size=block_size,
        mse=mse,
        damp=damp,
        k_cfg=k_cfg or {},
        config=obr_quant_cfg,
    )
    if not torch.equal(column_order, natural_order):
        inverse_perm = torch.empty_like(column_order)
        inverse_perm[column_order] = natural_order
        quantized = quantized[:, inverse_perm].contiguous()
    resolved_rtn_backend = _resolve_rtn_backend({"rtn_backend": rtn_backend})
    if resolved_rtn_backend == "llama_k":
        if capture_payload:
            quantized, packed_payload = _llama_k_rtn_quantize_weight_with_payload(
                quantized,
                n_bit=n_bit,
                symmetric=symmetric,
                block_size=block_size,
                k_cfg=k_cfg or {},
            )
        else:
            quantized = _llama_k_rtn_quantize_weight(
                quantized,
                n_bit=n_bit,
                symmetric=symmetric,
                block_size=block_size,
                k_cfg=k_cfg or {},
            )
            packed_payload = None
    else:
        packed_payload = (
            _packed_payload_from_quantizer(
                quantized,
                quantizer=quantizer,
                n_bit=n_bit,
                symmetric=symmetric,
                block_size=block_size,
                k_cfg=k_cfg or {},
                column_order=column_order,
            )
            if capture_payload
            else None
        )
    return quantized.to(dtype=weight.dtype), {
        "n_bit": n_bit,
        "symmetric": symmetric,
        "block_size": block_size,
        "damp": damp,
        "dead_columns": int(dead.sum().item()),
        "act_order": bool(act_order),
        "act_order_columns": act_order_columns,
        "rtn_backend": resolved_rtn_backend,
        "qep": qep_info,
        "asymmetric_calibration": asym_info,
        "obr_quant_order": obr_order_info,
        "gptq_param_quantization": param_quant_info,
        "obr_quant_correction": obr_quant_info,
    }, packed_payload


def _rtn_quantize_weight_inplace(
    *,
    weight: torch.Tensor,
    module_config: dict[str, Any],
    mse: bool,
    row_chunk_size: int,
    rtn_backend: str = "native",
    k_cfg: dict[str, Any] | None = None,
    capture_payload: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    weights_scheme = module_config["weights_scheme"]
    n_bit = int(weights_scheme["n_bit"])
    symmetric = bool(weights_scheme.get("symmetric", True))
    block_size = _resolve_block_size(module_config["weights_granularity"])
    resolved_row_chunk_size = max(1, int(row_chunk_size))
    if n_bit < 16:
        with torch.no_grad():
            resolved_rtn_backend = _resolve_rtn_backend({"rtn_backend": rtn_backend})
            packed_payload = None
            if resolved_rtn_backend == "llama_k":
                if capture_payload:
                    quantized, packed_payload = _llama_k_rtn_quantize_weight_with_payload(
                        weight.detach(),
                        n_bit=n_bit,
                        symmetric=symmetric,
                        block_size=block_size,
                        k_cfg=k_cfg or {},
                    )
                else:
                    quantized = _llama_k_rtn_quantize_weight(
                        weight.detach(),
                        n_bit=n_bit,
                        symmetric=symmetric,
                        block_size=block_size,
                        k_cfg=k_cfg or {},
                    )
                weight.copy_(quantized.to(device=weight.device, dtype=weight.dtype))
                del quantized
            else:
                payload_chunks: list[dict[str, Any]] = []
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
                    if capture_payload:
                        payload_chunks.append(
                            _packed_payload_from_quantizer(
                                quantized,
                                quantizer=quantizer,
                                n_bit=n_bit,
                                symmetric=symmetric,
                                block_size=block_size,
                                k_cfg=k_cfg or {},
                            )
                        )
                    del chunk, quantized, quantizer
                if capture_payload:
                    packed_payload = _concat_row_chunk_payloads(payload_chunks)
    else:
        resolved_rtn_backend = "native"
        packed_payload = None
    return {
        "n_bit": n_bit,
        "symmetric": symmetric,
        "block_size": block_size,
        "row_chunk_size": resolved_row_chunk_size,
        "rtn_backend": resolved_rtn_backend,
    }, packed_payload


def _resolve_rtn_backend(gptq_cfg: dict[str, Any]) -> str:
    backend = str(gptq_cfg.get("rtn_backend") or "native").lower()
    if backend in {"native", "gptq"}:
        return "native"
    if backend in {"llama_k", "llama-k", "k"}:
        return "llama_k"
    raise ValueError(f"Unsupported gptq.rtn_backend: {backend!r}")


def _resolve_fallback_rtn_backend(gptq_cfg: dict[str, Any]) -> str:
    if "fallback_rtn_backend" not in gptq_cfg:
        return _resolve_rtn_backend(gptq_cfg)
    return _resolve_rtn_backend({"rtn_backend": gptq_cfg["fallback_rtn_backend"]})


def _resolve_act_order(gptq_cfg: dict[str, Any]) -> bool:
    value = gptq_cfg.get("act_order", gptq_cfg.get("actorder", gptq_cfg.get("desc_act", False)))
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _resolve_qep_config(gptq_cfg: dict[str, Any]) -> _QEPConfig:
    qep_cfg = dict(gptq_cfg.get("qep") or {})
    alpha = float(qep_cfg.get("alpha", 0.0))
    reference = str(qep_cfg.get("reference") or "layer_fp").lower()
    if reference not in {"layer_fp"}:
        raise ValueError(f"Unsupported gptq.qep.reference: {reference!r}")
    return _QEPConfig(alpha=alpha, reference=reference)


def _resolve_asymmetric_calibration_config(gptq_cfg: dict[str, Any]) -> _AsymmetricCalibrationConfig:
    raw_variant = gptq_cfg.get(
        "variant",
        gptq_cfg.get("asymmetric_calibration", gptq_cfg.get("calibration_variant", "gptq")),
    )
    if isinstance(raw_variant, dict):
        cfg = dict(raw_variant)
        raw_variant = cfg.get("variant", cfg.get("mode", "gptaq" if cfg.get("enabled") else "gptq"))
    else:
        cfg = dict(gptq_cfg.get("gptaq") or {})
    variant = str(raw_variant or "gptq").lower().replace("-", "_").replace("+", "_")
    aliases = {
        "baseline": "gptq",
        "none": "gptq",
        "false": "gptq",
        "0": "gptq",
        "true": "gptaq",
        "1": "gptaq",
        "aq": "gptaq",
        "asymmetric": "gptaq",
        "asymmetric_calibration": "gptaq",
        "gptqv2": "gptaq",
        "gptq_v2": "gptaq",
        "gptaq_rescomp": "gptaq_rescomp",
        "gptaq_res_comp": "gptaq_rescomp",
        "gptaq_residual_compensation": "gptaq_rescomp",
        "rescomp": "gptaq_rescomp",
        "gptaq_ours": "gptaq_rescomp",
    }
    variant = aliases.get(variant, variant)
    if variant not in {"gptq", "gptaq", "gptaq_rescomp"}:
        raise ValueError(
            f"Unsupported gptq.variant: {raw_variant!r}. "
            "Use gptq, gptaq, or gptaq_rescomp."
        )
    alpha = float(gptq_cfg.get("gptaq_alpha", cfg.get("alpha", 0.25)))
    rescomp_alpha = float(
        gptq_cfg.get("rescomp_alpha", cfg.get("rescomp_alpha", cfg.get("cae_alpha", alpha)))
    )
    return _AsymmetricCalibrationConfig(
        variant=variant,
        alpha=alpha,
        rescomp_alpha=rescomp_alpha,
        rescomp_mode=str(gptq_cfg.get("rescomp_mode", cfg.get("rescomp_mode", "auto"))),
    )


def _resolve_obr_quant_correction_config(gptq_cfg: dict[str, Any]) -> _OBRQuantCorrectionConfig:
    raw = gptq_cfg.get("obr_quant_correction", gptq_cfg.get("obr_quant", {}))
    if isinstance(raw, bool):
        cfg: dict[str, Any] = {"enabled": raw}
    else:
        cfg = dict(raw or {})
    enabled = bool(cfg.get("enabled", False))
    alpha = float(cfg.get("alpha", cfg.get("evict_fraction", cfg.get("hard_fraction", 0.5))))
    beta = float(cfg.get("beta", cfg.get("strength", 0.5)))
    sweeps = int(cfg.get("sweeps", cfg.get("iters", 1)))
    superblock_size = int(cfg.get("superblock_size", cfg.get("window_size", 0)) or 0)
    selection = str(cfg.get("selection", cfg.get("score", "hessian_error"))).lower()
    sign = str(cfg.get("sign", "auto")).lower()
    accept_only_improved = bool(cfg.get("accept_only_improved", cfg.get("safe", True)))

    if not (0.0 < alpha < 1.0):
        raise ValueError(f"gptq.obr_quant_correction.alpha must be in (0, 1), got {alpha}.")
    if beta < 0.0:
        raise ValueError(f"gptq.obr_quant_correction.beta must be non-negative, got {beta}.")
    if sweeps < 0:
        raise ValueError(f"gptq.obr_quant_correction.sweeps must be non-negative, got {sweeps}.")
    if superblock_size < 0:
        raise ValueError(
            "gptq.obr_quant_correction.superblock_size must be non-negative, "
            f"got {superblock_size}."
        )
    selection_aliases = {
        "error": "hessian_error",
        "weighted_error": "hessian_error",
        "hessian": "hessian_error",
        "mse": "mse",
        "first": "first",
    }
    selection = selection_aliases.get(selection, selection)
    if selection not in {"hessian_error", "mse", "first"}:
        raise ValueError(
            "Unsupported gptq.obr_quant_correction.selection: "
            f"{selection!r}. Use hessian_error, mse, or first."
        )
    sign_aliases = {
        "paper": "negative",
        "-": "negative",
        "-1": "negative",
        "minus": "negative",
        "+": "positive",
        "+1": "positive",
        "plus": "positive",
    }
    sign = sign_aliases.get(sign, sign)
    if sign not in {"auto", "positive", "negative"}:
        raise ValueError(
            f"Unsupported gptq.obr_quant_correction.sign: {sign!r}. "
            "Use auto, positive, or negative."
        )
    return _OBRQuantCorrectionConfig(
        enabled=enabled,
        alpha=alpha,
        beta=beta,
        sweeps=sweeps,
        superblock_size=superblock_size,
        selection=selection,
        sign=sign,
        accept_only_improved=accept_only_improved,
    )


def _resolve_obr_quant_order_config(gptq_cfg: dict[str, Any]) -> _OBRQuantOrderConfig:
    raw = gptq_cfg.get("obr_quant_order", {})
    if isinstance(raw, bool):
        cfg: dict[str, Any] = {"enabled": raw}
    else:
        cfg = dict(raw or {})
    enabled = bool(cfg.get("enabled", False))
    alpha = float(cfg.get("alpha", cfg.get("evict_fraction", cfg.get("hard_fraction", 0.5))))
    superblock_size = int(cfg.get("superblock_size", cfg.get("window_size", 0)) or 0)
    selection = str(cfg.get("selection", cfg.get("score", "hessian_error"))).lower()
    direction = str(cfg.get("direction", cfg.get("order", "high_first"))).lower()

    if not (0.0 < alpha < 1.0):
        raise ValueError(f"gptq.obr_quant_order.alpha must be in (0, 1), got {alpha}.")
    if superblock_size < 0:
        raise ValueError(
            "gptq.obr_quant_order.superblock_size must be non-negative, "
            f"got {superblock_size}."
        )
    selection_aliases = {
        "error": "hessian_error",
        "weighted_error": "hessian_error",
        "hessian": "hessian_error",
        "mse": "mse",
        "first": "first",
    }
    selection = selection_aliases.get(selection, selection)
    if selection not in {"hessian_error", "mse", "first"}:
        raise ValueError(
            "Unsupported gptq.obr_quant_order.selection: "
            f"{selection!r}. Use hessian_error, mse, or first."
        )
    direction_aliases = {
        "hard_first": "high_first",
        "bad_first": "high_first",
        "high": "high_first",
        "easy_first": "low_first",
        "good_first": "low_first",
        "low": "low_first",
    }
    direction = direction_aliases.get(direction, direction)
    if direction not in {"high_first", "low_first"}:
        raise ValueError(
            f"Unsupported gptq.obr_quant_order.direction: {direction!r}. "
            "Use high_first or low_first."
        )
    return _OBRQuantOrderConfig(
        enabled=enabled,
        alpha=alpha,
        superblock_size=superblock_size,
        selection=selection,
        direction=direction,
    )


def _resolve_gptq_gauge_config(gptq_cfg: dict[str, Any]) -> _GPTQGaugeConfig:
    raw = gptq_cfg.get("gauge", gptq_cfg.get("pre_quant_gauge", {}))
    if isinstance(raw, bool):
        cfg: dict[str, Any] = {"enabled": raw}
    else:
        cfg = dict(raw or {})
    enabled = bool(cfg.get("enabled", False))
    if not enabled:
        return _GPTQGaugeConfig(enabled=False)

    ffn_perm = _resolve_optional_gauge_section(
        cfg,
        "ffn_hidden_permutation",
        aliases=("ffn_permutation", "permutation", "perm"),
    )
    ffn_scale = _resolve_optional_gauge_section(
        cfg,
        "ffn_hidden_scale",
        aliases=("d_transform", "ffn_scale", "hidden_scale"),
    )
    norm_scale = _resolve_optional_gauge_section(
        cfg,
        "norm_input_scale",
        aliases=("reverse_smoothquant", "smoothquant", "norm_scale"),
    )

    if ffn_perm is None and ffn_scale is None and norm_scale is None:
        raise ValueError(
            "gptq.gauge.enabled=true requires at least one of "
            "ffn_hidden_permutation, ffn_hidden_scale, or norm_input_scale."
        )
    return _GPTQGaugeConfig(
        enabled=True,
        ffn_hidden_permutation=ffn_perm,
        ffn_hidden_scale=ffn_scale,
        norm_input_scale=norm_scale,
    )


def _resolve_optional_gauge_section(
    cfg: dict[str, Any],
    name: str,
    *,
    aliases: tuple[str, ...] = (),
) -> dict[str, Any] | None:
    keys = (name, *aliases)
    for key in keys:
        if key not in cfg:
            continue
        raw = cfg.get(key)
        if raw is None or raw is False:
            return None
        if raw is True:
            return {"enabled": True}
        if not isinstance(raw, dict):
            raise ValueError(f"gptq.gauge.{key} must be a mapping, true, false, or omitted.")
        section = dict(raw)
        if section.get("enabled", True) is False:
            return None
        section["enabled"] = True
        return section
    return None


def _resolve_fisher_weight_config(
    gptq_cfg: dict[str, Any],
    *,
    hessian_aggregation: str,
) -> _FisherWeightConfig:
    fisher_cfg = dict(gptq_cfg.get("fisher") or {})
    default_clip = 0.999 if hessian_aggregation == "fisher_true_mc" else None
    default_mix = 0.10 if hessian_aggregation == "fisher_true_mc" else 0.0
    clip_raw = fisher_cfg.get("clip_quantile", fisher_cfg.get("clip_q", default_clip))
    clip_quantile = None if clip_raw is None else float(clip_raw)
    if clip_quantile is not None and not (0.0 < clip_quantile <= 1.0):
        raise ValueError(f"gptq.fisher.clip_quantile must be in (0, 1], got {clip_quantile}.")
    mix_with_token = float(fisher_cfg.get("mix_with_token", default_mix))
    if not (0.0 <= mix_with_token <= 1.0):
        raise ValueError(f"gptq.fisher.mix_with_token must be in [0, 1], got {mix_with_token}.")
    mc_samples = int(fisher_cfg.get("mc_samples", 1))
    if mc_samples <= 0:
        raise ValueError(f"gptq.fisher.mc_samples must be positive, got {mc_samples}.")
    return _FisherWeightConfig(
        mc_samples=mc_samples,
        seed=int(fisher_cfg.get("seed", 42)),
        clip_quantile=clip_quantile,
        mix_with_token=mix_with_token,
        diagnostics=bool(fisher_cfg.get("diagnostics", True)),
        pareto_diagnostics=bool(fisher_cfg.get("pareto_diagnostics", False)),
        store_module_summaries=bool(fisher_cfg.get("store_module_summaries", False)),
    )


def _resolve_k_quant_config(config: dict[str, Any], *, default_row_chunk_size: int) -> dict[str, Any]:
    gptq_cfg = config.get("gptq") or {}
    k_cfg = dict(config.get("k_quant") or gptq_cfg.get("k_quant") or {})
    k_cfg.setdefault("row_chunk_size", int(default_row_chunk_size))
    return k_cfg


def _resolve_save_packed_checkpoint(config: dict[str, Any]) -> bool:
    gptq_cfg = config.get("gptq") or {}
    if "save_packed_checkpoint" in config:
        return bool(config.get("save_packed_checkpoint"))
    if "save_packed_checkpoint" in gptq_cfg:
        return bool(gptq_cfg.get("save_packed_checkpoint"))
    packed_cfg = config.get("packed_checkpoint", gptq_cfg.get("packed_checkpoint"))
    if isinstance(packed_cfg, dict):
        return bool(packed_cfg.get("enabled", True))
    return bool(packed_cfg)


def _llama_k_rtn_meta(k_cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "weight_mode": str(k_cfg.get("weight_mode", "llama")),
        "n_steps": int(k_cfg.get("n_steps", 16)),
        "scale_quantization": bool(k_cfg.get("scale_quantization", True)),
        "superblock_size": (
            int(k_cfg.get("superblock_size", 256) or 256)
            if bool(k_cfg.get("scale_quantization", True))
            else None
        ),
        "side_q_bits": (
            int(k_cfg.get("side_q_bits", 6))
            if bool(k_cfg.get("scale_quantization", True))
            else None
        ),
        "row_chunk_size": int(k_cfg.get("row_chunk_size", 128)),
    }


def _gptq_gauge_meta(
    config: _GPTQGaugeConfig,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "enabled": config.enabled,
        "applied_layers": len(records),
        "ffn_hidden_permutation": _compact_gauge_section(config.ffn_hidden_permutation),
        "ffn_hidden_scale": _compact_gauge_section(config.ffn_hidden_scale),
        "norm_input_scale": _compact_gauge_section(config.norm_input_scale),
        "layers": records,
    }


def _compact_gauge_section(section: dict[str, Any] | None) -> dict[str, Any] | None:
    if section is None:
        return None
    compact: dict[str, Any] = {"enabled": True}
    for key in (
        "kind",
        "mode",
        "sites",
        "beta",
        "clip",
        "normalize",
        "group_size",
        "seed",
        "block_size",
    ):
        if key in section:
            compact[key] = section[key]
    return compact


def _apply_gptq_gauge_to_layer(
    layer: torch.nn.Module,
    *,
    layer_index: int,
    layer_prefix: str,
    config: _GPTQGaugeConfig,
    default_group_size: int,
) -> dict[str, Any]:
    if not config.enabled:
        return {"enabled": False, "applied": False}

    started: dict[str, Any] = {
        "enabled": True,
        "applied": False,
        "layer_index": int(layer_index),
        "layer_prefix": layer_prefix,
    }

    norm_info = _apply_norm_input_scale_gauge(
        layer,
        config.norm_input_scale,
        default_group_size=default_group_size,
    )
    if norm_info.get("applied"):
        started["norm_input_scale"] = norm_info
        started["applied"] = True

    perm_info = _apply_ffn_hidden_permutation_gauge(layer, config.ffn_hidden_permutation)
    if perm_info.get("applied"):
        started["ffn_hidden_permutation"] = perm_info
        started["applied"] = True

    scale_info = _apply_ffn_hidden_scale_gauge(
        layer,
        config.ffn_hidden_scale,
        default_group_size=default_group_size,
    )
    if scale_info.get("applied"):
        started["ffn_hidden_scale"] = scale_info
        started["applied"] = True

    return started


def _apply_ffn_hidden_permutation_gauge(
    layer: torch.nn.Module,
    cfg: dict[str, Any] | None,
) -> dict[str, Any]:
    if cfg is None:
        return {"enabled": False, "applied": False}
    up = _get_layer_linear(layer, "mlp.up_proj")
    gate = _get_layer_linear(layer, "mlp.gate_proj")
    down = _get_layer_linear(layer, "mlp.down_proj")
    if up is None or gate is None or down is None:
        return {"enabled": True, "applied": False, "reason": "missing_ffn_modules"}
    _validate_ffn_gauge_shapes(up=up, gate=gate, down=down)

    kind = str(cfg.get("kind", "down_col_norm_balanced")).lower()
    size = int(down.weight.shape[1])
    device = down.weight.device
    if kind == "identity":
        return {"enabled": True, "applied": False, "kind": kind, "reason": "identity"}
    if kind == "reverse":
        perm = torch.arange(size - 1, -1, -1, dtype=torch.long, device=device)
    elif kind == "random":
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(cfg.get("seed", 0)))
        perm = torch.randperm(size, generator=generator).to(device=device)
    elif kind in {
        "down_col_norm_desc",
        "down_norm_desc",
        "down_col_norm_balanced",
        "down_norm_balanced",
        "profile_pc1",
        "profile_pc1_balanced",
        "down_profile_pc1",
        "down_profile_pc1_balanced",
        "ffn_weight_norm_desc",
        "ffn_norm_desc",
        "ffn_weight_norm_balanced",
        "ffn_norm_balanced",
    }:
        if "profile_pc1" in kind:
            order = _ffn_down_profile_pc1_order(
                down,
                sample_rows=int(cfg.get("sample_rows", 512)),
                seed=int(cfg.get("seed", 0)),
            )
        else:
            score_kind = "down_col_norm" if kind.startswith("down") else "ffn_weight_norm"
            score = _ffn_hidden_permutation_score(
                score_kind,
                up=up,
                gate=gate,
                down=down,
            )
            order = torch.argsort(score, descending=True)
        if kind.endswith("_balanced"):
            order = _balanced_order(
                order,
                block_size=int(cfg.get("block_size", cfg.get("group_size", 64))),
            )
        perm = order.to(device=device)
    else:
        raise ValueError(f"Unsupported gptq.gauge.ffn_hidden_permutation.kind: {kind!r}")

    with torch.no_grad():
        up.weight.copy_(up.weight.index_select(0, perm.to(device=up.weight.device)))
        gate.weight.copy_(gate.weight.index_select(0, perm.to(device=gate.weight.device)))
        down.weight.copy_(down.weight.index_select(1, perm.to(device=down.weight.device)))
        if getattr(up, "bias", None) is not None:
            up.bias.copy_(up.bias.index_select(0, perm.to(device=up.bias.device)))
        if getattr(gate, "bias", None) is not None:
            gate.bias.copy_(gate.bias.index_select(0, perm.to(device=gate.bias.device)))

    return {
        "enabled": True,
        "applied": True,
        "kind": kind,
        "perm_first16": [int(x) for x in perm.detach().cpu()[:16].tolist()],
    }


def _apply_ffn_hidden_scale_gauge(
    layer: torch.nn.Module,
    cfg: dict[str, Any] | None,
    *,
    default_group_size: int,
) -> dict[str, Any]:
    if cfg is None:
        return {"enabled": False, "applied": False}
    up = _get_layer_linear(layer, "mlp.up_proj")
    down = _get_layer_linear(layer, "mlp.down_proj")
    gate = _get_layer_linear(layer, "mlp.gate_proj")
    if up is None or down is None or gate is None:
        return {"enabled": True, "applied": False, "reason": "missing_ffn_modules"}
    _validate_ffn_gauge_shapes(up=up, gate=gate, down=down)

    kind = str(cfg.get("kind", cfg.get("score", "down_col_norm"))).lower()
    beta = float(cfg.get("beta", 0.5))
    clip = float(cfg.get("clip", cfg.get("max", 2.0)))
    group_size = int(cfg.get("group_size", default_group_size))
    normalize = str(cfg.get("normalize", cfg.get("norm", "group_median"))).lower()
    if clip <= 1.0:
        raise ValueError(f"gptq.gauge.ffn_hidden_scale.clip must be > 1, got {clip}.")
    if group_size <= 0:
        raise ValueError(
            f"gptq.gauge.ffn_hidden_scale.group_size must be positive, got {group_size}."
        )

    if kind in {"down_col_norm", "down_norm", "column_norm", "col_norm", "l2"}:
        score = down.weight.detach().float().pow(2).sum(dim=0).sqrt()
    elif kind in {"ffn_weight_norm", "ffn_norm"}:
        down_score = down.weight.detach().float().pow(2).sum(dim=0)
        up_score = up.weight.detach().float().pow(2).sum(dim=1)
        gate_score = gate.weight.detach().float().pow(2).sum(dim=1)
        score = (down_score + 0.5 * (up_score + gate_score)).clamp_min(0.0).sqrt()
    else:
        raise ValueError(f"Unsupported gptq.gauge.ffn_hidden_scale.kind: {kind!r}")

    scale = _score_to_scale(
        score,
        beta=beta,
        clip=clip,
        normalize=normalize,
        group_size=group_size,
        exponent_sign=1.0,
    )
    with torch.no_grad():
        up_scale = scale.to(device=up.weight.device, dtype=up.weight.dtype)
        down_scale = scale.to(device=down.weight.device, dtype=down.weight.dtype)
        up.weight.mul_(up_scale[:, None])
        if getattr(up, "bias", None) is not None:
            up.bias.mul_(up_scale.to(device=up.bias.device, dtype=up.bias.dtype))
        down.weight.div_(down_scale[None, :])
    return {
        "enabled": True,
        "applied": True,
        "kind": kind,
        "beta": beta,
        "clip": clip,
        "normalize": normalize,
        "group_size": group_size,
        **_scale_summary(scale, prefix="scale"),
    }


def _apply_norm_input_scale_gauge(
    layer: torch.nn.Module,
    cfg: dict[str, Any] | None,
    *,
    default_group_size: int,
) -> dict[str, Any]:
    if cfg is None:
        return {"enabled": False, "applied": False}
    raw_sites = cfg.get("sites", "all")
    if isinstance(raw_sites, str):
        sites = {part.strip().lower() for part in raw_sites.split(",") if part.strip()}
    else:
        sites = {str(part).strip().lower() for part in raw_sites}
    if not sites or "all" in sites:
        sites = {"attn", "mlp"}
    mode = str(cfg.get("mode", cfg.get("direction", "reverse"))).lower()
    mode_aliases = {
        "reverse_smoothquant": "reverse",
        "reverse_sq": "reverse",
        "weight_easy": "reverse",
        "smoothquant": "smooth",
        "sq": "smooth",
        "activation_easy": "smooth",
    }
    mode = mode_aliases.get(mode, mode)
    if mode not in {"reverse", "smooth"}:
        raise ValueError(
            f"Unsupported gptq.gauge.norm_input_scale.mode: {mode!r}. "
            "Use reverse or smooth."
        )
    beta = float(cfg.get("beta", 0.5))
    clip = float(cfg.get("clip", cfg.get("max", 2.0)))
    group_size = int(cfg.get("group_size", default_group_size))
    normalize = str(cfg.get("normalize", cfg.get("norm", "group_median"))).lower()
    if clip <= 1.0:
        raise ValueError(f"gptq.gauge.norm_input_scale.clip must be > 1, got {clip}.")
    if group_size <= 0:
        raise ValueError(
            f"gptq.gauge.norm_input_scale.group_size must be positive, got {group_size}."
        )

    site_defs = {
        "attn": [
            ("input_layernorm", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
        ],
        "mlp": [
            ("post_attention_layernorm", ["mlp.gate_proj", "mlp.up_proj"]),
            ("pre_feedforward_layernorm", ["mlp.gate_proj", "mlp.up_proj"]),
        ],
    }
    unknown = sites - set(site_defs)
    if unknown:
        raise ValueError(
            "Unsupported gptq.gauge.norm_input_scale.sites entries: "
            + ", ".join(sorted(unknown))
        )

    exponent_sign = -1.0 if mode == "reverse" else 1.0
    records: list[dict[str, Any]] = []
    for site in sorted(sites):
        applied_for_site = False
        for norm_name, linear_names in site_defs[site]:
            norm = _get_layer_module(layer, norm_name)
            linears = [_get_layer_linear(layer, name) for name in linear_names]
            if norm is None or any(linear is None for linear in linears):
                continue
            linear_list = [linear for linear in linears if linear is not None]
            scale = _build_norm_consumer_scale(
                norm=norm,
                linears=linear_list,
                beta=beta,
                clip=clip,
                normalize=normalize,
                group_size=group_size,
                exponent_sign=exponent_sign,
            )
            _apply_norm_consumer_scale(norm=norm, linears=linear_list, scale=scale)
            records.append(
                {
                    "site": site,
                    "norm": norm_name,
                    "linears": list(linear_names),
                    "mode": mode,
                    "beta": beta,
                    "clip": clip,
                    "normalize": normalize,
                    "group_size": group_size,
                    **_scale_summary(scale, prefix="scale"),
                }
            )
            applied_for_site = True
            break
        if not applied_for_site:
            records.append({"site": site, "applied": False, "reason": "missing_modules"})

    return {
        "enabled": True,
        "applied": any(record.get("reason") is None for record in records),
        "sites": records,
    }


def _build_norm_consumer_scale(
    *,
    norm: torch.nn.Module,
    linears: list[torch.nn.Linear],
    beta: float,
    clip: float,
    normalize: str,
    group_size: int,
    exponent_sign: float,
) -> torch.Tensor:
    norm_weight = getattr(norm, "weight", None)
    if not isinstance(norm_weight, torch.Tensor):
        raise ValueError(f"{type(norm).__name__} has no tensor weight for norm gauge.")
    hidden = int(norm_weight.numel())
    score = torch.zeros(hidden, device=norm_weight.device, dtype=torch.float32)
    for linear in linears:
        if int(linear.weight.shape[1]) != hidden:
            raise ValueError(
                "norm_input_scale consumer dimension mismatch: "
                f"norm={hidden}, linear={tuple(linear.weight.shape)}"
            )
        score.add_(linear.weight.detach().float().pow(2).sum(dim=0).to(device=score.device))
    return _score_to_scale(
        score.sqrt(),
        beta=beta,
        clip=clip,
        normalize=normalize,
        group_size=group_size,
        exponent_sign=exponent_sign,
    )


def _apply_norm_consumer_scale(
    *,
    norm: torch.nn.Module,
    linears: list[torch.nn.Linear],
    scale: torch.Tensor,
) -> None:
    with torch.no_grad():
        norm_weight = getattr(norm, "weight", None)
        if not isinstance(norm_weight, torch.Tensor):
            raise ValueError(f"{type(norm).__name__} has no tensor weight for norm gauge.")
        norm_scale = scale.to(device=norm_weight.device, dtype=norm_weight.dtype)
        norm_weight.div_(norm_scale)
        norm_bias = getattr(norm, "bias", None)
        if isinstance(norm_bias, torch.Tensor):
            norm_bias.div_(norm_scale.to(device=norm_bias.device, dtype=norm_bias.dtype))
        for linear in linears:
            linear_scale = scale.to(device=linear.weight.device, dtype=linear.weight.dtype)
            linear.weight.mul_(linear_scale.reshape(1, -1))


def _score_to_scale(
    score: torch.Tensor,
    *,
    beta: float,
    clip: float,
    normalize: str,
    group_size: int,
    exponent_sign: float,
) -> torch.Tensor:
    score = score.detach().float().clamp_min(1.0e-12)
    reference = _scale_reference(
        score,
        normalize=normalize,
        group_size=group_size,
    ).clamp_min(1.0e-12)
    exponent = float(exponent_sign) * float(beta)
    return (score / reference).pow(exponent).clamp(1.0 / float(clip), float(clip))


def _scale_reference(
    score: torch.Tensor,
    *,
    normalize: str,
    group_size: int,
) -> torch.Tensor:
    mode = normalize.lower()
    aliases = {
        "median": "global_median",
        "global": "global_median",
        "group": "group_median",
        "local": "group_median",
        "g": "group_median",
        "g64": "group_median",
        "group64": "group_median",
    }
    mode = aliases.get(mode, mode)
    if mode == "global_median":
        return score.median().expand_as(score)
    if mode == "global_mean":
        return score.mean().expand_as(score)
    if mode in {"group_median", "local_median"}:
        return _blockwise_reference(score, block_size=group_size, reducer="median")
    if mode in {"group_mean", "local_mean"}:
        return _blockwise_reference(score, block_size=group_size, reducer="mean")
    raise ValueError(
        f"Unsupported gauge scale normalize mode: {normalize!r}. "
        "Use global_median, global_mean, group_median, or group_mean."
    )


def _blockwise_reference(
    score: torch.Tensor,
    *,
    block_size: int,
    reducer: str,
) -> torch.Tensor:
    reference = torch.empty_like(score)
    width = max(int(block_size), 1)
    for start in range(0, int(score.numel()), width):
        end = min(int(score.numel()), start + width)
        block = score[start:end]
        if reducer == "median":
            value = block.median()
        elif reducer == "mean":
            value = block.mean()
        else:
            raise ValueError(f"Unsupported blockwise reducer: {reducer!r}")
        reference[start:end] = value
    return reference


def _balanced_order(order: torch.Tensor, *, block_size: int) -> torch.Tensor:
    block_size = max(1, int(block_size))
    size = int(order.numel())
    block_count = int(math.ceil(size / block_size))
    buckets: list[list[int]] = [[] for _ in range(block_count)]
    for rank, index in enumerate(order.detach().cpu().tolist()):
        buckets[rank % block_count].append(int(index))
    flattened = [index for bucket in buckets for index in bucket]
    return torch.tensor(flattened[:size], dtype=torch.long, device=order.device)


def _ffn_hidden_permutation_score(
    kind: str,
    *,
    up: torch.nn.Linear,
    gate: torch.nn.Linear,
    down: torch.nn.Linear,
) -> torch.Tensor:
    down_score = down.weight.detach().float().pow(2).sum(dim=0)
    if kind == "down_col_norm":
        return down_score
    up_score = up.weight.detach().float().pow(2).sum(dim=1)
    gate_score = gate.weight.detach().float().pow(2).sum(dim=1)
    return down_score + 0.5 * (up_score + gate_score)


def _ffn_down_profile_pc1_order(
    down: torch.nn.Linear,
    *,
    sample_rows: int,
    seed: int,
) -> torch.Tensor:
    weight = down.weight.detach().float()
    rows = int(weight.shape[0])
    sample = min(max(int(sample_rows), 1), rows)
    if sample < rows:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed) + 17)
        row_idx = torch.randperm(rows, generator=generator)[:sample].to(device=weight.device)
        weight = weight.index_select(0, row_idx)
    features = torch.log1p(weight.abs()).T.contiguous()
    features = features - features.mean(dim=0, keepdim=True)
    if features.shape[0] < 2 or features.shape[1] < 2:
        return torch.arange(int(down.weight.shape[1]), dtype=torch.long, device=down.weight.device)
    _, _, v = torch.pca_lowrank(features, q=1, center=False, niter=2)
    score = features @ v[:, 0]
    return torch.argsort(score, descending=False).to(device=down.weight.device)


def _scale_summary(scale: torch.Tensor, *, prefix: str) -> dict[str, float]:
    scale = scale.detach().float()
    quantiles = torch.quantile(
        scale,
        torch.tensor([0.05, 0.50, 0.95], dtype=scale.dtype, device=scale.device),
    )
    return {
        f"{prefix}_min": float(scale.min().item()),
        f"{prefix}_p05": float(quantiles[0].item()),
        f"{prefix}_p50": float(quantiles[1].item()),
        f"{prefix}_p95": float(quantiles[2].item()),
        f"{prefix}_max": float(scale.max().item()),
        f"{prefix}_mean": float(scale.mean().item()),
    }


def _get_layer_module(layer: torch.nn.Module, relative_name: str) -> torch.nn.Module | None:
    try:
        module = get_named_module(layer, relative_name)
    except AttributeError:
        return None
    return module if isinstance(module, torch.nn.Module) else None


def _get_layer_linear(layer: torch.nn.Module, relative_name: str) -> torch.nn.Linear | None:
    module = _get_layer_module(layer, relative_name)
    return module if isinstance(module, torch.nn.Linear) else None


def _validate_ffn_gauge_shapes(
    *,
    up: torch.nn.Linear,
    gate: torch.nn.Linear,
    down: torch.nn.Linear,
) -> None:
    intermediate = int(up.weight.shape[0])
    if int(gate.weight.shape[0]) != intermediate:
        raise ValueError("FFN gauge requires matching gate/up output dimensions.")
    if int(down.weight.shape[1]) != intermediate:
        raise ValueError("FFN gauge requires down input dimension to match gate/up output.")


def _llama_k_rtn_quantize_weight(
    weight: torch.Tensor,
    *,
    n_bit: int,
    symmetric: bool,
    block_size: int,
    k_cfg: dict[str, Any],
) -> torch.Tensor:
    if n_bit >= 16:
        return weight.detach().clone()
    return quantize_weight_llama_k(
        weight,
        n_bit=n_bit,
        block_size=block_size,
        symmetric=symmetric,
        importance=None,
        n_steps=int(k_cfg.get("n_steps", 16)),
        scale_quantization=bool(k_cfg.get("scale_quantization", True)),
        superblock_size=(
            int(k_cfg.get("superblock_size", 256) or 256)
            if bool(k_cfg.get("scale_quantization", True))
            else None
        ),
        side_q_bits=int(k_cfg.get("side_q_bits", 6)),
        row_chunk_size=int(k_cfg.get("row_chunk_size", 128)),
        weight_mode=str(k_cfg.get("weight_mode", "llama")),
    )


def _llama_k_rtn_quantize_weight_with_payload(
    weight: torch.Tensor,
    *,
    n_bit: int,
    symmetric: bool,
    block_size: int,
    k_cfg: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, Any]]:
    if n_bit >= 16:
        return weight.detach().clone(), {}
    return quantize_weight_llama_k_with_payload(
        weight,
        n_bit=n_bit,
        block_size=block_size,
        symmetric=symmetric,
        importance=None,
        n_steps=int(k_cfg.get("n_steps", 16)),
        scale_quantization=bool(k_cfg.get("scale_quantization", True)),
        superblock_size=(
            int(k_cfg.get("superblock_size", 256) or 256)
            if bool(k_cfg.get("scale_quantization", True))
            else None
        ),
        side_q_bits=int(k_cfg.get("side_q_bits", 6)),
        row_chunk_size=int(k_cfg.get("row_chunk_size", 128)),
        weight_mode=str(k_cfg.get("weight_mode", "llama")),
    )


def _packed_payload_from_quantizer(
    quantized: torch.Tensor,
    *,
    quantizer: _WeightQuantizer,
    n_bit: int,
    symmetric: bool,
    block_size: int,
    k_cfg: dict[str, Any],
    column_order: torch.Tensor | None = None,
) -> dict[str, Any]:
    rows, columns = int(quantized.shape[0]), int(quantized.shape[1])
    scale_matrix = _rowwise_param_matrix(quantizer.scale, rows, quantized.device).to(torch.float32)
    zero_matrix = _rowwise_param_matrix(quantizer.zero, rows, quantized.device).to(torch.float32)
    if column_order is not None:
        natural_order = torch.arange(columns, device=column_order.device)
        if not torch.equal(column_order, natural_order):
            inverse_perm = torch.empty_like(column_order)
            inverse_perm[column_order] = natural_order
            scale_matrix = scale_matrix[:, inverse_perm].contiguous()
            zero_matrix = zero_matrix[:, inverse_perm].contiguous()
    if columns % block_size != 0:
        raise ValueError(f"Packed GPTQ payload requires columns divisible by block size: {columns}/{block_size}")
    groups = columns // block_size
    scale_grouped = scale_matrix.reshape(rows, groups, block_size)[:, :, 0].detach().cpu().contiguous()
    payload: dict[str, Any] = {
        "format": "torsionquant_groupwise_weight_v1",
        "shape": (rows, columns),
        "n_bit": int(n_bit),
        "block_size": int(block_size),
        "symmetric": bool(symmetric),
        "scale_quantization": _gptq_packed_scale_quantization_enabled(k_cfg),
        "superblock_size": (
            int(k_cfg.get("superblock_size", 256) or 256)
            if _gptq_packed_scale_quantization_enabled(k_cfg)
            else int(block_size)
        ),
        "side_q_bits": (
            int(k_cfg.get("side_q_bits", 6))
            if _gptq_packed_scale_quantization_enabled(k_cfg)
            else None
        ),
        "group_scales": scale_grouped,
    }
    qmax = int((1 << (int(n_bit) - 1)) - 1) if symmetric else int((1 << int(n_bit)) - 1)
    if symmetric:
        codes = torch.round(quantized.float() / scale_matrix.clamp_min(1.0e-30)).clamp(
            -(qmax + 1),
            qmax,
        )
        payload["codes"] = codes.reshape(rows, groups, block_size).to(torch.int8).detach().cpu().contiguous()
    else:
        zero_grouped = zero_matrix.reshape(rows, groups, block_size)[:, :, 0]
        codes = torch.round(quantized.float() / scale_matrix.clamp_min(1.0e-30) + zero_matrix).clamp(
            0,
            qmax,
        )
        payload["codes"] = codes.reshape(rows, groups, block_size).to(torch.uint8).detach().cpu().contiguous()
        payload["group_mins"] = (
            scale_grouped.to(device=zero_grouped.device, dtype=zero_grouped.dtype) * zero_grouped
        ).detach().cpu().contiguous()
    if payload["scale_quantization"]:
        payload.update(_decompose_superblock_side_channels(payload))
    return payload


def _gptq_packed_scale_quantization_enabled(k_cfg: dict[str, Any]) -> bool:
    params_enabled = bool(
        k_cfg.get(
            "gptq_scale_quantization",
            k_cfg.get("quantize_gptq_params", k_cfg.get("quantize_params", False)),
        )
    )
    return params_enabled and bool(k_cfg.get("scale_quantization", True))


def _decompose_superblock_side_channels(payload: dict[str, Any]) -> dict[str, torch.Tensor]:
    scales = payload["group_scales"].float()
    rows, groups = int(scales.shape[0]), int(scales.shape[1])
    groups_per_super = int(payload["superblock_size"]) // int(payload["block_size"])
    if groups_per_super <= 0 or groups % groups_per_super != 0:
        return {}
    side_q_bits = int(payload.get("side_q_bits", 6) or 6)
    shaped = scales.reshape(rows, groups // groups_per_super, groups_per_super)
    if bool(payload["symmetric"]):
        abs_scales = shaped.abs()
        max_idx = abs_scales.argmax(dim=-1, keepdim=True)
        max_scale = shaped.gather(-1, max_idx)
        active = max_scale.abs() > 1.0e-30
        iscale = -128.0 / _clamp_abs_min(max_scale, 1.0e-30)
        q = torch.round(iscale * shaped).clamp(-128, 127)
        d = torch.where(active, 1.0 / _clamp_abs_min(iscale, 1.0e-30), torch.zeros_like(iscale))
        return {
            "scale_q": q.to(torch.int8).cpu().contiguous(),
            "scale_d": d.squeeze(-1).to(torch.bfloat16).cpu().contiguous(),
        }

    mins = payload["group_mins"].float()
    side_qmax = _side_qmax(side_q_bits)
    scale_q, scale_d = _make_superblock_qp(
        scales,
        groups_per_super=groups_per_super,
        qmax=side_qmax,
    )
    min_q, min_d = _make_superblock_qp(
        mins,
        groups_per_super=groups_per_super,
        qmax=side_qmax,
    )
    return {
        "scale_q": scale_q.to(torch.uint8).cpu().contiguous(),
        "scale_d": scale_d.to(torch.bfloat16).cpu().contiguous(),
        "min_q": min_q.to(torch.uint8).cpu().contiguous(),
        "min_d": min_d.to(torch.bfloat16).cpu().contiguous(),
    }


def _make_superblock_qp(
    values: torch.Tensor,
    *,
    groups_per_super: int,
    qmax: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, groups = int(values.shape[0]), int(values.shape[1])
    shaped = values.reshape(rows, groups // groups_per_super, groups_per_super)
    max_x = shaped.amax(dim=-1, keepdim=True)
    active = max_x > 1.0e-30
    iscale = torch.where(active, float(qmax) / max_x.clamp_min(1.0e-30), torch.zeros_like(max_x))
    q = torch.round(iscale * shaped).clamp(0, qmax)
    sum_lx = (shaped * q).sum(dim=-1)
    sum_l2 = q.square().sum(dim=-1)
    d = torch.where(sum_l2 > 1.0e-30, sum_lx / sum_l2.clamp_min(1.0e-30), torch.zeros_like(sum_l2))
    return q, d


def _side_qmax(side_q_bits: int) -> int:
    side_q_bits = int(side_q_bits)
    if side_q_bits < 1 or side_q_bits > 8:
        raise ValueError(f"k_quant.side_q_bits must be in [1, 8], got {side_q_bits}.")
    return (1 << side_q_bits) - 1


def _clamp_abs_min(tensor: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.where(
        tensor >= 0,
        tensor.clamp_min(eps),
        tensor.clamp_max(-eps),
    )


def _concat_row_chunk_payloads(payloads: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not payloads:
        return None
    first = dict(payloads[0])
    tensor_keys = [key for key, value in first.items() if isinstance(value, torch.Tensor)]
    for key in tensor_keys:
        first[key] = torch.cat([payload[key] for payload in payloads], dim=0).contiguous()
    rows = sum(int(payload["shape"][0]) for payload in payloads)
    first["shape"] = (rows, int(first["shape"][1]))
    return first


def _apply_gptq_k_param_quantization(
    quantizer: _WeightQuantizer,
    weight: torch.Tensor,
    *,
    k_cfg: dict[str, Any],
) -> dict[str, Any]:
    enabled = bool(
        k_cfg.get(
            "gptq_scale_quantization",
            k_cfg.get("quantize_gptq_params", k_cfg.get("quantize_params", False)),
        )
    )
    info: dict[str, Any] = {
        "enabled": enabled,
        "scale_quantization": bool(k_cfg.get("scale_quantization", True)),
    }
    if not enabled:
        return info
    if quantizer.bits >= 16:
        info.update({"applied": False, "reason": "bits>=16"})
        return info
    if quantizer.weight_groupsize <= 0:
        raise ValueError("GPTQ k-param quantization requires grouped weights.")
    if not bool(k_cfg.get("scale_quantization", True)):
        info.update({"applied": False, "reason": "scale_quantization=false"})
        return info

    rows = int(weight.shape[0])
    columns = int(weight.shape[1])
    group_size = int(quantizer.weight_groupsize)
    superblock_size = int(k_cfg.get("superblock_size", 256) or 256)
    side_q_bits = int(k_cfg.get("side_q_bits", 6))
    _side_qmax(side_q_bits)
    if superblock_size <= 0:
        raise ValueError(f"k_quant.superblock_size must be positive, got {superblock_size}.")
    if superblock_size % group_size != 0:
        raise ValueError(
            "k_quant.superblock_size must be divisible by weight group size, got "
            f"{superblock_size}/{group_size}."
        )
    if columns % superblock_size != 0:
        raise ValueError(
            "GPTQ k-param quantization requires in_features divisible by superblock size, got "
            f"{columns}/{superblock_size}."
        )

    groups = columns // group_size
    groups_per_super = superblock_size // group_size
    scale_grouped = quantizer.scale.reshape(rows, groups, group_size)[:, :, 0].float()
    weight_groups = (
        weight.detach()
        .to(device=scale_grouped.device, dtype=torch.float32)
        .reshape(rows, groups, group_size)
    )
    side_weights = weight_groups.square().mean(dim=-1).sqrt().clamp_min(1.0e-12)

    if quantizer.sym:
        quantized_scales = quantize_llama_k_group_params(
            scales=scale_grouped,
            weights=side_weights,
            groups_per_super=groups_per_super,
            side_q_bits=side_q_bits,
        )
        if not isinstance(quantized_scales, torch.Tensor):
            raise AssertionError("internal error: symmetric scale quantization returned tuple")
        quantizer.scale = quantized_scales.repeat_interleave(group_size, dim=1).to(
            device=quantizer.scale.device,
            dtype=quantizer.scale.dtype,
        )
    else:
        zero_grouped = quantizer.zero.reshape(rows, groups, group_size)[:, :, 0].float()
        mins = (scale_grouped * zero_grouped).clamp_min(0)
        quantized = quantize_llama_k_group_params(
            scales=scale_grouped,
            mins=mins,
            weights=side_weights,
            groups_per_super=groups_per_super,
            side_q_bits=side_q_bits,
        )
        if not isinstance(quantized, tuple):
            raise AssertionError("internal error: affine scale/min quantization returned tensor")
        quantized_scales, quantized_mins = quantized
        quantizer.scale = quantized_scales.repeat_interleave(group_size, dim=1).to(
            device=quantizer.scale.device,
            dtype=quantizer.scale.dtype,
        )
        quantizer.zero = (
            quantized_mins / quantized_scales.clamp_min(1.0e-30)
        ).repeat_interleave(group_size, dim=1).to(
            device=quantizer.zero.device,
            dtype=quantizer.zero.dtype,
        )

    info.update(
        {
            "applied": True,
            "superblock_size": superblock_size,
            "group_size": group_size,
            "groups_per_super": groups_per_super,
            "side_q_bits": side_q_bits,
            "side_weighting": "group_rms",
        }
    )
    return info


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


def _apply_obr_quant_correction(
    W: torch.Tensor,
    quantized: torch.Tensor,
    *,
    hessian: torch.Tensor,
    n_bit: int,
    symmetric: bool,
    block_size: int,
    mse: bool,
    damp: float,
    k_cfg: dict[str, Any],
    config: _OBRQuantCorrectionConfig,
) -> tuple[torch.Tensor, dict[str, Any]]:
    info: dict[str, Any] = {
        "enabled": config.enabled,
        "applied": False,
        "alpha": config.alpha,
        "beta": config.beta,
        "sweeps": config.sweeps,
        "selection": config.selection,
        "sign": config.sign,
        "accept_only_improved": config.accept_only_improved,
    }
    if not config.enabled:
        return quantized, info
    if n_bit >= 16:
        info["reason"] = "bits>=16"
        return quantized, info
    if block_size <= 0:
        info["reason"] = "ungrouped_quantization"
        return quantized, info
    columns = int(W.shape[1])
    if columns % block_size != 0:
        raise ValueError(
            "OBR quant correction requires in_features divisible by group size, "
            f"got {columns}/{block_size}."
        )
    superblock_size = int(
        config.superblock_size
        or k_cfg.get("superblock_size", 256)
        or 256
    )
    if superblock_size <= 0:
        raise ValueError(
            f"gptq.obr_quant_correction.superblock_size must be positive, got {superblock_size}."
        )
    if superblock_size % block_size != 0:
        raise ValueError(
            "OBR quant correction superblock_size must be divisible by group size, "
            f"got {superblock_size}/{block_size}."
        )
    if columns % superblock_size != 0:
        raise ValueError(
            "OBR quant correction requires in_features divisible by superblock size, "
            f"got {columns}/{superblock_size}."
        )
    groups_per_super = superblock_size // block_size
    if groups_per_super < 2:
        info["reason"] = "groups_per_super<2"
        return quantized, info
    if config.sweeps <= 0 or config.beta == 0.0:
        info["reason"] = "zero_sweeps_or_beta"
        return quantized, info

    H = hessian.to(device=W.device, dtype=torch.float32)
    W_ref = W.to(dtype=torch.float32)
    current = quantized.to(device=W.device, dtype=torch.float32)
    initial_objective = _hessian_weight_error_objective(W_ref, current, H)
    objective_before = initial_objective
    accepted_sweeps = 0
    attempted_sweeps = 0
    chosen_signs: list[str] = []
    evict_groups_total = 0
    retain_groups_total = 0

    for _sweep in range(int(config.sweeps)):
        attempted_sweeps += 1
        candidates: list[tuple[str, torch.Tensor]] = []
        signs = ("positive", "negative") if config.sign == "auto" else (config.sign,)
        for sign in signs:
            target, split_info = _build_obr_quant_correction_target(
                W_ref,
                current,
                hessian=H,
                group_size=block_size,
                superblock_size=superblock_size,
                alpha=config.alpha,
                beta=config.beta,
                damp=damp,
                selection=config.selection,
                sign=sign,
            )
            corrected = _requantize_weight_with_gptq_format(
                target,
                n_bit=n_bit,
                symmetric=symmetric,
                block_size=block_size,
                mse=mse,
                k_cfg=k_cfg,
            )
            retain_cols = split_info["retain_columns"]
            if retain_cols.numel() == 0:
                candidate = current
            else:
                candidate = current.clone()
                candidate[:, retain_cols] = corrected[:, retain_cols]
            del corrected
            candidates.append((sign, candidate))
            evict_groups_total += split_info["evict_groups"]
            retain_groups_total += split_info["retain_groups"]
            del target

        best_sign = "none"
        best = current
        best_objective = objective_before
        for sign, candidate in candidates:
            objective = _hessian_weight_error_objective(W_ref, candidate, H)
            if objective < best_objective:
                best_sign = sign
                best = candidate
                best_objective = objective
            else:
                del candidate

        if best is current:
            if config.accept_only_improved:
                break
            # Keep the first candidate even if it does not improve the proxy
            # when explicitly requested for ablation purposes.
            best_sign, best = candidates[0]
            best_objective = _hessian_weight_error_objective(W_ref, best, H)
        else:
            for sign, candidate in candidates:
                if candidate is not best:
                    del candidate

        current = best
        objective_before = best_objective
        accepted_sweeps += 1
        chosen_signs.append(best_sign)

    info.update(
        {
            "applied": True,
            "accepted_sweeps": accepted_sweeps,
            "attempted_sweeps": attempted_sweeps,
            "superblock_size": superblock_size,
            "group_size": block_size,
            "groups_per_super": groups_per_super,
            "evict_groups_total": evict_groups_total,
            "retain_groups_total": retain_groups_total,
            "chosen_signs": chosen_signs,
            "objective_before": initial_objective,
            "objective_after": objective_before,
            "preserve_evict_groups": True,
            "relative_objective": objective_before / max(initial_objective, 1.0e-30),
        }
    )
    return current.to(dtype=quantized.dtype), info


def _build_obr_quant_order_perm(
    W: torch.Tensor,
    *,
    hessian: torch.Tensor,
    n_bit: int,
    symmetric: bool,
    block_size: int,
    mse: bool,
    k_cfg: dict[str, Any],
    config: _OBRQuantOrderConfig,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    info: dict[str, Any] = {
        "enabled": config.enabled,
        "applied": False,
        "alpha": config.alpha,
        "superblock_size": config.superblock_size,
        "selection": config.selection,
        "direction": config.direction,
    }
    if not config.enabled:
        return None, info
    if n_bit >= 16:
        info["reason"] = "bits>=16"
        return None, info
    if block_size <= 0:
        info["reason"] = "ungrouped_quantization"
        return None, info
    columns = int(W.shape[1])
    if columns % block_size != 0:
        raise ValueError(
            "OBR quant order requires in_features divisible by group size, "
            f"got {columns}/{block_size}."
        )
    superblock_size = int(
        config.superblock_size
        or k_cfg.get("superblock_size", 256)
        or 256
    )
    if superblock_size <= 0:
        raise ValueError(
            f"gptq.obr_quant_order.superblock_size must be positive, got {superblock_size}."
        )
    if superblock_size % block_size != 0:
        raise ValueError(
            "OBR quant order superblock_size must be divisible by group size, "
            f"got {superblock_size}/{block_size}."
        )
    if columns % superblock_size != 0:
        raise ValueError(
            "OBR quant order requires in_features divisible by superblock size, "
            f"got {columns}/{superblock_size}."
        )
    groups_per_super = superblock_size // block_size
    if groups_per_super < 2:
        info["reason"] = "groups_per_super<2"
        return None, info

    hdiag = torch.diag(hessian).clamp_min(0).to(device=W.device, dtype=torch.float32)
    quantized_probe: torch.Tensor | None = None
    if config.selection != "first":
        quantized_probe = _requantize_weight_with_gptq_format(
            W,
            n_bit=n_bit,
            symmetric=symmetric,
            block_size=block_size,
            mse=mse,
            k_cfg=k_cfg,
        ).to(dtype=torch.float32)

    pieces: list[torch.Tensor] = []
    evict_groups_total = 0
    retain_groups_total = 0
    changed_superblocks = 0
    for start in range(0, columns, superblock_size):
        groups = superblock_size // block_size
        evict_count = int(round(float(config.alpha) * groups))
        evict_count = min(max(evict_count, 1), groups - 1)
        group_ids = torch.arange(groups, device=W.device)
        if config.selection == "first":
            evict_local = group_ids[:evict_count]
        else:
            assert quantized_probe is not None
            block = slice(start, start + superblock_size)
            group_scores = _obr_quant_group_scores(
                W[:, block],
                quantized_probe[:, block],
                hdiag[block],
                group_size=block_size,
                selection=config.selection,
            )
            largest = config.direction == "high_first"
            evict_local = torch.topk(group_scores, k=evict_count, largest=largest).indices
        evict_mask = torch.zeros(groups, device=W.device, dtype=torch.bool)
        evict_mask[evict_local] = True
        retain_local = group_ids[~evict_mask]
        ordered_groups = torch.cat([evict_local, retain_local], dim=0)
        if not torch.equal(ordered_groups, group_ids):
            changed_superblocks += 1
        pieces.append(_expand_group_columns(ordered_groups, group_size=block_size, offset=start))
        evict_groups_total += int(evict_local.numel())
        retain_groups_total += int(retain_local.numel())
    perm = torch.cat(pieces, dim=0)
    info.update(
        {
            "applied": True,
            "group_size": block_size,
            "superblock_size": superblock_size,
            "groups_per_super": groups_per_super,
            "evict_groups_total": evict_groups_total,
            "retain_groups_total": retain_groups_total,
            "changed_superblocks": changed_superblocks,
        }
    )
    return perm, info


def _build_obr_quant_correction_target(
    W: torch.Tensor,
    quantized: torch.Tensor,
    *,
    hessian: torch.Tensor,
    group_size: int,
    superblock_size: int,
    alpha: float,
    beta: float,
    damp: float,
    selection: str,
    sign: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    target = W.clone()
    columns = int(W.shape[1])
    device = W.device
    hdiag = torch.diag(hessian).clamp_min(0).to(device=device, dtype=torch.float32)
    evict_groups_total = 0
    retain_groups_total = 0
    retain_column_chunks: list[torch.Tensor] = []
    for start in range(0, columns, superblock_size):
        end = start + superblock_size
        groups = superblock_size // group_size
        evict_count = int(round(float(alpha) * groups))
        evict_count = min(max(evict_count, 1), groups - 1)
        group_ids = torch.arange(groups, device=device)
        if selection == "first":
            evict_local = group_ids[:evict_count]
        else:
            group_scores = _obr_quant_group_scores(
                W[:, start:end],
                quantized[:, start:end],
                hdiag[start:end],
                group_size=group_size,
                selection=selection,
            )
            evict_local = torch.topk(group_scores, k=evict_count, largest=True).indices
        retain_mask = torch.ones(groups, device=device, dtype=torch.bool)
        retain_mask[evict_local] = False
        retain_local = group_ids[retain_mask]
        evict_cols = _expand_group_columns(evict_local, group_size=group_size, offset=start)
        retain_cols = _expand_group_columns(retain_local, group_size=group_size, offset=start)
        if evict_cols.numel() == 0 or retain_cols.numel() == 0:
            continue
        retain_column_chunks.append(retain_cols)

        e_evict = W[:, evict_cols] - quantized[:, evict_cols]
        h_er = hessian[evict_cols][:, retain_cols]
        h_rr = hessian[retain_cols][:, retain_cols].clone()
        local_damp = float(damp)
        if local_damp <= 0.0:
            local_damp = float(torch.diag(h_rr).mean().item()) * 1.0e-4
        correction_rhs = e_evict.matmul(h_er)
        chol = _cholesky_with_damp(h_rr, local_damp)
        delta = torch.cholesky_solve(correction_rhs.t(), chol).t()
        if sign == "negative":
            delta.neg_()
        target[:, retain_cols] = W[:, retain_cols] + float(beta) * delta
        evict_groups_total += int(evict_local.numel())
        retain_groups_total += int(retain_local.numel())
    if retain_column_chunks:
        retain_columns = torch.cat(retain_column_chunks, dim=0)
    else:
        retain_columns = torch.empty(0, device=device, dtype=torch.long)
    return target, {
        "evict_groups": evict_groups_total,
        "retain_groups": retain_groups_total,
        "retain_columns": retain_columns,
    }


def _obr_quant_group_scores(
    W: torch.Tensor,
    quantized: torch.Tensor,
    hdiag: torch.Tensor,
    *,
    group_size: int,
    selection: str,
) -> torch.Tensor:
    rows, columns = W.shape
    groups = columns // group_size
    err2 = (W - quantized).square().reshape(rows, groups, group_size)
    if selection == "hessian_error":
        weights = hdiag.reshape(groups, group_size).clamp_min(1.0e-12)
        return (err2 * weights.unsqueeze(0)).sum(dim=(0, 2))
    if selection == "mse":
        return err2.sum(dim=(0, 2))
    raise ValueError(f"Unsupported OBR quant correction selection: {selection!r}.")


def _expand_group_columns(
    groups: torch.Tensor,
    *,
    group_size: int,
    offset: int,
) -> torch.Tensor:
    if groups.numel() == 0:
        return torch.empty(0, device=groups.device, dtype=torch.long)
    local = groups.to(dtype=torch.long).unsqueeze(1) * int(group_size)
    local = local + torch.arange(group_size, device=groups.device, dtype=torch.long).unsqueeze(0)
    return local.reshape(-1) + int(offset)


def _requantize_weight_with_gptq_format(
    target: torch.Tensor,
    *,
    n_bit: int,
    symmetric: bool,
    block_size: int,
    mse: bool,
    k_cfg: dict[str, Any],
) -> torch.Tensor:
    quantizer = _make_quantizer(
        weight=target,
        n_bit=n_bit,
        symmetric=symmetric,
        block_size=block_size,
        mse=mse,
    )
    _apply_gptq_k_param_quantization(quantizer, target, k_cfg=k_cfg)
    return quantizer.fake_quantize(target)


def _hessian_weight_error_objective(
    W: torch.Tensor,
    quantized: torch.Tensor,
    hessian: torch.Tensor,
) -> float:
    err = (W - quantized).to(dtype=torch.float32)
    value = err.matmul(hessian.to(device=err.device, dtype=torch.float32)).mul(err).sum()
    return float(value.clamp_min(0.0).item())


def _gptq_quantize_with_params(
    W: torch.Tensor,
    *,
    quantizer: _WeightQuantizer,
    hessian_inverse_chol: torch.Tensor,
    blocksize: int,
    gptaq_p1: torch.Tensor | None = None,
    rescomp_p2: torch.Tensor | None = None,
    original_weight: torch.Tensor | None = None,
    rescomp_mode: str = "auto",
) -> torch.Tensor:
    columns = W.shape[1]
    row_count = W.shape[0]
    scale_matrix = _rowwise_param_matrix(quantizer.scale, row_count, W.device)
    zero_matrix = _rowwise_param_matrix(quantizer.zero, row_count, W.device)
    maxq = quantizer.maxq.to(W.device)

    Q = torch.zeros_like(W)
    W_work = W.clone()
    W_original = (
        original_weight.to(device=W.device, dtype=torch.float32).clone()
        if original_weight is not None
        else None
    )
    Hinv = hessian_inverse_chol.to(device=W.device, dtype=torch.float32)
    P1 = gptaq_p1.to(device=W.device, dtype=torch.float32) if gptaq_p1 is not None else None
    P2 = rescomp_p2.to(device=W.device, dtype=torch.float32) if rescomp_p2 is not None else None
    if P2 is not None and W_original is None:
        raise ValueError("rescomp_p2 requires original_weight.")
    resolved_rescomp_mode = (
        _resolve_rescomp_update_mode(rescomp_mode, quantizer.bits) if P2 is not None else "none"
    )
    for i1 in range(0, columns, blocksize):
        i2 = min(i1 + blocksize, columns)
        count = i2 - i1
        W1 = W_work[:, i1:i2].clone()
        W0_1 = W_original[:, i1:i2].clone() if W_original is not None else None
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        P1_1 = P1[i1:i2, i1:i2] if P1 is not None else None
        P2_1 = P2[i1:i2, i1:i2] if P2 is not None else None

        for i in range(count):
            col_idx = i1 + i
            w = W1[:, i].clone()
            w0 = W0_1[:, i] if W0_1 is not None else None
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
            if resolved_rescomp_mode == "allw":
                if i + 1 < count:
                    W1[:, i + 1 :] -= err1.unsqueeze(1).matmul(
                        Hinv1[i, i + 1 :].unsqueeze(0)
                    )
                    if P1_1 is not None:
                        W1[:, i + 1 :] += w.unsqueeze(1).matmul(
                            P1_1[i, i + 1 :].unsqueeze(0)
                        )
                    if P2_1 is not None:
                        if w0 is None:
                            raise AssertionError("internal error: missing original ResComp column")
                        W1[:, i + 1 :] += (w0 - w).unsqueeze(1).matmul(
                            P2_1[i, i + 1 :].unsqueeze(0)
                        )
            else:
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                if P1_1 is not None:
                    W1[:, i:] += w.unsqueeze(1).matmul(P1_1[i, i:].unsqueeze(0))
                if P2_1 is not None:
                    if w0 is None:
                        raise AssertionError("internal error: missing original ResComp column")
                    W1[:, i:] += (w0 - w).unsqueeze(1).matmul(P2_1[i, i:].unsqueeze(0))
            Err1[:, i] = err1

        Q[:, i1:i2] = Q1
        if i2 < columns:
            W_work[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
            compensated_block = W1
            if resolved_rescomp_mode == "allw":
                compensated_block = _clamp_weight_block_to_quant_bounds(
                    W1,
                    quantizer=quantizer,
                    scale_matrix=scale_matrix,
                    zero_matrix=zero_matrix,
                    col_start=i1,
                    col_end=i2,
                )
            if P1 is not None:
                W_work[:, i2:] += compensated_block.matmul(P1[i1:i2, i2:])
            if P2 is not None:
                if W_original is None:
                    raise AssertionError("internal error: missing original ResComp block")
                W_work[:, i2:] += (W_original[:, i1:i2] - compensated_block).matmul(
                    P2[i1:i2, i2:]
                )
    return Q


def _resolve_rescomp_update_mode(mode: str, bits: int) -> str:
    value = str(mode or "auto").lower().replace("-", "_")
    aliases = {
        "reference": "auto",
        "ref": "auto",
        "rescomp": "auto",
        "original": "org",
        "gptaq": "org",
        "all_w": "allw",
    }
    value = aliases.get(value, value)
    if value == "auto":
        return "org" if int(bits) == 2 else "allw"
    if value not in {"org", "allw"}:
        raise ValueError(f"Unsupported ResComp update mode: {mode!r}. Use auto, org, or allw.")
    return value


def _clamp_weight_block_to_quant_bounds(
    W: torch.Tensor,
    *,
    quantizer: _WeightQuantizer,
    scale_matrix: torch.Tensor,
    zero_matrix: torch.Tensor,
    col_start: int,
    col_end: int,
) -> torch.Tensor:
    scale = _column_param_slice(scale_matrix, col_start, col_end)
    maxq = quantizer.maxq.to(device=W.device, dtype=W.dtype)
    if quantizer.sym:
        lower = (-(maxq + 1) * scale).to(dtype=W.dtype)
        upper = (maxq * scale).to(dtype=W.dtype)
    else:
        zero = _column_param_slice(zero_matrix, col_start, col_end)
        lower = ((0 - zero) * scale).to(dtype=W.dtype)
        upper = ((maxq - zero) * scale).to(dtype=W.dtype)
    return torch.minimum(torch.maximum(W, lower), upper)


def _asymmetric_calibration_matrices(
    *,
    hessian: torch.Tensor,
    hessian_inverse_chol: torch.Tensor,
    drift_cross: torch.Tensor,
    alpha: float,
    rescomp_alpha: float,
    rescomp: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    Hinv = hessian_inverse_chol.to(dtype=torch.float32)
    drift = drift_cross.to(device=Hinv.device, dtype=torch.float32)
    if drift.shape != Hinv.shape:
        raise ValueError(
            "GPTAQ drift-cross shape mismatch: "
            f"got {tuple(drift.shape)}, expected {tuple(Hinv.shape)}."
        )
    p1 = (drift.matmul(Hinv.t())).triu(diagonal=1).matmul(Hinv)
    p1.mul_(float(alpha))
    if not rescomp:
        return p1, None
    base = hessian.to(device=Hinv.device, dtype=torch.float32) + drift
    p2 = (base.matmul(Hinv.t())).triu(diagonal=1).matmul(Hinv)
    p2.mul_(float(rescomp_alpha))
    return p1, p2


def _compute_qep_delta(
    W: torch.Tensor,
    *,
    hessian: torch.Tensor,
    qep_cross: torch.Tensor,
    samples: float,
    damp: float,
    alpha: float,
) -> torch.Tensor:
    drift_cross = (
        qep_cross.to(device=W.device, dtype=torch.float32) / max(float(samples), 1.0)
    ).clone()
    if drift_cross.shape != hessian.shape:
        raise ValueError(
            "QEP cross-stat shape mismatch: "
            f"got {tuple(drift_cross.shape)}, expected {tuple(hessian.shape)}."
        )
    qep_term = -W.float().matmul(drift_cross)
    chol = _cholesky_with_damp(hessian, damp)
    solved_t = torch.cholesky_solve(qep_term.t(), chol)
    return (-float(alpha) * solved_t.t()).to(W.dtype)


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
    q = torch.clamp(torch.round(w / scale + zero), 0, maxq)
    return (scale * (q - zero)).to(w.dtype)


def _inverse_hessian_cholesky(H: torch.Tensor, damp: float) -> torch.Tensor:
    chol = _cholesky_with_damp(H, damp)
    inv = torch.cholesky_inverse(chol)
    return torch.linalg.cholesky(inv, upper=True)


def _cholesky_with_damp(H: torch.Tensor, damp: float) -> torch.Tensor:
    diag = torch.arange(H.shape[0], device=H.device)
    base = H.clone()
    last_error: Exception | None = None
    for multiplier in (1.0, 10.0, 100.0, 1000.0):
        trial = base.clone()
        trial[diag, diag] += float(damp) * multiplier
        try:
            return torch.linalg.cholesky(trial)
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


def _column_param_slice(param_matrix: torch.Tensor, col_start: int, col_end: int) -> torch.Tensor:
    if param_matrix.shape[1] == 1:
        return param_matrix[:, :1].expand(-1, col_end - col_start)
    return param_matrix[:, col_start:col_end]


def _capture_decoder_inputs(
    *,
    model: Any,
    decoder_parent: torch.nn.Module,
    first_layer: torch.nn.Module,
    calibration_batches: list[dict[str, Any]],
    device: str,
    cache_device: str,
) -> list[_LayerInputSample]:
    samples: list[_LayerInputSample] = []
    current_extras: dict[str, Any] = {}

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
                position_embeddings_by_type=dict(
                    current_extras.get("position_embeddings_by_type") or {}
                ),
                attention_mask_by_type=dict(
                    current_extras.get("attention_mask_by_type") or {}
                ),
                per_layer_inputs=current_extras.get("per_layer_inputs"),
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
                current_extras = _make_decoder_replay_extras(
                    decoder_parent=decoder_parent,
                    batch=batch,
                    cache_device=cache_device,
                )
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


def _make_reference_layer(
    layer: torch.nn.Module,
    *,
    qep_cfg: _QEPConfig,
    asym_cfg: _AsymmetricCalibrationConfig,
    device: str,
) -> torch.nn.Module | None:
    if not qep_cfg.enabled and not asym_cfg.enabled:
        return None
    reference_layer = copy.deepcopy(layer).to(device)
    reference_layer.eval()
    for param in reference_layer.parameters():
        param.requires_grad_(False)
    return reference_layer


def _collect_layer_hessians(
    *,
    model: Any,
    layer: torch.nn.Module,
    reference_layer: torch.nn.Module | None,
    layer_prefix: str,
    layers: list[torch.nn.Module],
    decoder_parent: torch.nn.Module,
    layer_index: int,
    modules: dict[str, torch.nn.Linear],
    device: str,
    samples: list[_LayerInputSample],
    calibration_batches: list[dict[str, Any]],
    hessian_device: str,
    hessian_aggregation: str,
    module_fisher_weights: dict[str, list[_TokenWeightSample]] | None,
    true_fisher_weights: list[_TokenWeightSample] | None,
    progress_label: str,
) -> dict[str, _HessianStats]:
    stats = {name: _HessianStats() for name in modules}
    handles = []
    current_inputs: dict[str, torch.Tensor] = {}
    reference_inputs: dict[str, torch.Tensor] = {}
    use_module_fisher = _uses_module_fisher_weights(hessian_aggregation)
    use_true_fisher = _is_true_fisher_hessian_aggregation(hessian_aggregation)

    def _make_capture_hook(store: dict[str, torch.Tensor], module_name: str):
        def _hook(_module: torch.nn.Module, inputs: tuple[Any, ...]) -> None:
            flat = _flatten_module_input(inputs)
            if flat is not None:
                store[module_name] = flat

        return _hook

    for name, module in modules.items():
        handles.append(module.register_forward_pre_hook(_make_capture_hook(current_inputs, name)))
    if reference_layer is not None:
        for name in modules:
            suffix = name.removeprefix(layer_prefix + ".")
            if suffix == name:
                raise RuntimeError(f"Could not map GPTQ module to reference layer: {name}")
            reference_module = get_named_module(reference_layer, suffix)
            if not isinstance(reference_module, torch.nn.Linear):
                raise RuntimeError(f"QEP reference module is not Linear: {name} -> {suffix}")
            handles.append(
                reference_module.register_forward_pre_hook(
                    _make_capture_hook(reference_inputs, name)
                )
            )

    try:
        iterator = log.progress(samples, progress_label, total=len(samples))
        if use_module_fisher:
            if module_fisher_weights is None:
                raise RuntimeError("Module Fisher GPTQ requires precomputed token weights.")
            if len(calibration_batches) != len(samples):
                raise RuntimeError(
                    "Fisher GPTQ requires calibration batch/sample alignment: "
                    f"{len(calibration_batches)} batches vs {len(samples)} layer samples."
                )
            for name in modules:
                weights = module_fisher_weights.get(name)
                if weights is None or len(weights) != len(samples):
                    raise RuntimeError(
                        "Module Fisher GPTQ has missing token weights for "
                        f"{name}: {0 if weights is None else len(weights)} vs {len(samples)}."
                    )
            with torch.no_grad():
                for sample_index, sample in enumerate(iterator):
                    current_inputs.clear()
                    reference_inputs.clear()
                    output = _forward_layer_sample(
                        layer,
                        sample,
                        decoder_parent=decoder_parent,
                        layer_index=layer_index,
                        device=device,
                    )
                    del output
                    if reference_layer is not None:
                        reference_output = _forward_layer_sample(
                            reference_layer,
                            sample,
                            decoder_parent=decoder_parent,
                            layer_index=layer_index,
                            device=device,
                        )
                        del reference_output
                    for name in modules:
                        flat = current_inputs.get(name)
                        if flat is None:
                            continue
                        target_flat = reference_inputs.get(name)
                        if reference_layer is not None and target_flat is None:
                            raise RuntimeError(f"QEP reference input was not captured for {name}.")
                        weight_sample = module_fisher_weights[name][sample_index]
                        _accumulate_second_order_stats(
                            stats[name],
                            flat,
                            target_flat=target_flat,
                            token_weights=weight_sample.weights,
                            token_weight_normalizer=weight_sample.normalizer,
                            hessian_device=hessian_device,
                            hessian_aggregation=hessian_aggregation,
                        )
                    _cleanup_memory()
        elif use_true_fisher:
            if len(calibration_batches) != len(samples):
                raise RuntimeError(
                    "True-Fisher GPTQ requires calibration batch/sample alignment: "
                    f"{len(calibration_batches)} batches vs {len(samples)} layer samples."
                )
            if true_fisher_weights is None or len(true_fisher_weights) != len(samples):
                raise RuntimeError(
                    "True-Fisher GPTQ requires precomputed token weights: "
                    f"{0 if true_fisher_weights is None else len(true_fisher_weights)} "
                    f"vs {len(samples)} layer samples."
                )
            with torch.no_grad():
                for sample_index, sample in enumerate(iterator):
                    current_inputs.clear()
                    reference_inputs.clear()
                    output = _forward_layer_sample(
                        layer,
                        sample,
                        decoder_parent=decoder_parent,
                        layer_index=layer_index,
                        device=device,
                    )
                    del output
                    if reference_layer is not None:
                        reference_output = _forward_layer_sample(
                            reference_layer,
                            sample,
                            decoder_parent=decoder_parent,
                            layer_index=layer_index,
                            device=device,
                        )
                        del reference_output
                    weight_sample = true_fisher_weights[sample_index]
                    for name in modules:
                        flat = current_inputs.get(name)
                        if flat is None:
                            continue
                        target_flat = reference_inputs.get(name)
                        if reference_layer is not None and target_flat is None:
                            raise RuntimeError(f"QEP reference input was not captured for {name}.")
                        _accumulate_second_order_stats(
                            stats[name],
                            flat,
                            target_flat=target_flat,
                            token_weights=weight_sample.weights,
                            token_weight_normalizer=weight_sample.normalizer,
                            hessian_device=hessian_device,
                            hessian_aggregation=hessian_aggregation,
                        )
                    _cleanup_memory()
        else:
            with torch.no_grad():
                for sample in iterator:
                    current_inputs.clear()
                    reference_inputs.clear()
                    output = _forward_layer_sample(
                        layer,
                        sample,
                        decoder_parent=decoder_parent,
                        layer_index=layer_index,
                        device=device,
                    )
                    del output
                    if reference_layer is not None:
                        reference_output = _forward_layer_sample(
                            reference_layer,
                            sample,
                            decoder_parent=decoder_parent,
                            layer_index=layer_index,
                            device=device,
                        )
                        del reference_output
                    for name in modules:
                        flat = current_inputs.get(name)
                        if flat is None:
                            continue
                        target_flat = reference_inputs.get(name)
                        if reference_layer is not None and target_flat is None:
                            raise RuntimeError(f"QEP reference input was not captured for {name}.")
                        _accumulate_second_order_stats(
                            stats[name],
                            flat,
                            target_flat=target_flat,
                            token_weights=None,
                            token_weight_normalizer=None,
                            hessian_device=hessian_device,
                            hessian_aggregation=hessian_aggregation,
                        )
    finally:
        for handle in handles:
            handle.remove()
    return stats


def _collect_empirical_fisher_weights(
    *,
    model: Any,
    decoder_parent: torch.nn.Module,
    layers: list[torch.nn.Module],
    modules: dict[str, torch.nn.Linear],
    samples: list[_LayerInputSample],
    calibration_batches: list[dict[str, Any]],
    device: str,
    cache_device: str,
) -> dict[str, list[_TokenWeightSample]]:
    if len(calibration_batches) != len(samples):
        raise RuntimeError(
            "Empirical Fisher GPTQ requires calibration batch/sample alignment: "
            f"{len(calibration_batches)} batches vs {len(samples)} layer samples."
        )
    output_by_name: dict[str, torch.Tensor] = {}
    weights_by_name: dict[str, list[_TokenWeightSample]] = {name: [] for name in modules}
    handles = []
    parameter_requires_grad = [(param, bool(param.requires_grad)) for param in model.parameters()]
    model.requires_grad_(False)

    def _make_output_hook(module_name: str):
        def _hook(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
            if not isinstance(output, torch.Tensor) or not torch.is_floating_point(output):
                return output
            tracked = output
            if not tracked.requires_grad:
                tracked = output.detach().requires_grad_(True)
            tracked.retain_grad()
            output_by_name[module_name] = tracked
            return tracked

        return _hook

    for name, module in modules.items():
        handles.append(module.register_forward_hook(_make_output_hook(name)))

    try:
        with torch.enable_grad():
            iterator = log.progress(
                zip(samples, calibration_batches),
                "gptq empirical fisher prepass",
                total=len(calibration_batches),
            )
            for sample, batch in iterator:
                output_by_name.clear()
                labels = _labels_from_batch(batch, device=device)
                token_weight_normalizer = _next_token_valid_count(labels)
                model.zero_grad(set_to_none=True)
                loss = _forward_decoder_tail_loss(
                    model=model,
                    decoder_parent=decoder_parent,
                    layers=layers,
                    start_layer_index=0,
                    sample=sample,
                    labels=labels,
                    device=device,
                    loss_reduction="sum",
                )
                loss.backward()
                del loss, labels
                for name in modules:
                    output = output_by_name.get(name)
                    if output is None or output.grad is None:
                        raise RuntimeError(f"Empirical Fisher did not collect output grad for {name}.")
                    grad = output.grad.detach().reshape(-1, output.grad.shape[-1])
                    token_weights = grad.square().sum(dim=1) / max(int(grad.shape[-1]), 1)
                    weights_by_name[name].append(
                        _TokenWeightSample(
                            weights=_detach_cache_value(token_weights, cache_device=cache_device),
                            normalizer=token_weight_normalizer,
                        )
                    )
                _cleanup_memory()
    finally:
        for handle in handles:
            handle.remove()
        for param, requires_grad in parameter_requires_grad:
            param.requires_grad_(requires_grad)
    return weights_by_name


def _collect_true_mc_fisher_weights(
    *,
    model: Any,
    decoder_parent: torch.nn.Module,
    layers: list[torch.nn.Module],
    modules: dict[str, torch.nn.Linear],
    samples: list[_LayerInputSample],
    calibration_batches: list[dict[str, Any]],
    device: str,
    cache_device: str,
    fisher_cfg: _FisherWeightConfig,
) -> dict[str, list[_TokenWeightSample]]:
    if len(calibration_batches) != len(samples):
        raise RuntimeError(
            "MC Fisher GPTQ requires calibration batch/sample alignment: "
            f"{len(calibration_batches)} batches vs {len(samples)} layer samples."
        )
    weights_by_name: dict[str, list[_TokenWeightSample]] = {name: [] for name in modules}
    handles = []
    output_by_name: dict[str, torch.Tensor] = {}
    parameter_requires_grad: list[tuple[torch.nn.Parameter, bool]] = []

    for param in model.parameters():
        parameter_requires_grad.append((param, param.requires_grad))
        param.requires_grad_(False)

    def _make_output_hook(module_name: str):
        def _hook(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
            if isinstance(output, tuple):
                if not output:
                    return output
                first = output[0]
                if not isinstance(first, torch.Tensor) or not torch.is_floating_point(first):
                    return output
                tracked = first
                if not tracked.requires_grad:
                    tracked = first.detach().requires_grad_(True)
                tracked.retain_grad()
                output_by_name[module_name] = tracked
                return (tracked, *output[1:])
            if not isinstance(output, torch.Tensor) or not torch.is_floating_point(output):
                return output
            tracked = output
            if not tracked.requires_grad:
                tracked = output.detach().requires_grad_(True)
            tracked.retain_grad()
            output_by_name[module_name] = tracked
            return tracked

        return _hook

    for name, module in modules.items():
        handles.append(module.register_forward_hook(_make_output_hook(name)))

    try:
        with torch.enable_grad():
            iterator = log.progress(
                zip(samples, calibration_batches),
                "gptq true MC fisher prepass",
                total=len(calibration_batches),
            )
            for sample_index, (sample, batch) in enumerate(iterator):
                labels = _labels_from_batch(batch, device=device)
                token_weight_normalizer = _next_token_valid_count(labels)
                accumulated: dict[str, torch.Tensor] = {}
                for mc_index in range(fisher_cfg.mc_samples):
                    output_by_name.clear()
                    model.zero_grad(set_to_none=True)
                    loss = _forward_decoder_tail_loss(
                        model=model,
                        decoder_parent=decoder_parent,
                        layers=layers,
                        start_layer_index=0,
                        sample=sample,
                        labels=labels,
                        device=device,
                        loss_reduction="sum",
                        sample_labels_seed=_mc_sample_seed(fisher_cfg.seed, sample_index, mc_index),
                    )
                    loss.backward()
                    del loss
                    for name in modules:
                        output = output_by_name.get(name)
                        if output is None or output.grad is None:
                            raise RuntimeError(f"MC Fisher did not collect output grad for {name}.")
                        grad = output.grad.detach().reshape(-1, output.grad.shape[-1])
                        token_weights = grad.square().sum(dim=1) / max(int(grad.shape[-1]), 1)
                        if name in accumulated:
                            accumulated[name].add_(token_weights)
                        else:
                            accumulated[name] = token_weights.clone()
                    _cleanup_memory()

                for name in modules:
                    token_weights = accumulated[name] / float(fisher_cfg.mc_samples)
                    weights_by_name[name].append(
                        _TokenWeightSample(
                            weights=_detach_cache_value(token_weights, cache_device=cache_device),
                            normalizer=token_weight_normalizer,
                        )
                    )
                del labels
                _cleanup_memory()
    finally:
        for handle in handles:
            handle.remove()
        for param, requires_grad in parameter_requires_grad:
            param.requires_grad_(requires_grad)
    return weights_by_name


def _collect_true_fisher_weights(
    *,
    model: Any,
    decoder_parent: torch.nn.Module,
    layers: list[torch.nn.Module],
    samples: list[_LayerInputSample],
    calibration_batches: list[dict[str, Any]],
    device: str,
    cache_device: str,
) -> list[_TokenWeightSample]:
    if len(calibration_batches) != len(samples):
        raise RuntimeError(
            "True-Fisher GPTQ requires calibration batch/sample alignment: "
            f"{len(calibration_batches)} batches vs {len(samples)} layer samples."
        )
    weights: list[_TokenWeightSample] = []
    with torch.no_grad():
        iterator = log.progress(
            zip(samples, calibration_batches),
            "gptq true fisher prepass",
            total=len(calibration_batches),
        )
        for sample, batch in iterator:
            labels = _labels_from_batch(batch, device=device)
            token_weight_normalizer = _next_token_valid_count(labels)
            true_scalar_state: dict[str, torch.Tensor] = {}
            loss = _forward_decoder_tail_loss(
                model=model,
                decoder_parent=decoder_parent,
                layers=layers,
                start_layer_index=0,
                sample=sample,
                labels=labels,
                device=device,
                true_scalar_sink=true_scalar_state,
            )
            del loss, labels
            token_weights = true_scalar_state.get("value")
            if token_weights is None:
                raise RuntimeError("True-Fisher GPTQ did not collect token weights.")
            weights.append(
                _TokenWeightSample(
                    weights=_detach_cache_value(token_weights, cache_device=cache_device),
                    normalizer=token_weight_normalizer,
                )
            )
            _cleanup_memory()
    return weights


def _postprocess_module_fisher_weights(
    weights_by_name: dict[str, list[_TokenWeightSample]],
    *,
    config: _FisherWeightConfig,
    kind: str,
) -> tuple[dict[str, list[_TokenWeightSample]], dict[str, Any] | None]:
    if not weights_by_name:
        return weights_by_name, None
    processed: dict[str, list[_TokenWeightSample]] = {}
    module_summaries: list[dict[str, Any]] = []
    for name, samples in weights_by_name.items():
        processed_samples, summary = _postprocess_token_weight_samples(samples, config=config)
        processed[name] = processed_samples
        module_summaries.append({"name": name, **summary})
    if not config.diagnostics:
        return processed, None

    finite_neff = [
        float(item["neff_ratio"])
        for item in module_summaries
        if item.get("neff_ratio") is not None
    ]
    finite_pareto = [
        float(item["pareto_k"])
        for item in module_summaries
        if item.get("pareto_k") is not None
    ]
    worst_neff = sorted(
        module_summaries,
        key=lambda item: (
            float(item["neff_ratio"]) if item.get("neff_ratio") is not None else float("inf"),
            str(item["name"]),
        ),
    )[:20]
    worst_top = sorted(
        module_summaries,
        key=lambda item: (
            -float(item["top1_weight_share"] or 0.0),
            str(item["name"]),
        ),
    )[:20]
    return processed, {
        "kind": kind,
        "mc_samples": config.mc_samples,
        "clip_quantile": config.clip_quantile,
        "mix_with_token": config.mix_with_token,
        "module_count": len(module_summaries),
        "min_neff_ratio": min(finite_neff) if finite_neff else None,
        "max_pareto_k": max(finite_pareto) if finite_pareto else None,
        "max_top1_weight_share": max(
            float(item["top1_weight_share"] or 0.0) for item in module_summaries
        ),
        "worst_neff_modules": worst_neff,
        "highest_top1_share_modules": worst_top,
        "module_summaries": module_summaries if config.store_module_summaries else None,
    }


def _postprocess_token_weight_samples(
    samples: list[_TokenWeightSample],
    *,
    config: _FisherWeightConfig,
) -> tuple[list[_TokenWeightSample], dict[str, Any]]:
    if not samples:
        return samples, _empty_weight_summary()
    flat = torch.cat(
        [sample.weights.detach().to(device="cpu", dtype=torch.float32).reshape(-1) for sample in samples]
    )
    positive = flat[flat > 0]
    if positive.numel() == 0:
        return samples, _empty_weight_summary(total_n=int(flat.numel()))

    clip_threshold: float | None = None
    if config.clip_quantile is not None:
        if config.clip_quantile >= 1.0:
            clip_threshold = float(positive.max().item())
        else:
            clip_threshold = float(torch.quantile(positive, float(config.clip_quantile)).item())
        flat = flat.clamp_max(clip_threshold)

    rescale = config.clip_quantile is not None or config.mix_with_token > 0.0
    if rescale:
        rescale_positive = flat[flat > 0]
        mean = float(rescale_positive.mean().item()) if rescale_positive.numel() else 0.0
        if mean > 0.0:
            valid = flat > 0
            flat = flat / mean
            if config.mix_with_token > 0.0:
                baseline = valid.to(dtype=torch.float32)
                flat = (1.0 - config.mix_with_token) * flat + config.mix_with_token * baseline
                flat = torch.where(valid, flat, torch.zeros_like(flat))

    processed: list[_TokenWeightSample] = []
    offset = 0
    for sample in samples:
        count = int(sample.weights.numel())
        reshaped = flat[offset : offset + count].reshape(sample.weights.shape)
        processed.append(
            _TokenWeightSample(
                weights=reshaped.to(device=sample.weights.device, dtype=sample.weights.dtype),
                normalizer=sample.normalizer,
            )
        )
        offset += count

    summary = _summarize_weight_tensor(
        flat,
        clip_threshold=clip_threshold,
        config=config,
    )
    return processed, summary


def _summarize_weight_tensor(
    weights: torch.Tensor,
    *,
    clip_threshold: float | None,
    config: _FisherWeightConfig,
) -> dict[str, Any]:
    weights = weights.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    positive = weights[weights > 0]
    if positive.numel() == 0:
        return _empty_weight_summary(total_n=int(weights.numel()))
    n = int(positive.numel())
    sum_w = float(positive.sum().item())
    sum_w2 = float(positive.square().sum().item())
    neff = (sum_w * sum_w / sum_w2) if sum_w2 > 0.0 else 0.0
    sorted_weights = torch.sort(positive, descending=True).values
    top1 = float(sorted_weights[0].item() / sum_w) if sum_w > 0.0 else 0.0
    top20_count = min(20, n)
    top20 = float(sorted_weights[:top20_count].sum().item() / sum_w) if sum_w > 0.0 else 0.0
    quantiles = torch.quantile(
        positive,
        torch.tensor([0.5, 0.9, 0.99], dtype=torch.float32),
    )
    pareto = _psis_diagnostic(positive) if config.pareto_diagnostics else {}
    return {
        "total_n": int(weights.numel()),
        "positive_n": n,
        "mean": float(positive.mean().item()),
        "p50": float(quantiles[0].item()),
        "p90": float(quantiles[1].item()),
        "p99": float(quantiles[2].item()),
        "max": float(positive.max().item()),
        "neff": neff,
        "neff_ratio": neff / max(float(n), 1.0),
        "top1_weight_share": top1,
        "top20_weight_share": top20,
        "clip_threshold": clip_threshold,
        "pareto_k": pareto.get("pareto_k"),
        "pareto_method": pareto.get("pareto_method"),
        "tail_m": pareto.get("tail_m"),
    }


def _empty_weight_summary(total_n: int = 0) -> dict[str, Any]:
    return {
        "total_n": total_n,
        "positive_n": 0,
        "mean": None,
        "p50": None,
        "p90": None,
        "p99": None,
        "max": None,
        "neff": 0.0,
        "neff_ratio": None,
        "top1_weight_share": None,
        "top20_weight_share": None,
        "clip_threshold": None,
        "pareto_k": None,
        "pareto_method": None,
        "tail_m": None,
    }


def _psis_diagnostic(positive_weights: torch.Tensor) -> dict[str, Any]:
    n = int(positive_weights.numel())
    tail_m = min(max(5, int(0.2 * n)), max(5, int(3 * math.sqrt(max(n, 1)))))
    if n < 10 or tail_m >= n:
        return {"tail_m": tail_m, "pareto_k": None, "pareto_method": "insufficient_tail"}
    log_weights = positive_weights.log().detach().cpu().double().numpy()
    try:
        import arviz as az  # type: ignore

        _smoothed, khat = az.psislw(log_weights)
        khat_value = khat.item() if hasattr(khat, "item") else float(khat)
        return {"tail_m": tail_m, "pareto_k": float(khat_value), "pareto_method": "arviz.psislw"}
    except Exception:
        pass

    sorted_weights = torch.sort(positive_weights.detach().cpu().float()).values
    threshold = sorted_weights[-tail_m - 1]
    excess = (sorted_weights[-tail_m:] - threshold).numpy()
    if float(excess.max()) <= 0.0:
        return {"tail_m": tail_m, "pareto_k": None, "pareto_method": "flat_tail"}
    try:
        from scipy.stats import genpareto  # type: ignore

        shape, _loc, _scale = genpareto.fit(excess, floc=0)
        return {"tail_m": tail_m, "pareto_k": float(shape), "pareto_method": "scipy.genpareto"}
    except Exception:
        return {"tail_m": tail_m, "pareto_k": None, "pareto_method": "unavailable"}


def _mc_sample_seed(base_seed: int, sample_index: int, mc_index: int) -> int:
    return int(base_seed) + 1_000_003 * int(sample_index) + 9_176 * int(mc_index)


def _flatten_module_input(inputs: tuple[Any, ...]) -> torch.Tensor | None:
    if not inputs:
        return None
    x = inputs[0]
    if not isinstance(x, torch.Tensor) or x.numel() == 0:
        return None
    if not torch.is_floating_point(x):
        return None
    return x.detach().reshape(-1, x.shape[-1])


def _accumulate_second_order_stats(
    entry: _HessianStats,
    flat: torch.Tensor,
    *,
    target_flat: torch.Tensor | None,
    token_weights: torch.Tensor | None,
    token_weight_normalizer: float | None,
    hessian_device: str,
    hessian_aggregation: str,
) -> None:
    target_device = flat.device if hessian_device == "module" else torch.device(hessian_device)
    flat = flat.to(device=target_device, dtype=torch.float32)
    row_count = int(flat.shape[0])
    if token_weights is not None:
        weights = token_weights.to(device=target_device, dtype=torch.float32).reshape(-1)
        aligned_rows = min(row_count, int(weights.numel()))
        flat = flat[:aligned_rows]
        weights = weights[:aligned_rows].clamp_min(0.0)
        row_count = aligned_rows
        if target_flat is not None:
            target_flat = target_flat[:aligned_rows]
    if entry.hessian is None:
        entry.hessian = torch.zeros(
            (flat.shape[-1], flat.shape[-1]),
            device=flat.device,
            dtype=torch.float32,
        )
    if hessian_aggregation == "token":
        sample_weight = 1.0
        normalizer_increment = float(row_count)
    elif hessian_aggregation == "maca":
        sample_weight = 1.0 / max(row_count, 1)
        normalizer_increment = 1.0
    elif hessian_aggregation in {"fisher_emp", "fisher_true", "fisher_true_mc"}:
        sample_weight = 1.0
        normalizer_increment = float(
            row_count if token_weight_normalizer is None else token_weight_normalizer
        )
    elif hessian_aggregation == "fisher_emp_maca":
        sample_weight = 1.0
        normalizer_increment = 1.0
    else:
        raise ValueError(f"Unsupported hessian_aggregation: {hessian_aggregation!r}")

    if token_weights is None:
        entry.hessian.addmm_(flat.t(), flat, alpha=sample_weight)
    else:
        if hessian_aggregation == "fisher_emp_maca":
            weights = weights / max(row_count, 1)
        weighted_flat = flat * weights.unsqueeze(1)
        entry.hessian.addmm_(flat.t(), weighted_flat, alpha=sample_weight)
    if target_flat is not None:
        target_flat = target_flat.to(device=target_device, dtype=torch.float32)
        if target_flat.shape != flat.shape:
            raise ValueError(
                "QEP target/current activation shape mismatch: "
                f"target={tuple(target_flat.shape)} current={tuple(flat.shape)}."
            )
        if entry.qep_cross is None:
            entry.qep_cross = torch.zeros_like(entry.hessian)
        if token_weights is None:
            entry.qep_cross.addmm_((target_flat - flat).t(), flat, alpha=sample_weight)
        else:
            entry.qep_cross.addmm_((target_flat - flat).t(), weighted_flat, alpha=sample_weight)
    entry.samples += normalizer_increment
    entry.token_count += row_count
    entry.sequence_count += 1


def _propagate_layer_samples(
    *,
    layer: torch.nn.Module,
    decoder_parent: torch.nn.Module,
    layer_index: int,
    samples: list[_LayerInputSample],
    device: str,
    cache_device: str,
    progress_label: str,
) -> list[_LayerInputSample]:
    next_samples: list[_LayerInputSample] = []
    with torch.no_grad():
        for sample in log.progress(samples, progress_label, total=len(samples)):
            output, updated_kwargs = _forward_layer_sample_with_kwargs(
                layer,
                sample,
                decoder_parent=decoder_parent,
                layer_index=layer_index,
                device=device,
            )
            hidden_state = _extract_layer_hidden_state(output)
            cached_hidden = _detach_cache_value(hidden_state, cache_device=cache_device)
            if not isinstance(cached_hidden, torch.Tensor):
                raise RuntimeError("GPTQ could not cache propagated decoder hidden_states.")
            next_samples.append(
                _LayerInputSample(
                    hidden_state=cached_hidden,
                    args_tail=sample.args_tail,
                    kwargs=_cache_updated_layer_kwargs(
                        original=sample.kwargs,
                        updated=updated_kwargs,
                        cache_device=cache_device,
                    ),
                    position_embeddings_by_type=sample.position_embeddings_by_type,
                    attention_mask_by_type=sample.attention_mask_by_type,
                    per_layer_inputs=sample.per_layer_inputs,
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


def _make_decoder_replay_extras(
    *,
    decoder_parent: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    cache_device: str,
) -> dict[str, Any]:
    if not hasattr(decoder_parent, "config"):
        return {}
    config = getattr(decoder_parent, "config")
    input_ids = batch.get("input_ids")
    if input_ids is None or not hasattr(decoder_parent, "embed_tokens"):
        return {}

    with torch.no_grad():
        inputs_embeds = decoder_parent.embed_tokens(input_ids)
        position_ids = batch.get("position_ids")
        if position_ids is None:
            position_ids = torch.arange(
                inputs_embeds.shape[1],
                device=inputs_embeds.device,
                dtype=torch.long,
            ).unsqueeze(0)

        per_layer_inputs = None
        if bool(getattr(config, "hidden_size_per_layer_input", 0)):
            get_per_layer_inputs = getattr(decoder_parent, "get_per_layer_inputs", None)
            project_per_layer_inputs = getattr(decoder_parent, "project_per_layer_inputs", None)
            if callable(get_per_layer_inputs) and callable(project_per_layer_inputs):
                per_layer_inputs = get_per_layer_inputs(input_ids, inputs_embeds)
                per_layer_inputs = project_per_layer_inputs(inputs_embeds, per_layer_inputs)

        layer_types = {
            str(layer_type)
            for layer_type in getattr(config, "layer_types", [])
            if layer_type is not None
        }
        position_embeddings_by_type: dict[str, Any] = {}
        rotary_emb = getattr(decoder_parent, "rotary_emb", None)
        if callable(rotary_emb):
            for layer_type in layer_types:
                position_embeddings_by_type[layer_type] = _detach_cache_value(
                    rotary_emb(inputs_embeds, position_ids, layer_type),
                    cache_device=cache_device,
                )

        attention_mask_by_type = _make_attention_mask_by_type(
            decoder_parent=decoder_parent,
            inputs_embeds=inputs_embeds,
            attention_mask=batch.get("attention_mask"),
            position_ids=position_ids,
            layer_types=layer_types,
            cache_device=cache_device,
        )

    return {
        "position_embeddings_by_type": position_embeddings_by_type,
        "attention_mask_by_type": attention_mask_by_type,
        "per_layer_inputs": _detach_cache_value(per_layer_inputs, cache_device=cache_device),
    }


def _make_attention_mask_by_type(
    *,
    decoder_parent: torch.nn.Module,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
    layer_types: set[str],
    cache_device: str,
) -> dict[str, Any]:
    if not layer_types:
        return {}
    try:
        from transformers.models.gemma4.modeling_gemma4 import (
            create_causal_mask,
            create_sliding_window_causal_mask,
        )
    except ImportError:
        return {}

    mask_kwargs = {
        "config": getattr(decoder_parent, "config"),
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "past_key_values": None,
        "position_ids": position_ids,
    }
    masks: dict[str, Any] = {}
    if "full_attention" in layer_types:
        masks["full_attention"] = _detach_cache_value(
            create_causal_mask(**mask_kwargs),
            cache_device=cache_device,
        )
    if "sliding_attention" in layer_types:
        masks["sliding_attention"] = _detach_cache_value(
            create_sliding_window_causal_mask(**mask_kwargs),
            cache_device=cache_device,
        )
    return masks


def _forward_layer_sample(
    layer: torch.nn.Module,
    sample: _LayerInputSample,
    *,
    decoder_parent: torch.nn.Module,
    layer_index: int,
    device: str,
) -> Any:
    output, _kwargs = _forward_layer_sample_with_kwargs(
        layer,
        sample,
        decoder_parent=decoder_parent,
        layer_index=layer_index,
        device=device,
    )
    return output


def _forward_layer_sample_with_kwargs(
    layer: torch.nn.Module,
    sample: _LayerInputSample,
    *,
    decoder_parent: torch.nn.Module,
    layer_index: int,
    device: str,
) -> tuple[Any, dict[str, Any]]:
    hidden_state = sample.hidden_state.to(device)
    args_tail, kwargs = _layer_replay_call_args(
        layer=layer,
        decoder_parent=decoder_parent,
        layer_index=layer_index,
        sample=sample,
        device=device,
    )
    output = layer(hidden_state, *args_tail, **kwargs)
    return output, kwargs


def _layer_replay_call_args(
    *,
    layer: torch.nn.Module,
    decoder_parent: torch.nn.Module,
    layer_index: int,
    sample: _LayerInputSample,
    device: str,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    args_tail = tuple(_move_cache_value(value, device=device) for value in sample.args_tail)
    kwargs = {
        key: _move_cache_value(value, device=device)
        for key, value in sample.kwargs.items()
    }
    layer_type = _resolve_layer_type(
        layer=layer,
        decoder_parent=decoder_parent,
        layer_index=layer_index,
    )
    if layer_type:
        if layer_type in sample.position_embeddings_by_type:
            kwargs["position_embeddings"] = _move_cache_value(
                sample.position_embeddings_by_type[layer_type],
                device=device,
            )
        if layer_type in sample.attention_mask_by_type:
            kwargs["attention_mask"] = _move_cache_value(
                sample.attention_mask_by_type[layer_type],
                device=device,
            )

    if sample.per_layer_inputs is not None:
        per_layer_input = sample.per_layer_inputs[:, :, layer_index, :]
        per_layer_input = _move_cache_value(per_layer_input, device=device)
        if args_tail:
            args_tail = (per_layer_input, *args_tail[1:])
        else:
            kwargs["per_layer_input"] = per_layer_input
    return args_tail, kwargs


def _cache_updated_layer_kwargs(
    *,
    original: dict[str, Any],
    updated: dict[str, Any],
    cache_device: str,
) -> dict[str, Any]:
    cached: dict[str, Any] = {}
    derived_keys = {"attention_mask", "position_embeddings", "per_layer_input"}
    for key, value in updated.items():
        if key in derived_keys:
            continue
        if key in original or key == "shared_kv_states":
            cached[key] = _detach_cache_value(value, cache_device=cache_device)
    for key, value in original.items():
        if key not in cached:
            cached[key] = value
    return cached


def _resolve_layer_type(
    *,
    layer: torch.nn.Module,
    decoder_parent: torch.nn.Module,
    layer_index: int,
) -> str | None:
    config = getattr(decoder_parent, "config", None)
    layer_types = getattr(config, "layer_types", None)
    if layer_types is not None and layer_index < len(layer_types):
        return str(layer_types[layer_index])
    self_attn = getattr(layer, "self_attn", None)
    layer_type = getattr(self_attn, "layer_type", None)
    if layer_type is not None:
        return str(layer_type)
    return None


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


def _labels_from_batch(batch: dict[str, Any], *, device: str) -> torch.Tensor:
    labels = batch["input_ids"].to(device).clone()
    attention_mask = batch.get("attention_mask")
    if attention_mask is not None:
        labels = labels.masked_fill(attention_mask.to(device) == 0, -100)
    return labels


def _next_token_valid_count(labels: torch.Tensor) -> float:
    if labels.ndim < 2 or labels.shape[-1] <= 1:
        return float((labels != -100).sum().item())
    return float((labels[..., 1:] != -100).sum().item())


def _true_scalar_token_weights(labels: torch.Tensor, shift_logits: torch.Tensor) -> torch.Tensor:
    shift_labels = labels[..., 1:].contiguous().to(shift_logits.device)
    probs = torch.softmax(shift_logits.detach(), dim=-1)
    valid = shift_labels != -100
    true_scalar_shift = (1.0 - probs.square().sum(dim=-1)) * valid.to(dtype=torch.float32)
    true_scalar = torch.zeros(
        labels.shape,
        device=shift_logits.device,
        dtype=torch.float32,
    )
    true_scalar[..., :-1] = true_scalar_shift
    return true_scalar.reshape(-1)


def _forward_decoder_tail_loss(
    *,
    model: Any,
    decoder_parent: torch.nn.Module,
    layers: list[torch.nn.Module],
    start_layer_index: int,
    sample: _LayerInputSample,
    labels: torch.Tensor,
    device: str,
    loss_reduction: str = "mean",
    true_scalar_sink: dict[str, torch.Tensor] | None = None,
    sample_labels_seed: int | None = None,
) -> torch.Tensor:
    import torch.nn.functional as F

    current_sample = sample
    hidden_states: torch.Tensor | None = None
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
        raise RuntimeError("Fisher GPTQ tail forward did not execute any layers.")

    norm = _resolve_decoder_norm(model=model, decoder_parent=decoder_parent)
    if norm is not None:
        hidden_states = norm(hidden_states)
    lm_head = _resolve_lm_head(model=model)
    logits = lm_head(hidden_states).float()
    shift_logits = logits[..., :-1, :].contiguous()
    if sample_labels_seed is None:
        shift_labels = labels[..., 1:].contiguous().to(shift_logits.device)
    else:
        shift_labels = _sample_shift_labels(
            labels=labels,
            shift_logits=shift_logits,
            seed=sample_labels_seed,
        )
    if true_scalar_sink is not None:
        with torch.no_grad():
            true_scalar_sink["value"] = _true_scalar_token_weights(labels, shift_logits)
    return F.cross_entropy(
        shift_logits.view(-1, int(shift_logits.shape[-1])),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction=loss_reduction,
    )


def _sample_shift_labels(
    *,
    labels: torch.Tensor,
    shift_logits: torch.Tensor,
    seed: int,
) -> torch.Tensor:
    valid = labels[..., 1:].contiguous().to(shift_logits.device) != -100
    flat_logits = shift_logits.detach().reshape(-1, int(shift_logits.shape[-1]))
    generator = torch.Generator(device=flat_logits.device)
    generator.manual_seed(int(seed))
    sampled = torch.multinomial(
        torch.softmax(flat_logits, dim=-1),
        num_samples=1,
        replacement=True,
        generator=generator,
    ).reshape(valid.shape)
    return sampled.masked_fill(~valid, -100)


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


def _resolve_decoder_norm(*, model: Any, decoder_parent: torch.nn.Module) -> Any | None:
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
    raise AttributeError("Could not resolve lm_head for Fisher GPTQ.")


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


def _resolve_decoder_parent(model: Any, layers_prefix: str) -> torch.nn.Module:
    if not layers_prefix.endswith(".layers"):
        return model
    parent_name = layers_prefix[: -len(".layers")]
    parent = get_named_module(model, parent_name)
    if not isinstance(parent, torch.nn.Module):
        raise ValueError(f"GPTQ decoder parent is not a torch module: {parent_name}")
    return parent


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
