from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.datasets import load_token_batches
from pipeline.quantization.spinquant_ptq import WeightQuantizer
from pipeline.selectors import is_excluded_module_name, resolve_excluded_module_names
from pipeline.sparsity.common import resolve_pruning_scheme
from pipeline.transforms.spinquant_runtime import get_optimization_runtime


@dataclass
class ObrModuleStats:
    layer: nn.Module
    xtx: torch.Tensor
    scaler_row: torch.Tensor
    nsamples: int = 0

    @classmethod
    def from_layer(cls, layer: nn.Module) -> "ObrModuleStats":
        columns = int(layer.weight.shape[1])
        device = layer.weight.device
        return cls(
            layer=layer,
            xtx=torch.zeros((columns, columns), device=device, dtype=torch.float32),
            scaler_row=torch.zeros((columns,), device=device, dtype=torch.float32),
        )

    def add_batch(self, inp: torch.Tensor) -> None:
        if inp.ndim == 2:
            inp = inp.unsqueeze(0)
        batch_size = int(inp.shape[0])
        if inp.ndim == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
        inp = inp.t().to(device=self.xtx.device, dtype=torch.float32)

        if batch_size <= 0:
            return

        denom = self.nsamples + batch_size
        self.scaler_row *= self.nsamples / denom
        self.xtx *= self.nsamples / denom
        self.nsamples = denom
        self.scaler_row += torch.norm(inp, p=2, dim=-1) ** 2 / self.nsamples
        inp = math.sqrt(2.0 / self.nsamples) * inp
        self.xtx += inp.matmul(inp.t())


@dataclass(frozen=True)
class ObrSubgroup:
    label: str
    modules: list[tuple[str, nn.Module]]


@dataclass
class ObrResult:
    mask: torch.Tensor
    restored: torch.Tensor
    quantized: torch.Tensor


class FixedWeightQuantizerView:
    def __init__(self, *, quantizer: WeightQuantizer, weight_shape: tuple[int, int]) -> None:
        self.quantizer = quantizer
        self.weight_shape = tuple(int(dim) for dim in weight_shape)

    def fit(self, weight: torch.Tensor) -> None:
        self.quantizer.find_params(weight.to(dtype=torch.float32))

    def quantize(self, weight: torch.Tensor) -> torch.Tensor:
        return self.quantizer.quantize(weight)

    def quantize_row_subset(
        self,
        row_values: torch.Tensor,
        *,
        row_index: int,
        column_indices: torch.Tensor,
    ) -> torch.Tensor:
        temp = torch.zeros(self.weight_shape, device=row_values.device, dtype=row_values.dtype)
        temp[row_index].index_copy_(0, column_indices, row_values)
        quantized = self.quantize(temp)
        return quantized[row_index].index_select(0, column_indices)


class _CalibrationCapture(RuntimeError):
    pass


@torch.no_grad()
def run_obr(
    context: RunContext,
    config: dict[str, Any],
    artifacts: StepArtifacts,
) -> None:
    model = context.state.get("model")
    tokenizer = context.state.get("tokenizer")
    device = context.state.get("device")
    if model is None or tokenizer is None or device is None:
        raise RuntimeError("OBR step requires model, tokenizer, and device in runtime state.")

    _validate_obr_config(config)
    _validate_runtime_state(context)
    _activate_pre_quant_runtime_if_needed(context)

    data_cfg = config.get("data") or {}
    if not data_cfg:
        raise ValueError("OBR step requires a data config.")

    pruning_type, scheme_meta = resolve_pruning_scheme(config, method="obr")
    weights_cfg = dict(config["weights"])
    percdamp = float(config.get("percdamp", 0.01))
    obr_alpha = float(config.get("obr_alpha", 0.5))
    if not 0.0 <= obr_alpha <= 1.0:
        raise ValueError("obr.obr_alpha must be within [0, 1].")

    calibration_batches, snapshot = load_token_batches(
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        seed=context.seed,
    )
    context.write_json(artifacts.step_dir / "data_snapshot.json", snapshot)
    if not calibration_batches:
        raise ValueError("OBR step could not build any calibration batches.")

    was_training = bool(model.training)
    use_cache = getattr(model.config, "use_cache", None)
    if use_cache is not None:
        model.config.use_cache = False
    model.eval()

    module_meta: dict[str, dict[str, Any]] = {}
    total_kept = 0
    total_params = 0
    total_groups = 0

    try:
        layer_container = _resolve_decoder_layer_container(model)
        layers = list(layer_container)
        exclude = resolve_excluded_module_names(config)
        capture = _capture_first_layer_inputs(
            model=model,
            calibration_batches=calibration_batches,
            default_device=str(device),
        )

        log.info(
            f"method: obr/rtn  |  pruning_type: {pruning_type}  |  "
            f"modules: sequential  |  calib: {len(calibration_batches)}"
        )

        current_hidden = list(capture["inputs"])
        attention_masks = list(capture["attention_masks"])
        position_ids = list(capture["position_ids"])

        for layer_index, layer in enumerate(
            log.progress(layers, "obr layers", total=len(layers))
        ):
            subgroups = _resolve_layer_subgroups(
                layer=layer,
                layer_index=layer_index,
                exclude=exclude,
            )
            if not subgroups:
                continue

            layer_device = _resolve_layer_device(layer)
            current_hidden = [_move_tensor(hidden, layer_device) for hidden in current_hidden]
            layer_attention_masks = [_move_optional_tensor(mask, layer_device) for mask in attention_masks]
            layer_position_ids = [_move_optional_tensor(pos, layer_device) for pos in position_ids]

            for subgroup in subgroups:
                total_groups += 1
                stats = _collect_subgroup_stats(
                    layer=layer,
                    subgroup=subgroup,
                    hidden_batches=current_hidden,
                    attention_masks=layer_attention_masks,
                    position_ids=layer_position_ids,
                )
                for module_name, module in subgroup.modules:
                    result = apply_obr_to_weight(
                        dense_weight=module.weight.detach().to(dtype=torch.float32),
                        xtx=stats[module_name].xtx,
                        scaler_row=stats[module_name].scaler_row,
                        pruning_type=pruning_type,
                        scheme_meta=scheme_meta,
                        quantizer=build_weight_quantizer(weights_cfg, weight_clip=bool(config.get("weight_clip", False))),
                        percdamp=percdamp,
                        obr_alpha=obr_alpha,
                    )
                    module.weight.data.copy_(
                        result.quantized.to(dtype=module.weight.dtype, device=module.weight.device)
                    )

                    mask = result.mask.detach().to(dtype=torch.float32)
                    kept = int(mask.count_nonzero().item())
                    total = int(mask.numel())
                    total_kept += kept
                    total_params += total
                    module_meta[module_name] = {
                        "shape": [int(dim) for dim in mask.shape],
                        "dtype": str(mask.dtype),
                        "kept": kept,
                        "pruned": total - kept,
                        "density": kept / total if total else 0.0,
                        "subgroup": subgroup.label,
                    }

            current_hidden = _run_layer_batches(
                layer=layer,
                hidden_batches=current_hidden,
                attention_masks=layer_attention_masks,
                position_ids=layer_position_ids,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        if use_cache is not None:
            model.config.use_cache = use_cache
        if was_training:
            model.train()

    if not module_meta:
        raise RuntimeError("OBR step did not process any supported modules.")

    quantization_meta = {
        "backend": "obr",
        "method": "rtn",
        "weights_only": True,
        "manager": None,
        "materialized": True,
        "weights": {
            "type": str(weights_cfg["type"]),
            "n_bit": int(weights_cfg["n_bit"]),
            "symmetric": bool(weights_cfg["symmetric"]),
            "granularity": weights_cfg["granularity"],
        },
        "activations": None,
        "artifacts_dir": artifacts.step_dir,
        "state_path": None,
    }
    context.replace_runtime_namespace("quantization", quantization_meta)
    context.replace_runtime_namespace(
        "sparsity",
        {
            "method": "obr",
            "mode": "immediate",
            "pruning_type": pruning_type,
            "scheme": scheme_meta,
            "materialized": True,
            "modules": list(module_meta),
        },
    )

    meta = {
        "step_kind": "obr",
        "driver": "sequential_joint_rtn",
        "weights": quantization_meta["weights"],
        "pruning_type": pruning_type,
        "scheme": scheme_meta,
        "excluded_modules": sorted(exclude),
        "modules": module_meta,
        "materialized": True,
        "calibration_iterations": len(calibration_batches),
        "obr_alpha": obr_alpha,
        "percdamp": percdamp,
        "subgroups_processed": total_groups,
    }
    context.write_json(artifacts.step_dir / "meta.json", meta)

    artifacts.metrics["modules"] = float(len(module_meta))
    artifacts.metrics["density"] = total_kept / total_params if total_params else 0.0
    artifacts.metrics["sparsity"] = 1.0 - artifacts.metrics["density"]
    artifacts.metrics["weight_bits"] = float(weights_cfg["n_bit"])
    artifacts.metrics["calibration_iterations"] = float(len(calibration_batches))
    artifacts.metrics["obr_alpha"] = obr_alpha
    artifacts.metrics["percdamp"] = percdamp


def _validate_obr_config(config: dict[str, Any]) -> None:
    legacy_keys = {"artifacts_from", "artifacts_manifest", "quantization_correction", "blocksize"}
    found_legacy = sorted(key for key in legacy_keys if key in config)
    if found_legacy:
        raise ValueError(
            "OBR step no longer supports the legacy artifact-driven config shape. "
            f"Remove legacy keys: {found_legacy}"
        )

    if "data" not in config:
        raise ValueError("OBR step requires data: {...}.")
    if "weights" not in config:
        raise ValueError("OBR step requires weights: {...}.")
    if config.get("activations") is not None:
        raise ValueError("OBR v1 supports weight-only RTN; omit activations from the obr config.")

    weights_cfg = config["weights"]
    if str(weights_cfg.get("type")) != "int":
        raise ValueError("OBR v1 supports only int RTN weights.")


def _validate_runtime_state(context: RunContext) -> None:
    quantization_runtime = context.runtime_namespace("quantization")
    if isinstance(quantization_runtime, dict) and quantization_runtime.get("backend"):
        raise RuntimeError(
            "OBR step expects a dense model. Remove earlier quantize steps from this recipe."
        )

    sparsity_runtime = context.runtime_namespace("sparsity")
    if isinstance(sparsity_runtime, dict) and sparsity_runtime.get("method"):
        raise RuntimeError(
            "OBR step is self-contained and must not run after a separate sparsify step."
        )


def _activate_pre_quant_runtime_if_needed(context: RunContext) -> None:
    runtime = get_optimization_runtime(context)
    if runtime is None or not bool(getattr(runtime, "activate_before_quantize", False)):
        return
    activate = getattr(runtime, "activate", None)
    if activate is None:
        raise TypeError(
            "optimization.runtime requested pre-quant activation but does not define activate(context)."
        )
    activate(context)


def _resolve_decoder_layer_container(model: nn.Module) -> Any:
    model_body = getattr(model, "model", None)
    layers = getattr(model_body, "layers", None)
    if layers is None:
        raise RuntimeError(
            "OBR v1 currently supports only LLaMA/Qwen-style models with model.layers."
        )
    return layers


def _capture_first_layer_inputs(
    *,
    model: nn.Module,
    calibration_batches: list[dict[str, Any]],
    default_device: str,
) -> dict[str, list[torch.Tensor | None]]:
    layer_container = _resolve_decoder_layer_container(model)
    if len(layer_container) == 0:
        raise RuntimeError("OBR requires at least one decoder layer.")

    capture_device = _resolve_embed_device(model, default_device)
    captured_inputs: list[torch.Tensor] = []
    captured_attention_masks: list[torch.Tensor | None] = []
    captured_position_ids: list[torch.Tensor | None] = []

    class Catcher(nn.Module):
        def __init__(self, module: nn.Module) -> None:
            super().__init__()
            self.module = module

        def forward(self, inp: torch.Tensor, **kwargs: Any) -> Any:
            captured_inputs.append(inp.detach())
            captured_attention_masks.append(kwargs.get("attention_mask"))
            captured_position_ids.append(kwargs.get("position_ids"))
            raise _CalibrationCapture

    original_first = layer_container[0]
    layer_container[0] = Catcher(original_first)
    try:
        for batch in calibration_batches:
            batch_on_device = {
                key: value.to(capture_device) if hasattr(value, "to") else value
                for key, value in batch.items()
            }
            try:
                model(**batch_on_device)
            except _CalibrationCapture:
                continue
    finally:
        layer_container[0] = original_first

    if len(captured_inputs) != len(calibration_batches):
        raise RuntimeError(
            "OBR failed to capture calibration inputs for every batch."
        )

    return {
        "inputs": captured_inputs,
        "attention_masks": captured_attention_masks,
        "position_ids": captured_position_ids,
    }


def _resolve_embed_device(model: nn.Module, default_device: str) -> torch.device:
    hf_device_map = getattr(model, "hf_device_map", None) or {}
    embed_device = hf_device_map.get("model.embed_tokens")
    if embed_device is not None:
        return torch.device(embed_device)
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return torch.device(default_device)


def _resolve_layer_device(layer: nn.Module) -> torch.device:
    for parameter in layer.parameters():
        return parameter.device
    raise RuntimeError("OBR layer does not expose any parameters.")


def _resolve_layer_subgroups(
    *,
    layer: nn.Module,
    layer_index: int,
    exclude: set[str],
) -> list[ObrSubgroup]:
    layer_prefix = f"model.layers.{layer_index}"
    groups = [
        ("qkv", [
            ("self_attn.k_proj", _resolve_linear_path(layer, "self_attn.k_proj")),
            ("self_attn.v_proj", _resolve_linear_path(layer, "self_attn.v_proj")),
            ("self_attn.q_proj", _resolve_linear_path(layer, "self_attn.q_proj")),
        ]),
        ("o_proj", [
            ("self_attn.o_proj", _resolve_linear_path(layer, "self_attn.o_proj")),
        ]),
        ("gate_up", [
            ("mlp.up_proj", _resolve_linear_path(layer, "mlp.up_proj")),
            ("mlp.gate_proj", _resolve_linear_path(layer, "mlp.gate_proj")),
        ]),
        ("down_proj", [
            ("mlp.down_proj", _resolve_linear_path(layer, "mlp.down_proj")),
        ]),
    ]

    resolved: list[ObrSubgroup] = []
    for label, modules in groups:
        subgroup_modules: list[tuple[str, nn.Module]] = []
        for relative_name, module in modules:
            full_name = f"{layer_prefix}.{relative_name}"
            if is_excluded_module_name(full_name, exclude):
                continue
            subgroup_modules.append((full_name, module))
        if subgroup_modules:
            resolved.append(ObrSubgroup(label=label, modules=subgroup_modules))
    return resolved


def _resolve_linear_path(layer: nn.Module, path: str) -> nn.Module:
    current: Any = layer
    for part in path.split("."):
        if not hasattr(current, part):
            raise RuntimeError(
                "OBR v1 currently supports only LLaMA/Qwen-style layers with "
                f"{path}. Missing component: {path}"
            )
        current = getattr(current, part)

    if getattr(current, "weight", None) is not None:
        return current
    wrapped = getattr(current, "module", None)
    if wrapped is not None and getattr(wrapped, "weight", None) is not None:
        return wrapped
    raise RuntimeError(f"OBR expected a linear module at {path}, got {type(current).__name__}.")


def _collect_subgroup_stats(
    *,
    layer: nn.Module,
    subgroup: ObrSubgroup,
    hidden_batches: list[torch.Tensor],
    attention_masks: list[torch.Tensor | None],
    position_ids: list[torch.Tensor | None],
) -> dict[str, ObrModuleStats]:
    stats = {
        module_name: ObrModuleStats.from_layer(module)
        for module_name, module in subgroup.modules
    }

    handles = []
    for module_name, module in subgroup.modules:
        handles.append(module.register_forward_hook(_make_stats_hook(stats[module_name])))
    try:
        _run_layer_batches(
            layer=layer,
            hidden_batches=hidden_batches,
            attention_masks=attention_masks,
            position_ids=position_ids,
            detach_outputs=False,
        )
    finally:
        for handle in handles:
            handle.remove()
    return stats


def _make_stats_hook(stats: ObrModuleStats) -> Any:
    def _hook(_module: nn.Module, inputs: tuple[Any, ...], _output: Any) -> None:
        if not inputs:
            return
        inp = inputs[0]
        if not isinstance(inp, torch.Tensor):
            return
        stats.add_batch(inp.detach())

    return _hook


def _run_layer_batches(
    *,
    layer: nn.Module,
    hidden_batches: list[torch.Tensor],
    attention_masks: list[torch.Tensor | None],
    position_ids: list[torch.Tensor | None],
    detach_outputs: bool = True,
) -> list[torch.Tensor]:
    outputs: list[torch.Tensor] = []
    for hidden, attention_mask, position_id in zip(hidden_batches, attention_masks, position_ids):
        kwargs: dict[str, Any] = {}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        if position_id is not None:
            kwargs["position_ids"] = position_id
        output = layer(hidden, **kwargs)
        hidden_out = _extract_hidden_states(output)
        outputs.append(hidden_out.detach() if detach_outputs else hidden_out)
    return outputs


def _extract_hidden_states(output: Any) -> torch.Tensor:
    if isinstance(output, tuple):
        hidden = output[0]
    elif isinstance(output, list):
        hidden = output[0]
    else:
        hidden = output
    if not isinstance(hidden, torch.Tensor):
        raise RuntimeError("OBR layer forward did not return a tensor hidden state.")
    return hidden


def _move_tensor(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    return tensor if tensor.device == device else tensor.to(device)


def _move_optional_tensor(tensor: torch.Tensor | None, device: torch.device) -> torch.Tensor | None:
    if tensor is None:
        return None
    return tensor if tensor.device == device else tensor.to(device)


def build_weight_quantizer(
    weights_cfg: dict[str, Any],
    *,
    weight_clip: bool,
) -> FixedWeightQuantizerView:
    quantizer = WeightQuantizer()
    granularity = weights_cfg["granularity"]
    perchannel = True
    groupsize = -1

    if granularity == "per-tensor":
        perchannel = False
    elif granularity == "per-channel":
        perchannel = True
    elif isinstance(granularity, dict) and granularity.get("type") == "block":
        groupsize = int(granularity["block_size"])
        if groupsize <= 0:
            raise ValueError(f"OBR block weight granularity requires block_size > 0, got {groupsize}.")
    else:
        raise ValueError(f"Unsupported OBR weight granularity: {granularity!r}")

    quantizer.configure(
        int(weights_cfg["n_bit"]),
        perchannel=perchannel,
        sym=bool(weights_cfg["symmetric"]),
        mse=weight_clip,
        weight_groupsize=groupsize,
    )
    return FixedWeightQuantizerView(quantizer=quantizer, weight_shape=(1, 1))


def apply_obr_to_weight(
    *,
    dense_weight: torch.Tensor,
    xtx: torch.Tensor,
    scaler_row: torch.Tensor,
    pruning_type: str,
    scheme_meta: dict[str, Any],
    quantizer: FixedWeightQuantizerView,
    percdamp: float,
    obr_alpha: float,
) -> ObrResult:
    weight = dense_weight.clone().to(dtype=torch.float32)
    quantizer.weight_shape = tuple(int(dim) for dim in weight.shape)
    quantizer.fit(weight)

    raw_xtx = xtx.clone().to(dtype=torch.float32)
    dead = torch.diag(raw_xtx) == 0
    xtx_damped = prepare_curvature_matrix(raw_xtx, percdamp=percdamp)
    if torch.any(dead):
        weight[:, dead] = 0

    mask = wanda_pruning(
        weight=weight,
        scaler_row=scaler_row,
        pruning_type=pruning_type,
        scheme_meta=scheme_meta,
    )
    sparse_weight = weight * mask.to(dtype=weight.dtype)
    delta = torch.zeros_like(weight)

    for row_idx in range(weight.shape[0]):
        mask_row = mask[row_idx]
        retained = torch.nonzero(mask_row, as_tuple=False).squeeze(1)
        evicted = torch.nonzero(~mask_row, as_tuple=False).squeeze(1)
        if retained.numel() == 0 or evicted.numel() == 0:
            continue

        h_ii = xtx_damped.index_select(0, retained).index_select(1, retained)
        h_iz = xtx_damped.index_select(0, retained).index_select(1, evicted)
        w_z = weight[row_idx].index_select(0, evicted)
        delta_row = solve_spd(h_ii, h_iz.matmul(w_z))

        retained_weight = sparse_weight[row_idx].index_select(0, retained) + delta_row
        quantized_retained = quantizer.quantize_row_subset(
            retained_weight,
            row_index=row_idx,
            column_indices=retained,
        )
        quant_error = retained_weight - quantized_retained

        left, right = partition_retained_columns(retained, obr_alpha=obr_alpha)
        if left.numel() and right.numel():
            h_comp_left = h_ii.index_select(0, right).index_select(1, left)
            h_comp_right = h_ii.index_select(0, right).index_select(1, right)
            comp_delta = solve_spd(
                h_comp_right,
                h_comp_left.matmul(quant_error.index_select(0, left)),
            )
            delta_row.index_add_(0, right, comp_delta)

        delta[row_idx].index_copy_(0, retained, delta_row)

    restored = sparse_weight + delta
    quantized = quantizer.quantize(restored)
    return ObrResult(mask=mask, restored=restored, quantized=quantized)


def wanda_pruning(
    *,
    weight: torch.Tensor,
    scaler_row: torch.Tensor,
    pruning_type: str,
    scheme_meta: dict[str, Any],
) -> torch.Tensor:
    metric = weight.abs() * torch.sqrt(scaler_row.reshape((1, -1)).clamp(min=0.0))
    prune_mask = torch.zeros_like(metric, dtype=torch.bool)

    if pruning_type == "semi-structured":
        n = int(scheme_meta["n"])
        m = int(scheme_meta["m"])
        if n == m:
            return torch.ones_like(metric, dtype=torch.bool)
        if metric.shape[1] % m != 0:
            raise ValueError(
                f"OBR semi-structured pruning requires columns divisible by m={m}, "
                f"got {metric.shape[1]}."
            )
        for column in range(0, metric.shape[1], m):
            window = metric[:, column : column + m].float()
            prune_idx = torch.topk(window, m - n, dim=1, largest=False).indices
            prune_mask.scatter_(1, column + prune_idx, True)
        return ~prune_mask

    sparsity = float(scheme_meta["sparsity"])
    n_prune = int(metric.shape[1] * sparsity)
    if n_prune <= 0:
        return torch.ones_like(metric, dtype=torch.bool)

    sorted_idx = torch.sort(metric, dim=-1, stable=True).indices
    prune_idx = sorted_idx[:, :n_prune]
    prune_mask.scatter_(1, prune_idx, True)
    return ~prune_mask


def prepare_curvature_matrix(
    xtx: torch.Tensor,
    *,
    percdamp: float,
) -> torch.Tensor:
    base = xtx.clone().to(dtype=torch.float32)
    diag = torch.arange(base.shape[0], device=base.device)
    dead = torch.diag(base) == 0
    base[dead, dead] = 1

    damp = percdamp * torch.mean(torch.diag(base))
    damp = float(damp.item()) if torch.is_tensor(damp) else float(damp)
    damp = max(damp, 1e-8)
    base[diag, diag] += damp
    return base


def solve_spd(matrix: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    try:
        chol = torch.linalg.cholesky(matrix)
        return torch.cholesky_solve(rhs.unsqueeze(-1), chol).squeeze(-1)
    except Exception:
        try:
            return torch.linalg.solve(matrix, rhs)
        except Exception:
            eye = torch.eye(matrix.shape[0], device=matrix.device, dtype=matrix.dtype)
            for jitter in (1e-8, 1e-6, 1e-4):
                try:
                    return torch.linalg.solve(matrix + jitter * eye, rhs)
                except Exception:
                    continue
    raise RuntimeError("OBR could not solve the damped curvature system.")


def partition_retained_columns(
    retained: torch.Tensor,
    *,
    obr_alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    partition_point = int(math.floor(float(obr_alpha) * int(retained.numel())))
    left = torch.arange(0, partition_point, device=retained.device)
    right = torch.arange(partition_point, retained.numel(), device=retained.device)
    return left, right
