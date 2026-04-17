from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from pipeline.context import RunContext, StepArtifacts
from pipeline.selectors import get_named_module


def run_obr(
    context: RunContext,
    config: dict[str, Any],
    artifacts: StepArtifacts,
) -> None:
    model = context.state.get("model")
    if model is None:
        raise RuntimeError("OBR step requires model in runtime state.")

    quantization_runtime = context.runtime_namespace("quantization")
    if not isinstance(quantization_runtime, dict):
        raise RuntimeError("OBR step requires quantization runtime state.")
    if quantization_runtime.get("backend") != "qlip":
        raise RuntimeError("OBR step currently requires quantize.backend: qlip.")

    if not bool(quantization_runtime.get("weights_only", False)):
        raise RuntimeError("OBR step v1 supports only weight-only quantization.")

    manifest = resolve_sparse_artifact_manifest(context, config)
    required_artifacts = {"dense_weight", "mask", "xtx"}
    available_artifacts = set(manifest.get("artifact_kinds") or [])
    missing_artifacts = sorted(required_artifacts - available_artifacts)
    if missing_artifacts:
        raise RuntimeError(
            "OBR transform requires sparse artifact kinds dense_weight, mask, and xtx; "
            f"missing={missing_artifacts}"
        )

    manager = quantization_runtime.get("manager")

    percdamp = float(config.get("percdamp", 0.01))
    obr_alpha = float(config.get("obr_alpha", 0.5))
    obr_rtn = bool(config.get("obr_rtn", False))
    quantization_correction = bool(config.get("quantization_correction", True))
    blocksize = int(config.get("blocksize", 128))

    applied_modules: list[str] = []
    for module_entry in manifest.get("modules") or []:
        module_name = str(module_entry["name"])
        dense_weight, mask, xtx = load_sparse_artifact_tensors(
            manifest_path=Path(manifest["_manifest_path"]),
            module_entry=module_entry,
        )
        module = get_named_module(model, module_name)
        live_quantizer = _resolve_module_weights_quantizer(module, manager)
        weight_parameter = _resolve_original_weight_parameter(module)
        quantizer = LiveWeightsQuantizerView(
            quantizer=live_quantizer,
            weights_cfg=quantization_runtime["weights"],
            weight_shape=tuple(int(dim) for dim in dense_weight.shape),
        )
        obr_weight = apply_obr_to_weight(
            dense_weight=dense_weight.to(device=weight_parameter.device, dtype=torch.float32),
            mask=mask.to(device=weight_parameter.device),
            xtx=xtx.to(device=weight_parameter.device, dtype=torch.float32),
            quantizer=quantizer,
            percdamp=percdamp,
            obr_alpha=obr_alpha,
            obr_rtn=obr_rtn,
            quantization_correction=quantization_correction,
            blocksize=blocksize,
        )
        weight_parameter.data.copy_(
            obr_weight.to(dtype=weight_parameter.dtype, device=weight_parameter.device)
        )
        applied_modules.append(module_name)

    manager_removed = False
    if obr_rtn:
        updated_quantization_runtime = {
            **quantization_runtime,
            "manager": manager,
            "materialized": False,
            "obr_transform_applied": True,
            "post_quantize_transform": "obr",
            "post_quantize_weights_materialized": False,
            "quantization_manager_removed": False,
            "state_path_stale_after_obr": bool(quantization_runtime.get("state_path")),
        }
    else:
        manager_removed = _remove_quantization_manager(manager, leave_parametrized=True)
        updated_quantization_runtime = {
            **quantization_runtime,
            "manager": None,
            "materialized": True,
            "obr_transform_applied": True,
            "post_quantize_weights_materialized": True,
            "post_quantize_transform": "obr",
            "quantization_manager_removed": manager_removed,
        }
    context.replace_runtime_namespace(
        "quantization",
        updated_quantization_runtime,
    )

    meta = {
        "step_kind": "obr",
        "modules": applied_modules,
        "weights_only": True,
        "obr_alpha": obr_alpha,
        "obr_rtn": obr_rtn,
        "quantization_correction": quantization_correction,
        "percdamp": percdamp,
        "blocksize": blocksize,
        "artifacts_from": manifest.get("producer_step"),
        "artifacts_manifest": manifest.get("_manifest_path"),
        "quantization_manager_removed": manager_removed,
    }
    context.write_json(artifacts.step_dir / "meta.json", meta)
    artifacts.metrics["modules"] = float(len(applied_modules))
    artifacts.metrics["obr_alpha"] = obr_alpha
    artifacts.metrics["quantization_correction"] = float(quantization_correction)
    artifacts.metrics["percdamp"] = percdamp
    artifacts.metrics["quantization_manager_removed"] = float(manager_removed)


def resolve_sparse_artifact_manifest(
    context: RunContext,
    config: dict[str, Any],
) -> dict[str, Any]:
    manifest_override = str(config.get("artifacts_manifest") or "").strip()
    if manifest_override:
        manifest_path = Path(manifest_override)
        if not manifest_path.is_absolute():
            manifest_path = (context.root_dir / manifest_path).resolve()
        return load_sparse_artifact_manifest(manifest_path=manifest_path)

    producer_step = str(config.get("artifacts_from") or "").strip()
    if not producer_step:
        raise ValueError(
            "OBR step requires either obr.artifacts_manifest or obr.artifacts_from "
            "to locate sparse artifacts."
        )
    return load_sparse_artifact_manifest(
        manifest_path=context.root_dir / "steps" / producer_step / "sparse_artifacts" / "manifest.json",
    )


def load_sparse_artifact_manifest(*, manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.exists():
        raise RuntimeError(
            f"OBR step could not find sparse artifacts manifest: {manifest_path}"
        )
    with manifest_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    payload["_manifest_path"] = str(manifest_path)
    return payload


def load_sparse_artifact_tensors(
    *,
    manifest_path: Path,
    module_entry: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    artifact_entries = module_entry.get("artifacts") or {}
    missing_artifacts = [name for name in ("dense_weight", "mask", "xtx") if name not in artifact_entries]
    if missing_artifacts:
        raise RuntimeError(
            "OBR step missing sparse artifact metadata for "
            f"module {module_entry.get('name')!r}: {missing_artifacts}"
        )
    bundle_dir = manifest_path.parent
    dense_weight = _load_sparse_artifact_tensor(
        bundle_dir=bundle_dir,
        artifact_entry=artifact_entries["dense_weight"],
    )
    mask = _load_sparse_artifact_tensor(
        bundle_dir=bundle_dir,
        artifact_entry=artifact_entries["mask"],
    )
    xtx = _load_sparse_artifact_tensor(
        bundle_dir=bundle_dir,
        artifact_entry=artifact_entries["xtx"],
    )
    return dense_weight, mask, xtx


def _load_sparse_artifact_tensor(
    *,
    bundle_dir: Path,
    artifact_entry: dict[str, Any],
) -> torch.Tensor:
    relative_path = str(artifact_entry.get("path") or "").strip()
    if not relative_path:
        raise RuntimeError("Sparse artifact entry is missing a relative file path.")

    storage = str(artifact_entry.get("storage") or "dense").strip().lower()
    tensor = torch.load(bundle_dir / relative_path, map_location="cpu", weights_only=False)

    if storage == "dense":
        return tensor
    if storage == "upper_triangle":
        shape = tuple(int(dim) for dim in (artifact_entry.get("shape") or ()))
        return _restore_symmetric_upper_triangle(
            packed=tensor,
            shape=shape,
        )

    raise RuntimeError(f"Unsupported sparse artifact storage mode: {storage!r}")


def _restore_symmetric_upper_triangle(
    *,
    packed: torch.Tensor,
    shape: tuple[int, ...],
) -> torch.Tensor:
    if len(shape) != 2 or shape[0] != shape[1]:
        raise RuntimeError(
            "Upper-triangle sparse artifact requires a square matrix shape, "
            f"got {list(shape)!r}."
        )
    if packed.ndim != 1:
        raise RuntimeError(
            "Upper-triangle sparse artifact must be stored as a packed 1D tensor, "
            f"got ndim={packed.ndim}."
        )

    size = shape[0]
    expected = size * (size + 1) // 2
    if packed.numel() != expected:
        raise RuntimeError(
            "Upper-triangle sparse artifact has an unexpected packed length: "
            f"expected={expected}, got={packed.numel()}."
        )

    matrix = torch.zeros(shape, dtype=packed.dtype)
    rows, cols = torch.triu_indices(size, size)
    matrix[rows, cols] = packed
    matrix[cols, rows] = packed
    return matrix


def apply_obr_to_weight(
    *,
    dense_weight: torch.Tensor,
    mask: torch.Tensor,
    xtx: torch.Tensor,
    quantizer: "LiveWeightsQuantizerView",
    percdamp: float,
    obr_alpha: float,
    obr_rtn: bool,
    quantization_correction: bool,
    blocksize: int,
) -> torch.Tensor:
    weight = dense_weight.clone().to(dtype=torch.float32)
    mask = mask.to(dtype=torch.bool)
    quantizer.fit(weight)

    split_index = int(weight.shape[1] * obr_alpha)
    dead = torch.diag(xtx) == 0
    xtx_damped, hinv = prepare_xtx_inverse_cholesky(xtx, percdamp=percdamp)
    if torch.any(dead):
        weight[:, dead] = 0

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
        b = h_iz.matmul(w_z)
        delta_row = solve_spd(h_ii, b)

        if quantization_correction:
            retained_weight = sparse_weight[row_idx].index_select(0, retained) + delta_row
            quantized_retained = quantizer.quantize_row_subset(
                retained_weight,
                row_index=row_idx,
                column_indices=retained,
            )
            quant_error = retained_weight - quantized_retained

            partition_point = int(torch.searchsorted(retained, split_index, right=False).item())
            if 0 < partition_point < retained.numel():
                left = torch.arange(0, partition_point, device=retained.device)
                right = torch.arange(partition_point, retained.numel(), device=retained.device)
                h_comp_left = h_ii.index_select(0, right).index_select(1, left)
                h_comp_right = h_ii.index_select(0, right).index_select(1, right)
                comp_delta = solve_spd(h_comp_right, h_comp_left.matmul(quant_error.index_select(0, left)))
                delta_row.index_add_(0, right, comp_delta)

        delta[row_idx].index_copy_(0, retained, delta_row)

    restored = sparse_weight + delta
    if obr_rtn:
        return restored

    quantized = quantizer.quantize(restored)
    if quantization_correction and split_index < restored.shape[1]:
        quantized[:, split_index:] = obr_gptq_quantization(
            restored=restored,
            quantizer=quantizer,
            hinv=hinv,
            mask=mask,
            split_index=split_index,
            blocksize=blocksize,
        )
    return quantized * mask.to(dtype=quantized.dtype)


def obr_gptq_quantization(
    *,
    restored: torch.Tensor,
    quantizer: "LiveWeightsQuantizerView",
    hinv: torch.Tensor,
    mask: torch.Tensor,
    split_index: int,
    blocksize: int,
) -> torch.Tensor:
    columns = restored.shape[1]
    working = restored.clone()
    output = quantizer.quantize(restored)

    for start in range(0, columns, blocksize):
        if start < split_index:
            continue
        stop = min(start + blocksize, columns)
        count = stop - start

        working_block = working[:, start:stop].clone()
        quantized_block = torch.zeros_like(working_block)
        err_block = torch.zeros_like(working_block)
        hinv_block = hinv[start:stop, start:stop]

        for inner in range(count):
            col_idx = start + inner
            column = working_block[:, inner]
            d = hinv_block[inner, inner]
            quantized_col = quantizer.quantize_column(column, column_index=col_idx)
            quantized_col = quantized_col * mask[:, col_idx].to(dtype=quantized_col.dtype)
            quantized_block[:, inner] = quantized_col

            err = (column - quantized_col) / d
            working_block[:, inner:] -= err.unsqueeze(1).matmul(hinv_block[inner, inner:].unsqueeze(0))
            err_block[:, inner] = err

        output[:, start:stop] = quantized_block
        if stop < columns:
            working[:, stop:] -= err_block.matmul(hinv[start:stop, stop:])

    return output[:, split_index:]


def prepare_xtx_inverse_cholesky(
    xtx: torch.Tensor,
    *,
    percdamp: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    base = xtx.clone().to(dtype=torch.float32)
    diag = torch.arange(base.shape[0], device=base.device)
    dead = torch.diag(base) == 0
    base[dead, dead] = 1

    damp = percdamp * torch.mean(torch.diag(base))
    damp = float(damp.item()) if torch.is_tensor(damp) else float(damp)
    damp = max(damp, 1e-8)

    last_error: Exception | None = None
    for multiplier in (1.0, 10.0, 100.0):
        current = base.clone()
        current[diag, diag] += damp * multiplier
        try:
            chol = torch.linalg.cholesky(current)
            inv = torch.cholesky_inverse(chol)
            return current, torch.linalg.cholesky(inv, upper=True)
        except Exception as exc:  # pragma: no cover - rare numeric branch
            last_error = exc

    raise RuntimeError("OBR could not stabilize the curvature matrix for Cholesky factorization.") from last_error


def solve_spd(matrix: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    try:
        chol = torch.linalg.cholesky(matrix)
        return torch.cholesky_solve(rhs.unsqueeze(-1), chol).squeeze(-1)
    except Exception:
        return torch.linalg.solve(matrix, rhs)


def _remove_quantization_manager(manager: Any, *, leave_parametrized: bool) -> bool:
    if manager is None:
        return False
    remove = getattr(manager, "remove", None)
    if callable(remove):
        remove(leave_parametrized=leave_parametrized)
        return True
    return False


class LiveWeightsQuantizerView:
    def __init__(
        self,
        *,
        quantizer: Any,
        weights_cfg: dict[str, Any],
        weight_shape: tuple[int, ...],
    ) -> None:
        self.quantizer = quantizer
        self.bits = int(weights_cfg["n_bit"])
        self.symmetric = bool(weights_cfg["symmetric"])
        self.granularity = weights_cfg["granularity"]
        self.weight_shape = tuple(weight_shape)
        self.maxq = torch.tensor(2 ** (self.bits - 1) - 1 if self.symmetric else 2**self.bits - 1)
        self.scale: torch.Tensor | None = None
        self.offset: torch.Tensor | None = None

    def fit(self, weight: torch.Tensor) -> None:
        enable = getattr(self.quantizer, "enable", None)
        if callable(enable):
            enable(True)

        init_scale_offset = getattr(self.quantizer, "init_scale_offset", None)
        if not callable(init_scale_offset):
            raise RuntimeError(
                "OBR requires a live QLIP weights_quantizer with init_scale_offset()."
            )
        init_scale_offset(weight)
        # QLIP quantizers are not guaranteed to expose `scale`/`offset` in the same
        # elementwise semantics expected by the historical local OBR quantizer.
        # For correctness, keep using the live quantizer itself for subset queries.
        self.scale = None
        self.offset = None

    def quantize(self, weight: torch.Tensor) -> torch.Tensor:
        return self.quantizer(weight)

    def quantize_row_subset(
        self,
        row_values: torch.Tensor,
        *,
        row_index: int,
        column_indices: torch.Tensor,
    ) -> torch.Tensor:
        if self.scale is None or self.offset is None:
            return self._fallback_row_subset(
                row_values,
                row_index=row_index,
                column_indices=column_indices,
            )

        scale = _select_row_quant_param_subset(
            param=self.scale,
            granularity=self.granularity,
            weight_shape=self.weight_shape,
            row_index=row_index,
            column_indices=column_indices,
        )
        offset = _select_row_quant_param_subset(
            param=self.offset,
            granularity=self.granularity,
            weight_shape=self.weight_shape,
            row_index=row_index,
            column_indices=column_indices,
        )
        return quantize_with_params(
            row_values,
            scale=scale,
            offset=offset,
            maxq=self.maxq.to(row_values.device),
            symmetric=self.symmetric,
        )

    def quantize_column(self, column_values: torch.Tensor, *, column_index: int) -> torch.Tensor:
        if self.scale is None or self.offset is None:
            return self._fallback_column(
                column_values,
                column_index=column_index,
            )

        scale = _select_column_quant_param(
            param=self.scale,
            granularity=self.granularity,
            weight_shape=self.weight_shape,
            column_index=column_index,
        )
        offset = _select_column_quant_param(
            param=self.offset,
            granularity=self.granularity,
            weight_shape=self.weight_shape,
            column_index=column_index,
        )
        return quantize_with_params(
            column_values,
            scale=scale,
            offset=offset,
            maxq=self.maxq.to(column_values.device),
            symmetric=self.symmetric,
        )

    def _fallback_row_subset(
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

    def _fallback_column(
        self,
        column_values: torch.Tensor,
        *,
        column_index: int,
    ) -> torch.Tensor:
        temp = torch.zeros(self.weight_shape, device=column_values.device, dtype=column_values.dtype)
        temp[:, column_index] = column_values
        quantized = self.quantize(temp)
        return quantized[:, column_index]


def _resolve_module_weights_quantizer(module: Any, manager: Any) -> Any:
    quantizer = getattr(module, "weights_quantizer", None)
    if quantizer is not None:
        return quantizer

    managers = [candidate for candidate in (manager, getattr(manager, "primary_manager", None)) if candidate is not None]
    for candidate in managers:
        get_quantizers = getattr(candidate, "get_quantizers", None)
        if not callable(get_quantizers):
            continue
        mapping = get_quantizers()
        quantizer = mapping.get((module, "weight"))
        if quantizer is not None:
            return quantizer

    raise RuntimeError(
        "OBR requires a live QLIP weights quantizer on each target module."
    )


def _resolve_original_weight_parameter(module: Any) -> torch.Tensor:
    parametrizations = getattr(module, "parametrizations", None)
    weight_parametrization = getattr(parametrizations, "weight", None) if parametrizations is not None else None
    original = getattr(weight_parametrization, "original", None)
    if torch.is_tensor(original):
        return original

    weight = getattr(module, "weight", None)
    if not torch.is_tensor(weight):
        raise RuntimeError("OBR requires target modules with a weight tensor.")
    return weight


def _extract_live_quant_params(
    quantizer: Any,
    *,
    symmetric: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    scale = getattr(quantizer, "scale", None)
    offset = getattr(quantizer, "offset", None)

    if not torch.is_tensor(scale):
        state = quantizer.state_dict() if hasattr(quantizer, "state_dict") else {}
        scale = state.get("scale")
        offset = state.get("offset")

    if not torch.is_tensor(scale):
        return None, None

    if not torch.is_tensor(offset):
        offset = torch.zeros_like(scale) if symmetric else None
    return scale, offset


def _normalize_granularity(granularity: Any) -> tuple[str, int, int | None]:
    if granularity == "per-tensor":
        return "per-tensor", 0, None
    if granularity == "per-channel":
        return "per-channel", 0, None
    if isinstance(granularity, dict):
        kind = str(granularity.get("type") or "per-channel")
        axis = int(granularity.get("axis", 0))
        block_size = int(granularity["block_size"]) if kind == "block" else None
        return kind, axis, block_size
    raise ValueError(f"Unsupported OBR weight granularity: {granularity!r}")


def _select_row_quant_param_subset(
    *,
    param: torch.Tensor,
    granularity: Any,
    weight_shape: tuple[int, ...],
    row_index: int,
    column_indices: torch.Tensor,
) -> torch.Tensor:
    rows, cols = weight_shape
    if tuple(param.shape) == weight_shape:
        return param[row_index].index_select(0, column_indices)

    kind, axis, block_size = _normalize_granularity(granularity)
    if kind == "per-tensor":
        return param.reshape(1).expand(column_indices.numel())

    if kind == "per-channel":
        if axis == 0:
            if param.ndim == 1:
                return param[row_index].reshape(1).expand(column_indices.numel())
            if tuple(param.shape) == (rows, 1):
                return param[row_index, 0].reshape(1).expand(column_indices.numel())
            if tuple(param.shape) == (1, cols):
                return param[0].index_select(0, column_indices)
        if axis == 1:
            if param.ndim == 1:
                return param.index_select(0, column_indices)
            if tuple(param.shape) == (1, cols):
                return param[0].index_select(0, column_indices)
            if tuple(param.shape) == (rows, 1):
                return param[row_index, 0].reshape(1).expand(column_indices.numel())

    if kind == "block":
        if block_size is None:
            raise RuntimeError("Block quantization requires block_size.")
        if axis == 0:
            group_index = row_index // block_size
            if tuple(param.shape) == (_num_groups(rows, block_size), cols):
                return param[group_index].index_select(0, column_indices)
            if tuple(param.shape) == (_num_groups(rows, block_size), 1):
                return param[group_index, 0].reshape(1).expand(column_indices.numel())
        if axis == 1:
            group_indices = torch.div(column_indices, block_size, rounding_mode="floor")
            if tuple(param.shape) == (rows, _num_groups(cols, block_size)):
                return param[row_index].index_select(0, group_indices)
            if tuple(param.shape) == (1, _num_groups(cols, block_size)):
                return param[0].index_select(0, group_indices)

    raise RuntimeError(
        "OBR could not map live QLIP row quantization parameters to the current weight shape. "
        f"param_shape={tuple(param.shape)!r} weight_shape={weight_shape!r} granularity={granularity!r}"
    )


def _select_column_quant_param(
    *,
    param: torch.Tensor,
    granularity: Any,
    weight_shape: tuple[int, ...],
    column_index: int,
) -> torch.Tensor:
    rows, cols = weight_shape
    if tuple(param.shape) == weight_shape:
        return param[:, column_index]

    kind, axis, block_size = _normalize_granularity(granularity)
    if kind == "per-tensor":
        return param.reshape(1).expand(rows)

    if kind == "per-channel":
        if axis == 0:
            if param.ndim == 1:
                return param
            if tuple(param.shape) == (rows, 1):
                return param[:, 0]
            if tuple(param.shape) == (1, cols):
                return param[0, column_index].reshape(1).expand(rows)
        if axis == 1:
            if param.ndim == 1:
                return param[column_index].reshape(1).expand(rows)
            if tuple(param.shape) == (1, cols):
                return param[0, column_index].reshape(1).expand(rows)
            if tuple(param.shape) == (rows, 1):
                return param[:, 0]

    if kind == "block":
        if block_size is None:
            raise RuntimeError("Block quantization requires block_size.")
        if axis == 0:
            if tuple(param.shape) == (_num_groups(rows, block_size), cols):
                return param[:, column_index].repeat_interleave(block_size)[:rows]
            if tuple(param.shape) == (_num_groups(rows, block_size), 1):
                return param[:, 0].repeat_interleave(block_size)[:rows]
        if axis == 1:
            group_index = column_index // block_size
            if tuple(param.shape) == (rows, _num_groups(cols, block_size)):
                return param[:, group_index]
            if tuple(param.shape) == (1, _num_groups(cols, block_size)):
                return param[0, group_index].reshape(1).expand(rows)

    raise RuntimeError(
        "OBR could not map live QLIP column quantization parameters to the current weight shape. "
        f"param_shape={tuple(param.shape)!r} weight_shape={weight_shape!r} granularity={granularity!r}"
    )


def _num_groups(size: int, block_size: int) -> int:
    return (size + block_size - 1) // block_size


def quantize_with_params(
    values: torch.Tensor,
    *,
    scale: torch.Tensor,
    offset: torch.Tensor,
    maxq: torch.Tensor,
    symmetric: bool,
) -> torch.Tensor:
    scale = scale.to(device=values.device, dtype=values.dtype)
    offset = offset.to(device=values.device, dtype=values.dtype)
    if symmetric:
        q = torch.clamp(torch.round(values / scale), -(maxq + 1), maxq)
        return scale * q
    q = torch.clamp(torch.round((values - offset) / scale), 0, maxq)
    return scale * q + offset
