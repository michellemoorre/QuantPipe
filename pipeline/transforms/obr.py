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

    manager_removed = _remove_quantization_manager(quantization_runtime.get("manager"))

    percdamp = float(config.get("percdamp", 0.01))
    obr_alpha = float(config.get("obr_alpha", 0.5))
    obr_rtn = bool(config.get("obr_rtn", False))
    blocksize = int(config.get("blocksize", 128))
    quantizer = OBRWeightQuantizer.from_qlip_weights_config(quantization_runtime["weights"])

    applied_modules: list[str] = []
    for module_entry in manifest.get("modules") or []:
        module_name = str(module_entry["name"])
        dense_weight, mask, xtx = load_sparse_artifact_tensors(
            manifest_path=Path(manifest["_manifest_path"]),
            module_entry=module_entry,
        )
        module = get_named_module(model, module_name)
        obr_weight = apply_obr_to_weight(
            dense_weight=dense_weight.to(device=module.weight.device, dtype=torch.float32),
            mask=mask.to(device=module.weight.device),
            xtx=xtx.to(device=module.weight.device, dtype=torch.float32),
            quantizer=quantizer,
            percdamp=percdamp,
            obr_alpha=obr_alpha,
            obr_rtn=obr_rtn,
            blocksize=blocksize,
        )
        module.weight.data = obr_weight.to(dtype=module.weight.dtype, device=module.weight.device)
        applied_modules.append(module_name)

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
        "percdamp": percdamp,
        "blocksize": blocksize,
        "artifacts_from": manifest.get("producer_step"),
        "artifacts_manifest": manifest.get("_manifest_path"),
        "quantization_manager_removed": manager_removed,
    }
    context.write_json(artifacts.step_dir / "meta.json", meta)
    artifacts.metrics["modules"] = float(len(applied_modules))
    artifacts.metrics["obr_alpha"] = obr_alpha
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
    quantizer: "OBRWeightQuantizer",
    percdamp: float,
    obr_alpha: float,
    obr_rtn: bool,
    blocksize: int,
) -> torch.Tensor:
    weight = dense_weight.clone().to(dtype=torch.float32)
    mask = mask.to(dtype=torch.bool)
    quantizer = quantizer.clone()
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
        return quantizer.quantize(restored) * mask.to(dtype=restored.dtype)

    quantized = quantizer.quantize(restored)
    if split_index < restored.shape[1]:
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
    quantizer: "OBRWeightQuantizer",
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


def _remove_quantization_manager(manager: Any) -> bool:
    if manager is None:
        return False
    remove = getattr(manager, "remove", None)
    if callable(remove):
        remove()
        return True
    return False


class OBRWeightQuantizer:
    def __init__(
        self,
        *,
        bits: int,
        symmetric: bool,
        granularity: Any,
    ) -> None:
        self.bits = bits
        self.symmetric = symmetric
        self.granularity = granularity
        self.maxq = torch.tensor(2 ** (bits - 1) - 1 if symmetric else 2**bits - 1)
        self.scale = torch.zeros(1)
        self.zero = torch.zeros(1)

    @classmethod
    def from_qlip_weights_config(cls, weights_cfg: dict[str, Any]) -> "OBRWeightQuantizer":
        return cls(
            bits=int(weights_cfg["n_bit"]),
            symmetric=bool(weights_cfg["symmetric"]),
            granularity=weights_cfg["granularity"],
        )

    def clone(self) -> "OBRWeightQuantizer":
        return OBRWeightQuantizer(
            bits=self.bits,
            symmetric=self.symmetric,
            granularity=self.granularity,
        )

    def fit(self, weight: torch.Tensor) -> None:
        xmin, xmax = resolve_weight_range(weight, self.granularity)
        if self.symmetric:
            xmax = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5)
            scale = xmax / self.maxq.to(weight.device)
            zero = torch.zeros_like(scale)
        else:
            zero_mask = (xmin == 0) & (xmax == 0)
            xmin = xmin.clone()
            xmax = xmax.clone()
            xmin[zero_mask] = -1
            xmax[zero_mask] = 1
            scale = (xmax - xmin).clamp(min=1e-5) / self.maxq.to(weight.device)
            zero = torch.round(-xmin / scale)
        self.scale = scale.expand_as(weight).clone()
        self.zero = zero.expand_as(weight).clone()

    def quantize(self, weight: torch.Tensor) -> torch.Tensor:
        return quantize_with_params(
            weight,
            scale=self.scale,
            zero=self.zero,
            maxq=self.maxq.to(weight.device),
            symmetric=self.symmetric,
        )

    def quantize_row_subset(
        self,
        row_values: torch.Tensor,
        *,
        row_index: int,
        column_indices: torch.Tensor,
    ) -> torch.Tensor:
        scale = self.scale[row_index].index_select(0, column_indices)
        zero = self.zero[row_index].index_select(0, column_indices)
        return quantize_with_params(
            row_values,
            scale=scale,
            zero=zero,
            maxq=self.maxq.to(row_values.device),
            symmetric=self.symmetric,
        )

    def quantize_column(self, column_values: torch.Tensor, *, column_index: int) -> torch.Tensor:
        scale = self.scale[:, column_index]
        zero = self.zero[:, column_index]
        return quantize_with_params(
            column_values,
            scale=scale,
            zero=zero,
            maxq=self.maxq.to(column_values.device),
            symmetric=self.symmetric,
        )


def resolve_weight_range(weight: torch.Tensor, granularity: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if granularity == "per-tensor":
        xmin = weight.amin().reshape((1,) * weight.ndim)
        xmax = weight.amax().reshape((1,) * weight.ndim)
        return xmin, xmax

    if granularity == "per-channel":
        axis = 0
        reduce_dims = tuple(dim for dim in range(weight.ndim) if dim != axis)
        return (
            weight.amin(dim=reduce_dims, keepdim=True),
            weight.amax(dim=reduce_dims, keepdim=True),
        )

    if isinstance(granularity, dict):
        kind = granularity.get("type")
        axis = int(granularity.get("axis", 0))
        if kind == "per-channel":
            reduce_dims = tuple(dim for dim in range(weight.ndim) if dim != axis)
            return (
                weight.amin(dim=reduce_dims, keepdim=True),
                weight.amax(dim=reduce_dims, keepdim=True),
            )
        if kind == "block":
            block_size = int(granularity["block_size"])
            moved = weight.movedim(axis, 0)
            if moved.shape[0] % block_size != 0:
                raise ValueError(
                    f"OBR requires the quantized axis to be divisible by block_size. "
                    f"shape={tuple(weight.shape)} axis={axis} block_size={block_size}"
                )
            grouped = moved.reshape(moved.shape[0] // block_size, block_size, *moved.shape[1:])
            reduce_dims = (1,)
            xmin = grouped.amin(dim=reduce_dims, keepdim=True)
            xmax = grouped.amax(dim=reduce_dims, keepdim=True)
            repeats = [1, block_size, *([1] * (grouped.ndim - 2))]
            xmin = xmin.repeat(*repeats).reshape(moved.shape).movedim(0, axis)
            xmax = xmax.repeat(*repeats).reshape(moved.shape).movedim(0, axis)
            return xmin, xmax

    raise ValueError(f"Unsupported OBR weight granularity: {granularity!r}")


def quantize_with_params(
    values: torch.Tensor,
    *,
    scale: torch.Tensor,
    zero: torch.Tensor,
    maxq: torch.Tensor,
    symmetric: bool,
) -> torch.Tensor:
    if symmetric:
        q = torch.clamp(torch.round(values / scale), -(maxq + 1), maxq)
        return scale * q
    q = torch.clamp(torch.round(values / scale) + zero, 0, maxq)
    return scale * (q - zero)
