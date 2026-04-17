from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn.utils import parametrize

from pipeline.context import RunContext, StepArtifacts
from pipeline.steps.materialize import materialize_step
from pipeline.steps.obr import obr_step


class TinyObrModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = torch.nn.Linear(4, 2, bias=False)

    def forward(self, x: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(logits=self.body(x))


class FakeWeightsQuantizer:
    def __init__(
        self,
        *,
        bits: int = 4,
        symmetric: bool = True,
        granularity: object = "per-channel",
    ) -> None:
        self.bits = bits
        self.symmetric = symmetric
        self.granularity = granularity
        self.enabled = False
        self.scale = torch.zeros(1, dtype=torch.float32)
        self.offset = torch.zeros(1, dtype=torch.float32)

    def enable(self, value: bool) -> None:
        self.enabled = bool(value)

    def init_scale_offset(self, weight: torch.Tensor) -> None:
        self.scale, self.offset = _fit_scale_offset(
            weight.to(dtype=torch.float32),
            granularity=self.granularity,
            bits=self.bits,
            symmetric=self.symmetric,
        )

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {
            "scale": self.scale.clone(),
            "offset": self.offset.clone(),
        }

    def __call__(self, weight: torch.Tensor) -> torch.Tensor:
        scale = _expand_param(self.scale, weight.shape, self.granularity)
        offset = _expand_param(self.offset, weight.shape, self.granularity)
        maxq = torch.tensor(2 ** (self.bits - 1) - 1 if self.symmetric else 2**self.bits - 1)
        return _fake_quantize(
            weight,
            scale=scale,
            offset=offset,
            maxq=maxq,
            symmetric=self.symmetric,
        )


class FakeQuantizationParametrization(torch.nn.Module):
    def __init__(self, quantizer: FakeWeightsQuantizer) -> None:
        super().__init__()
        self.quantizer = quantizer

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return self.quantizer(weight)


def _fit_scale_offset(
    weight: torch.Tensor,
    *,
    granularity: object,
    bits: int,
    symmetric: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    maxq = torch.tensor(2 ** (bits - 1) - 1 if symmetric else 2**bits - 1, dtype=torch.float32)

    if granularity == "per-channel":
        xmax = weight.abs().amax(dim=1).clamp(min=1e-5)
        scale = xmax / maxq
        return scale, torch.zeros_like(scale)

    if isinstance(granularity, dict) and granularity.get("type") == "block":
        axis = int(granularity.get("axis", 0))
        block_size = int(granularity["block_size"])
        if axis != 0:
            raise ValueError("test fake quantizer only supports axis=0 blocks")
        grouped = weight.reshape(weight.shape[0] // block_size, block_size, weight.shape[1])
        xmax = grouped.abs().amax(dim=1).clamp(min=1e-5)
        scale = xmax / maxq
        return scale, torch.zeros_like(scale)

    raise ValueError(f"Unsupported fake quantizer granularity: {granularity!r}")


def _expand_param(param: torch.Tensor, shape: torch.Size | tuple[int, ...], granularity: object) -> torch.Tensor:
    rows, cols = tuple(int(dim) for dim in shape)
    if granularity == "per-channel":
        return param.view(rows, 1).expand(rows, cols)
    if isinstance(granularity, dict) and granularity.get("type") == "block":
        block_size = int(granularity["block_size"])
        return param.repeat_interleave(block_size, dim=0)[:rows]
    raise ValueError(f"Unsupported fake quantizer granularity: {granularity!r}")


def _fake_quantize(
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


def _context(
    tmp_path: Path,
    *,
    granularity: object = "per-channel",
    parametrized_weight: bool = False,
) -> tuple[RunContext, StepArtifacts]:
    model = TinyObrModel().eval()
    with torch.no_grad():
        model.body.weight.copy_(
            torch.tensor(
                [
                    [1.2, -0.7, 0.3, 0.9],
                    [-0.4, 0.6, 1.1, -1.3],
                ]
            )
        )

    dense_weight = model.body.weight.detach().to(dtype=torch.float32).clone()
    mask = torch.tensor(
        [
            [1, 0, 1, 0],
            [0, 1, 1, 0],
        ],
        dtype=torch.bool,
    )
    xtx = torch.eye(4, dtype=torch.float32)
    sparse_dir = tmp_path / "run" / "steps" / "sparsegpt" / "sparse_artifacts"
    module_dir = sparse_dir / "modules" / "0000"
    module_dir.mkdir(parents=True, exist_ok=True)
    torch.save(dense_weight, module_dir / "dense_weight.pt")
    torch.save(mask, module_dir / "mask.pt")
    rows, cols = torch.triu_indices(4, 4)
    torch.save(xtx[rows, cols], module_dir / "xtx.pt")
    manifest = {
        "manifest_version": 2,
        "producer_step": "sparsegpt",
        "producer_method": "sparsegpt",
        "artifact_kinds": ["dense_weight", "mask", "xtx"],
        "modules": [
            {
                "index": 0,
                "name": "body",
                "artifacts": {
                    "dense_weight": {
                        "path": "modules/0000/dense_weight.pt",
                        "storage": "dense",
                        "dtype": "torch.float32",
                        "shape": [2, 4],
                    },
                    "mask": {
                        "path": "modules/0000/mask.pt",
                        "storage": "dense",
                        "dtype": "torch.bool",
                        "shape": [2, 4],
                    },
                    "xtx": {
                        "path": "modules/0000/xtx.pt",
                        "storage": "upper_triangle",
                        "dtype": "torch.float32",
                        "shape": [4, 4],
                    },
                },
            }
        ],
    }
    (sparse_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    class FakeQuantManager:
        def __init__(self) -> None:
            self.removed = False
            self.leave_parametrized: bool | None = None

        def remove(self, leave_parametrized: bool = False) -> None:
            self.removed = True
            self.leave_parametrized = bool(leave_parametrized)

    manager = FakeQuantManager()
    model.body.weights_quantizer = FakeWeightsQuantizer(granularity=granularity)
    if parametrized_weight:
        parametrize.register_parametrization(
            model.body,
            "weight",
            FakeQuantizationParametrization(model.body.weights_quantizer),
        )
    context = RunContext(
        run_name="obr-test",
        seed=11,
        root_dir=tmp_path / "run",
        state={
            "model": model,
            "objects": {},
            "runtime": {
                "quantization": {
                    "backend": "qlip",
                    "manager": manager,
                    "weights_only": True,
                    "weights": {
                        "type": "int",
                        "n_bit": 4,
                        "symmetric": True,
                        "granularity": granularity,
                    },
                },
            },
        },
    )
    artifacts = StepArtifacts(
        step_name="obr",
        step_dir=tmp_path / "run" / "steps" / "obr",
    )
    artifacts.step_dir.mkdir(parents=True, exist_ok=True)
    return context, artifacts


def test_obr_step_keeps_live_quant_manager_for_rtn(tmp_path: Path) -> None:
    context, artifacts = _context(tmp_path)
    manager = context.runtime_namespace("quantization")["manager"]

    obr_step(
        context,
        {
            "artifacts_from": "sparsegpt",
            "obr_rtn": True,
            "obr_alpha": 0.5,
            "percdamp": 0.01,
            "blocksize": 2,
        },
        artifacts,
    )

    weight = context.state["model"].body.weight.detach()
    assert weight[0, 1].item() == 0.0
    assert weight[0, 3].item() == 0.0
    assert weight[1, 0].item() == 0.0
    assert weight[1, 3].item() == 0.0
    assert context.runtime_namespace("quantization")["manager"] is manager
    assert context.runtime_namespace("quantization")["materialized"] is False
    assert context.runtime_namespace("quantization")["obr_transform_applied"] is True
    assert context.runtime_namespace("quantization")["post_quantize_weights_materialized"] is False
    assert artifacts.metrics["quantization_manager_removed"] == 0.0
    assert manager.removed is False
    assert (artifacts.step_dir / "meta.json").exists()


def test_obr_step_accepts_block_weight_granularity(tmp_path: Path) -> None:
    context, artifacts = _context(
        tmp_path,
        granularity={
            "type": "block",
            "axis": 0,
            "block_size": 2,
        },
    )

    obr_step(
        context,
        {
            "artifacts_from": "sparsegpt",
            "obr_rtn": True,
            "obr_alpha": 0.5,
            "percdamp": 0.01,
            "blocksize": 2,
        },
        artifacts,
    )

    weight = context.state["model"].body.weight.detach()
    assert weight[0, 1].item() == 0.0
    assert weight[0, 3].item() == 0.0
    assert weight[1, 0].item() == 0.0
    assert weight[1, 3].item() == 0.0
    assert context.runtime_namespace("quantization")["manager"] is not None
    assert context.runtime_namespace("quantization")["obr_transform_applied"] is True


def test_obr_step_accepts_external_manifest_path(tmp_path: Path) -> None:
    context, artifacts = _context(tmp_path)
    manifest_path = tmp_path / "run" / "steps" / "sparsegpt" / "sparse_artifacts" / "manifest.json"

    obr_step(
        context,
        {
            "artifacts_manifest": str(manifest_path),
            "obr_rtn": True,
            "obr_alpha": 0.5,
            "percdamp": 0.01,
            "blocksize": 2,
        },
        artifacts,
    )

    weight = context.state["model"].body.weight.detach()
    assert weight[0, 1].item() == 0.0
    assert weight[0, 3].item() == 0.0
    assert weight[1, 0].item() == 0.0
    assert weight[1, 3].item() == 0.0
    assert context.runtime_namespace("quantization")["manager"] is not None
    assert context.runtime_namespace("quantization")["obr_transform_applied"] is True


def test_obr_step_non_rtn_materializes_and_removes_quant_manager(tmp_path: Path) -> None:
    context, artifacts = _context(tmp_path)
    manager = context.runtime_namespace("quantization")["manager"]

    obr_step(
        context,
        {
            "artifacts_from": "sparsegpt",
            "obr_rtn": False,
            "obr_alpha": 0.5,
            "percdamp": 0.01,
            "blocksize": 2,
        },
        artifacts,
    )

    runtime = context.runtime_namespace("quantization")
    assert runtime["manager"] is None
    assert runtime["materialized"] is True
    assert runtime["post_quantize_weights_materialized"] is True
    assert runtime["quantization_manager_removed"] is True
    assert artifacts.metrics["quantization_manager_removed"] == 1.0
    assert manager.removed is True
    assert manager.leave_parametrized is True


def test_obr_rtn_materialize_preserves_live_quantized_weight(tmp_path: Path) -> None:
    context, obr_artifacts = _context(tmp_path, parametrized_weight=True)
    manager = context.runtime_namespace("quantization")["manager"]

    obr_step(
        context,
        {
            "artifacts_from": "sparsegpt",
            "obr_rtn": True,
            "obr_alpha": 0.5,
            "percdamp": 0.01,
            "blocksize": 2,
        },
        obr_artifacts,
    )

    expected_quantized = context.state["model"].body.weight.detach().clone()

    materialize_artifacts = StepArtifacts(
        step_name="materialize",
        step_dir=tmp_path / "run" / "steps" / "materialize",
    )
    materialize_artifacts.step_dir.mkdir(parents=True, exist_ok=True)
    materialize_step(context, {}, materialize_artifacts)

    final_weight = context.state["model"].body.weight.detach()
    runtime = context.runtime_namespace("quantization")
    assert torch.allclose(final_weight, expected_quantized)
    assert runtime["manager"] is None
    assert runtime["materialized"] is True
    assert runtime["quantization_manager_removed"] is True
    assert manager.removed is True
