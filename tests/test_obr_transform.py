from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from pipeline.context import RunContext, StepArtifacts
from pipeline.steps.transform import transform_step


class TinyObrModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = torch.nn.Linear(4, 2, bias=False)

    def forward(self, x: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(logits=self.body(x))


def _context(tmp_path: Path) -> tuple[RunContext, StepArtifacts]:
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
    torch.save(xtx, module_dir / "xtx.pt")
    manifest = {
        "producer_step": "sparsegpt",
        "producer_method": "sparsegpt",
        "artifact_kinds": ["dense_weight", "mask", "xtx"],
        "modules": [
            {
                "index": 0,
                "name": "body",
                "paths": {
                    "dense_weight": "modules/0000/dense_weight.pt",
                    "mask": "modules/0000/mask.pt",
                    "xtx": "modules/0000/xtx.pt",
                },
            }
        ],
    }
    (sparse_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    class FakeQuantManager:
        def __init__(self) -> None:
            self.removed = False

        def remove(self) -> None:
            self.removed = True

    manager = FakeQuantManager()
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
                    "meta": {
                        "backend": "qlip",
                        "weights_only": True,
                        "weights": {
                            "type": "int",
                            "n_bit": 4,
                            "symmetric": True,
                            "granularity": "per-channel",
                        },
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


def test_obr_transform_consumes_runtime_state_and_removes_quant_manager(tmp_path: Path) -> None:
    context, artifacts = _context(tmp_path)

    transform_step(
        context,
        {
            "method": "obr",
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
    assert context.runtime_namespace("quantization")["manager"] is None
    assert context.runtime_namespace("quantization")["meta"]["obr_transform_applied"] is True
    assert context.runtime_namespace("quantization")["meta"]["post_quantize_weights_materialized"] is True
    assert artifacts.metrics["quantization_manager_removed"] == 1.0
    assert (artifacts.step_dir / "meta.json").exists()
