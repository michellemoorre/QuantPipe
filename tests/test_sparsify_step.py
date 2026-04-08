from __future__ import annotations

from pathlib import Path

import torch

from pipeline.context import RunContext, StepArtifacts
from pipeline.steps.sparsify import (
    _magnitude_semi_structured_mask,
    sparsify_step,
)


class TinySparseModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = torch.nn.Linear(8, 4, bias=False)
        self.lm_head = torch.nn.Linear(4, 3, bias=False)


def _context(tmp_path: Path, model: torch.nn.Module) -> tuple[RunContext, StepArtifacts]:
    context = RunContext(
        run_name="sparse-test",
        seed=17,
        root_dir=tmp_path / "run",
        state={"model": model, "objects": {}},
    )
    artifacts = StepArtifacts(
        step_name="sparsify",
        step_dir=tmp_path / "run" / "steps" / "sparsify",
    )
    artifacts.step_dir.mkdir(parents=True, exist_ok=True)
    return context, artifacts


def test_magnitude_mask_keeps_expected_n_per_block() -> None:
    weight = torch.tensor(
        [
            [1.0, 4.0, 2.0, 3.0, 0.5, 0.4, 0.3, 0.2],
            [8.0, 7.0, 6.0, 5.0, 1.0, 2.0, 3.0, 4.0],
        ]
    )

    mask = _magnitude_semi_structured_mask(weight, n=2, m=4)
    blocks = mask.view(mask.shape[0], mask.shape[1] // 4, 4)

    assert torch.equal(blocks.sum(dim=-1), torch.full((2, 2), 2.0))


def test_sparsify_step_materializes_magnitude_mask_and_records_artifacts(tmp_path: Path) -> None:
    model = TinySparseModel().eval()
    with torch.no_grad():
        model.body.weight.copy_(
            torch.tensor(
                [
                    [1.0, 4.0, 2.0, 3.0, 0.5, 0.4, 0.3, 0.2],
                    [8.0, 7.0, 6.0, 5.0, 1.0, 2.0, 3.0, 4.0],
                    [0.0, 1.0, 0.0, 2.0, 8.0, 6.0, 7.0, 5.0],
                    [1.0, 1.5, 2.0, 2.5, 9.0, 8.5, 8.0, 7.5],
                ]
            )
        )
        lm_head_before = model.lm_head.weight.detach().clone()

    context, artifacts = _context(tmp_path, model)
    sparsify_step(
        context,
        {
            "method": "magnitude",
            "pattern": "2:4",
        },
        artifacts,
    )

    body_blocks = model.body.weight.detach().ne(0).view(4, 2, 4)
    assert torch.equal(body_blocks.sum(dim=-1), torch.full((4, 2), 2))
    assert torch.allclose(model.lm_head.weight, lm_head_before)
    assert (artifacts.step_dir / "mask.pt").exists()
    assert (artifacts.step_dir / "mask_meta.json").exists()
    assert (artifacts.step_dir / "meta.json").exists()
    assert artifacts.metrics["method"] == "magnitude"
    assert artifacts.metrics["pruning_type"] == "semi-structured"
    assert artifacts.metrics["n"] == 2
    assert artifacts.metrics["m"] == 4
    assert context.state["objects"]["sparsity"]["materialized"] is True
    assert context.state["runtime"]["sparsity"]["materialized"] is True
