from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch

from pipeline.context import RunContext, StepArtifacts
from pipeline.sparsity.common import mlx_sparse_pattern, pack_mlx_sparse_meta
from pipeline.steps.sparsify import (
    _magnitude_semi_structured_mask,
    sparsify_step,
)


class TinySparseModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = torch.nn.Linear(8, 4, bias=False)
        self.lm_head = torch.nn.Linear(4, 3, bias=False)

    def forward(self, x: torch.Tensor) -> SimpleNamespace:
        hidden = self.body(x)
        logits = self.lm_head(hidden)
        return SimpleNamespace(logits=logits)


def _context(tmp_path: Path, model: torch.nn.Module) -> tuple[RunContext, StepArtifacts]:
    context = RunContext(
        run_name="sparse-test",
        seed=17,
        root_dir=tmp_path / "run",
        state={"model": model, "tokenizer": object(), "device": "cpu", "objects": {}},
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


def test_pack_mlx_sparse_meta_matches_expected_pattern_convention() -> None:
    mask = torch.tensor(
        [
            [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
            [0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0],
        ],
        dtype=torch.float32,
    )

    meta = pack_mlx_sparse_meta(mask, kept=1, group=4)

    assert meta.dtype == torch.uint16
    assert tuple(meta.shape) == (2, 1)
    assert mlx_sparse_pattern(kept=1, group=4) == "3:4"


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
    mask_payload = torch.load(artifacts.step_dir / "mask.pt")
    assert mask_payload["format"] == "mlx_sparse_meta_v1"
    assert mask_payload["modules"]["body"]["pattern"] == "2:4"
    assert mask_payload["modules"]["body"]["mlx_sparse_pattern"] == "2:4"
    assert mask_payload["modules"]["body"]["meta"].dtype == torch.uint8
    assert mask_payload["modules"]["body"]["shape"] == [4, 8]
    assert artifacts.metrics["modules"] == 1.0
    assert artifacts.metrics["n"] == 2
    assert artifacts.metrics["m"] == 4
    assert context.state["objects"]["sparsity"]["materialized"] is True
    assert context.state["runtime"]["sparsity"]["materialized"] is True


def test_sparsify_step_runs_sparsegpt_and_records_artifacts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model = TinySparseModel().eval()
    with torch.no_grad():
        body_before = model.body.weight.detach().clone()
        lm_head_before = model.lm_head.weight.detach().clone()

    class FakePruner:
        def __init__(self, mask: torch.Tensor) -> None:
            self.mask = mask

    class FakeManager:
        def __init__(self, modules: list[torch.nn.Linear]) -> None:
            self._pruners: dict[tuple[torch.nn.Module, str], FakePruner] = {}
            for module in modules:
                mask = torch.tensor(
                    [
                        [1, 0, 1, 0, 1, 0, 1, 0],
                        [1, 0, 1, 0, 1, 0, 1, 0],
                        [1, 0, 1, 0, 1, 0, 1, 0],
                        [1, 0, 1, 0, 1, 0, 1, 0],
                    ],
                    dtype=module.weight.dtype,
                )
                module.weight.data = module.weight.data * mask
                self._pruners[(module, "weight")] = FakePruner(mask)

        def get_pruners(self) -> dict[tuple[torch.nn.Module, str], FakePruner]:
            return self._pruners

        def remove(self) -> None:
            return None

    class FakeSparseGPT:
        @staticmethod
        def setup_modules(modules: list[torch.nn.Linear], **kwargs) -> FakeManager:
            assert kwargs["pruning_type"] == "semi-structured"
            assert kwargs["n"] == 2
            assert kwargs["m"] == 4
            assert kwargs["calibration_iterations"] == 2
            return FakeManager(modules)

    monkeypatch.setattr(
        "pipeline.sparsity.sparsegpt.load_token_batches",
        lambda **_: (
            [{"x": torch.ones(1, 8)}, {"x": torch.full((1, 8), 2.0)}],
            {"dataset": "toy", "split": "train"},
        ),
    )
    monkeypatch.setattr("pipeline.sparsity.sparsegpt.load_sparsegpt_backend", lambda: FakeSparseGPT)

    context, artifacts = _context(tmp_path, model)
    sparsify_step(
        context,
        {
            "method": "sparsegpt",
            "pattern": "2:4",
            "data": {"dataset": "toy", "split": "train", "n_samples": 2, "seq_len": 8},
        },
        artifacts,
    )

    assert not torch.allclose(model.body.weight, body_before)
    assert torch.allclose(model.lm_head.weight, lm_head_before)
    assert torch.equal(model.body.weight.detach().ne(0).view(4, 2, 4).sum(dim=-1), torch.full((4, 2), 2))
    assert (artifacts.step_dir / "mask.pt").exists()
    assert (artifacts.step_dir / "mask_meta.json").exists()
    assert (artifacts.step_dir / "meta.json").exists()
    assert (artifacts.step_dir / "data_snapshot.json").exists()
    mask_payload = torch.load(artifacts.step_dir / "mask.pt")
    assert mask_payload["format"] == "mlx_sparse_meta_v1"
    assert mask_payload["modules"]["body"]["pattern"] == "2:4"
    assert mask_payload["modules"]["body"]["mlx_sparse_pattern"] == "2:4"
    assert artifacts.metrics["modules"] == 1.0
    assert artifacts.metrics["n"] == 2
    assert artifacts.metrics["m"] == 4
    assert context.state["runtime"]["sparsity"]["method"] == "sparsegpt"
    assert context.state["runtime"]["sparsity"]["materialized"] is True
