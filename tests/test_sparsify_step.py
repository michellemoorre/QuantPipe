from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import json

import torch
import torch.nn.utils.parametrize as parametrize

from pipeline.sparsity.sparsegpt import ModuleSecondOrderStats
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

    def forward(self, x: torch.Tensor) -> SimpleNamespace:
        hidden = self.body(x)
        logits = self.lm_head(hidden)
        return SimpleNamespace(logits=logits)


def _fake_magnitude_backend() -> dict[str, object]:
    def scheme_cls(**kwargs):
        return SimpleNamespace(**kwargs)

    def magnitude_unstructured(weight: torch.Tensor, scheme: SimpleNamespace) -> torch.Tensor:
        keep = int(round(weight.numel() * (1.0 - float(scheme.sparsity))))
        if keep <= 0:
            return torch.zeros_like(weight)
        flat = weight.abs().reshape(-1)
        threshold = flat.topk(keep).values.min()
        return (weight.abs() >= threshold).to(dtype=weight.dtype)

    def magnitude_semi_structured(weight: torch.Tensor, scheme: SimpleNamespace) -> torch.Tensor:
        n = int(scheme.n)
        m = int(scheme.m)
        if weight.ndim != 2 or weight.shape[1] % m != 0:
            raise ValueError("fake semi-structured backend expects 2D weights divisible by block width.")
        mask = torch.zeros_like(weight, dtype=torch.bool)
        for row in range(weight.shape[0]):
            for start in range(0, weight.shape[1], m):
                block = weight[row, start : start + m].abs()
                keep_idx = torch.topk(block, k=n).indices
                mask[row, start : start + m][keep_idx] = True
        return mask.to(dtype=weight.dtype)

    return {
        "scheme_cls": scheme_cls,
        "unstructured": magnitude_unstructured,
        "semi_structured": magnitude_semi_structured,
    }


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


def test_magnitude_mask_keeps_expected_n_per_block(monkeypatch) -> None:
    weight = torch.tensor(
        [
            [1.0, 4.0, 2.0, 3.0, 0.5, 0.4, 0.3, 0.2],
            [8.0, 7.0, 6.0, 5.0, 1.0, 2.0, 3.0, 4.0],
        ]
    )
    monkeypatch.setattr(
        "pipeline.sparsity.magnitude.load_magnitude_backend",
        _fake_magnitude_backend,
    )

    mask = _magnitude_semi_structured_mask(weight, n=2, m=4)
    blocks = mask.view(mask.shape[0], mask.shape[1] // 4, 4)

    assert torch.equal(blocks.sum(dim=-1), torch.full((2, 2), 2.0))


def test_sparsify_step_records_magnitude_meta_with_materialized_weights(tmp_path: Path, monkeypatch) -> None:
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
    monkeypatch.setattr(
        "pipeline.sparsity.magnitude.load_magnitude_backend",
        _fake_magnitude_backend,
    )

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
    assert not (artifacts.step_dir / "mask.pt").exists()
    assert not (artifacts.step_dir / "mask_meta.json").exists()
    assert (artifacts.step_dir / "meta.json").exists()
    sparsity_meta = context.state["runtime"]["sparsity"]
    assert sparsity_meta["mode"] == "immediate"
    assert sparsity_meta["materialized"] is True
    assert sparsity_meta["modules"] == ["body"]
    assert artifacts.metrics["modules"] == 1.0
    assert artifacts.metrics["n"] == 2
    assert artifacts.metrics["m"] == 4
    assert context.state["runtime"]["sparsity"]["materialized"] is True


def test_sparsify_step_runs_sparsegpt_with_materialized_weights(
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
            "emit_artifacts": ["mask", "dense_weight", "xtx"],
        },
        artifacts,
    )

    assert not torch.allclose(model.body.weight, body_before)
    assert torch.allclose(model.lm_head.weight, lm_head_before)
    assert torch.equal(model.body.weight.detach().ne(0).view(4, 2, 4).sum(dim=-1), torch.full((4, 2), 2))
    assert not (artifacts.step_dir / "mask.pt").exists()
    assert not (artifacts.step_dir / "mask_meta.json").exists()
    assert (artifacts.step_dir / "meta.json").exists()
    assert (artifacts.step_dir / "data_snapshot.json").exists()
    assert artifacts.metrics["modules"] == 1.0
    assert artifacts.metrics["n"] == 2
    assert artifacts.metrics["m"] == 4
    assert context.state["runtime"]["sparsity"]["method"] == "sparsegpt"
    assert context.state["runtime"]["sparsity"]["mode"] == "immediate"
    assert context.state["runtime"]["sparsity"]["materialized"] is True
    assert context.state["runtime"]["sparsity"]["emitted_artifacts"] == ["dense_weight", "mask", "xtx"]
    manifest_path = Path(context.state["runtime"]["sparsity"]["sparse_artifacts_path"])
    assert manifest_path.exists()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["manifest_version"] == 2
    assert payload["artifact_kinds"] == ["dense_weight", "mask", "xtx"]
    assert payload["producer_method"] == "sparsegpt"
    assert [module["name"] for module in payload["modules"]] == ["body"]
    body_artifacts = payload["modules"][0]["artifacts"]
    assert body_artifacts["dense_weight"]["storage"] == "dense"
    assert body_artifacts["mask"]["storage"] == "dense"
    assert body_artifacts["xtx"]["storage"] == "upper_triangle"
    xtx_tensor = torch.load(manifest_path.parent / body_artifacts["xtx"]["path"], map_location="cpu", weights_only=False)
    assert xtx_tensor.ndim == 1
    assert xtx_tensor.numel() == 36
    assert "mask_tensors" not in context.state["runtime"]["sparsity"]
    assert "dense_weights" not in context.state["runtime"]["sparsity"]
    assert "xtx_matrices" not in context.state["runtime"]["sparsity"]


def test_sparsify_step_runs_wanda_with_materialized_weights(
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

    class WeightMaskParametrization(torch.nn.Module):
        def __init__(self, mask: torch.Tensor) -> None:
            super().__init__()
            self.register_buffer("mask", mask)

        def forward(self, weight: torch.Tensor) -> torch.Tensor:
            return weight * self.mask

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
                parametrize.register_parametrization(
                    module,
                    "weight",
                    WeightMaskParametrization(mask),
                )
                self._pruners[(module, "weight")] = FakePruner(mask)

        def get_pruners(self) -> dict[tuple[torch.nn.Module, str], FakePruner]:
            return self._pruners

        def remove(self) -> None:
            for module, parameter_name in self._pruners:
                parametrize.remove_parametrizations(module, parameter_name, leave_parametrized=False)

    class FakeWanda:
        @staticmethod
        def setup_modules(modules: list[torch.nn.Linear], **kwargs) -> FakeManager:
            assert kwargs["pruning_type"] == "semi-structured"
            assert kwargs["n"] == 2
            assert kwargs["m"] == 4
            assert kwargs["calibration_iterations"] == 2
            return FakeManager(modules)

    monkeypatch.setattr(
        "pipeline.sparsity.wanda.load_token_batches",
        lambda **_: (
            [{"x": torch.ones(1, 8)}, {"x": torch.full((1, 8), 2.0)}],
            {"dataset": "toy", "split": "train"},
        ),
    )
    monkeypatch.setattr("pipeline.sparsity.wanda.load_wanda_backend", lambda: FakeWanda)

    context, artifacts = _context(tmp_path, model)
    sparsify_step(
        context,
        {
            "method": "wanda",
            "pattern": "2:4",
            "data": {"dataset": "toy", "split": "train", "n_samples": 2, "seq_len": 8},
            "emit_artifacts": ["mask", "dense_weight", "xtx"],
        },
        artifacts,
    )

    assert not torch.allclose(model.body.weight, body_before)
    assert torch.allclose(model.lm_head.weight, lm_head_before)
    assert torch.equal(model.body.weight.detach().ne(0).view(4, 2, 4).sum(dim=-1), torch.full((4, 2), 2))
    assert not (artifacts.step_dir / "mask.pt").exists()
    assert not (artifacts.step_dir / "mask_meta.json").exists()
    assert (artifacts.step_dir / "meta.json").exists()
    assert (artifacts.step_dir / "data_snapshot.json").exists()
    assert artifacts.metrics["modules"] == 1.0
    assert artifacts.metrics["n"] == 2
    assert artifacts.metrics["m"] == 4
    assert context.state["runtime"]["sparsity"]["method"] == "wanda"
    assert context.state["runtime"]["sparsity"]["mode"] == "immediate"
    assert context.state["runtime"]["sparsity"]["materialized"] is True
    assert context.state["runtime"]["sparsity"]["emitted_artifacts"] == ["dense_weight", "mask", "xtx"]
    manifest_path = Path(context.state["runtime"]["sparsity"]["sparse_artifacts_path"])
    assert manifest_path.exists()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["manifest_version"] == 2
    assert payload["artifact_kinds"] == ["dense_weight", "mask", "xtx"]
    assert payload["producer_method"] == "wanda"
    assert [module["name"] for module in payload["modules"]] == ["body"]
    body_artifacts = payload["modules"][0]["artifacts"]
    assert body_artifacts["dense_weight"]["storage"] == "dense"
    assert body_artifacts["mask"]["storage"] == "dense"
    assert body_artifacts["xtx"]["storage"] == "upper_triangle"
    xtx_tensor = torch.load(manifest_path.parent / body_artifacts["xtx"]["path"], map_location="cpu", weights_only=False)
    assert xtx_tensor.ndim == 1
    assert xtx_tensor.numel() == 36
    assert "mask_tensors" not in context.state["runtime"]["sparsity"]
    assert "dense_weights" not in context.state["runtime"]["sparsity"]
    assert "xtx_matrices" not in context.state["runtime"]["sparsity"]


def test_module_second_order_stats_counts_flattened_token_rows() -> None:
    layer = torch.nn.Linear(4, 2, bias=False)
    stats = ModuleSecondOrderStats(layer)

    stats.add_batch(torch.ones(2, 3, 4))

    assert stats.nsamples == 6


def test_sparsify_step_runtime_magnitude_preserves_weights_and_masks_forward(
    tmp_path: Path,
) -> None:
    model = TinySparseModel().eval()
    inputs = torch.ones(2, 8)
    dense_output = model(inputs).logits.detach().clone()
    body_before = model.body.weight.detach().clone()

    context, artifacts = _context(tmp_path, model)
    sparsify_step(
        context,
        {
            "method": "magnitude",
            "mode": "runtime",
            "pattern": "2:4",
        },
        artifacts,
    )

    runtime_state = context.state["runtime"]["sparsity"]
    sparse_output = model(inputs).logits.detach().clone()

    assert runtime_state["method"] == "magnitude"
    assert runtime_state["mode"] == "runtime"
    assert runtime_state["materialized"] is False
    assert runtime_state["hooks_active"] is True
    assert runtime_state["modules"] == ["body"]
    assert runtime_state["param_groups"] == []
    assert torch.allclose(model.body.weight, body_before)
    assert not torch.allclose(dense_output, sparse_output)


def test_sparsify_step_runtime_magnitude_rejects_unstructured(tmp_path: Path) -> None:
    model = TinySparseModel().eval()
    context, artifacts = _context(tmp_path, model)

    try:
        sparsify_step(
            context,
            {
                "method": "magnitude",
                "mode": "runtime",
                "pruning_type": "unstructured",
                "sparsity": 0.5,
            },
            artifacts,
        )
    except ValueError as exc:
        assert "only semi-structured n:m" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def test_sparsify_step_rejects_runtime_mode_for_non_magnitude(tmp_path: Path) -> None:
    model = TinySparseModel().eval()
    context, artifacts = _context(tmp_path, model)

    try:
        sparsify_step(
            context,
            {
                "method": "wanda",
                "mode": "runtime",
                "pattern": "2:4",
            },
            artifacts,
        )
    except ValueError as exc:
        assert "supported only for method=magnitude" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
