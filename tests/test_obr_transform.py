from __future__ import annotations

from pathlib import Path
import torch

from pipeline.context import RunContext, StepArtifacts
from pipeline.steps.materialize import materialize_step
from pipeline.steps.obr import obr_step
from tests.obr_toy import ToyCausalLM, calibration_batches


def _context(tmp_path: Path) -> tuple[RunContext, StepArtifacts]:
    torch.manual_seed(0)
    model = ToyCausalLM().eval()
    context = RunContext(
        run_name="obr-test",
        seed=7,
        root_dir=tmp_path / "run",
        state={
            "model": model,
            "tokenizer": object(),
            "device": "cpu",
            "objects": {},
        },
    )
    artifacts = StepArtifacts(
        step_name="obr",
        step_dir=tmp_path / "run" / "steps" / "obr",
    )
    artifacts.step_dir.mkdir(parents=True, exist_ok=True)
    return context, artifacts


def _obr_config() -> dict[str, object]:
    return {
        "data": {"dataset": "toy", "split": "train", "n_samples": 2, "seq_len": 4},
        "weights": {
            "type": "int",
            "n_bit": 4,
            "symmetric": True,
            "granularity": "per-channel",
        },
        "pattern": "1:2",
        "percdamp": 0.01,
        "obr_alpha": 0.5,
    }


def test_obr_step_materializes_sparse_quantized_weights(tmp_path: Path, monkeypatch) -> None:
    context, artifacts = _context(tmp_path)
    before = context.state["model"].model.layers[0].self_attn.q_proj.weight.detach().clone()

    monkeypatch.setattr(
        "pipeline.transforms.obr.load_token_batches",
        lambda **_: (calibration_batches(), {"dataset": "toy", "split": "train"}),
    )

    obr_step(context, _obr_config(), artifacts)

    after = context.state["model"].model.layers[0].self_attn.q_proj.weight.detach()
    quant_runtime = context.runtime_namespace("quantization")
    sparsity_runtime = context.runtime_namespace("sparsity")

    assert not torch.allclose(after, before)
    assert int((after == 0).sum().item()) > 0
    assert quant_runtime["backend"] == "obr"
    assert quant_runtime["method"] == "rtn"
    assert quant_runtime["manager"] is None
    assert quant_runtime["materialized"] is True
    assert sparsity_runtime["method"] == "obr"
    assert sparsity_runtime["materialized"] is True
    assert artifacts.metrics["modules"] == 14.0
    assert artifacts.metrics["sparsity"] > 0.0
    assert (artifacts.step_dir / "data_snapshot.json").exists()
    assert (artifacts.step_dir / "meta.json").exists()


def test_materialize_step_is_noop_for_obr_runtime(tmp_path: Path, monkeypatch) -> None:
    context, obr_artifacts = _context(tmp_path)
    monkeypatch.setattr(
        "pipeline.transforms.obr.load_token_batches",
        lambda **_: (calibration_batches(), {"dataset": "toy", "split": "train"}),
    )

    obr_step(context, _obr_config(), obr_artifacts)
    expected = context.state["model"].model.layers[1].mlp.down_proj.weight.detach().clone()

    materialize_artifacts = StepArtifacts(
        step_name="materialize",
        step_dir=tmp_path / "run" / "steps" / "materialize",
    )
    materialize_artifacts.step_dir.mkdir(parents=True, exist_ok=True)
    materialize_step(context, {}, materialize_artifacts)

    final_weight = context.state["model"].model.layers[1].mlp.down_proj.weight.detach()
    assert torch.allclose(final_weight, expected)
    assert context.runtime_namespace("quantization")["backend"] == "obr"
    assert context.runtime_namespace("quantization")["materialized"] is True


def test_obr_step_rejects_legacy_artifact_config(tmp_path: Path, monkeypatch) -> None:
    context, artifacts = _context(tmp_path)
    monkeypatch.setattr(
        "pipeline.transforms.obr.load_token_batches",
        lambda **_: (calibration_batches(), {"dataset": "toy", "split": "train"}),
    )

    try:
        obr_step(
            context,
            {
                **_obr_config(),
                "artifacts_from": "sparsegpt",
            },
            artifacts,
        )
    except ValueError as exc:
        assert "legacy artifact-driven config shape" in str(exc)
    else:
        raise AssertionError("obr_step should reject the legacy artifact-driven config shape")


def test_obr_step_rejects_existing_quantize_runtime(tmp_path: Path, monkeypatch) -> None:
    context, artifacts = _context(tmp_path)
    context.state["runtime"] = {
        "quantization": {
            "backend": "qlip",
            "weights_only": True,
        }
    }
    monkeypatch.setattr(
        "pipeline.transforms.obr.load_token_batches",
        lambda **_: (calibration_batches(), {"dataset": "toy", "split": "train"}),
    )

    try:
        obr_step(context, _obr_config(), artifacts)
    except RuntimeError as exc:
        assert "expects a dense model" in str(exc)
    else:
        raise AssertionError("obr_step should reject an existing quantization runtime")
