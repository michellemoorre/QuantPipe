from __future__ import annotations

from pathlib import Path

import torch

from pipeline.context import RunContext, StepArtifacts
from pipeline.steps.materialize import materialize_step


def _artifacts(tmp_path: Path) -> StepArtifacts:
    step_dir = tmp_path / "run" / "steps" / "materialize"
    step_dir.mkdir(parents=True, exist_ok=True)
    return StepArtifacts(step_name="materialize", step_dir=step_dir)


def _context(tmp_path: Path) -> RunContext:
    model = torch.nn.Linear(4, 4, bias=False)
    return RunContext(
        run_name="materialize-test",
        seed=1,
        root_dir=tmp_path / "run",
        state={
            "model": model,
            "objects": {},
            "runtime": {
                "quantization": {
                    "backend": "qlip",
                    "manager": object(),
                    "meta": {"backend": "qlip"},
                }
            },
        },
    )


def test_materialize_step_writes_quantization_artifacts(tmp_path: Path, monkeypatch) -> None:
    artifacts = _artifacts(tmp_path)
    context = _context(tmp_path)

    def fake_materialize_quantized_model(
        model,
        quantization_runtime,
        output_dir,
        *,
        save_full_state=False,
        save_model_state=False,
    ):
        full_state = output_dir / "full_state.pth" if save_full_state else None
        model_state = output_dir / "model_state_dict.pt" if save_model_state else None
        if full_state is not None:
            full_state.write_bytes(b"full")
        if model_state is not None:
            model_state.write_bytes(b"model")
        return {
            "quantization_manager_removed": True,
            "full_state_path": full_state,
            "model_state_path": model_state,
        }

    monkeypatch.setattr(
        "pipeline.steps.materialize.materialize_quantized_model",
        fake_materialize_quantized_model,
    )

    materialize_step(context, {}, artifacts)

    assert artifacts.metrics["materialized_artifacts"] == 0.0
    assert artifacts.metrics["quantization_manager_removed"] == 1.0
    assert (artifacts.step_dir / "meta.json").exists()
    assert context.runtime_namespace("quantization")["manager"] is None


def test_materialize_step_can_write_optional_heavy_artifacts(tmp_path: Path, monkeypatch) -> None:
    artifacts = _artifacts(tmp_path)
    context = _context(tmp_path)

    def fake_materialize_quantized_model(
        model,
        quantization_runtime,
        output_dir,
        *,
        save_full_state=False,
        save_model_state=False,
    ):
        full_state = output_dir / "full_state.pth" if save_full_state else None
        model_state = output_dir / "model_state_dict.pt" if save_model_state else None
        if full_state is not None:
            full_state.write_bytes(b"full")
        if model_state is not None:
            model_state.write_bytes(b"model")
        return {
            "quantization_manager_removed": True,
            "full_state_path": full_state,
            "model_state_path": model_state,
        }

    monkeypatch.setattr(
        "pipeline.steps.materialize.materialize_quantized_model",
        fake_materialize_quantized_model,
    )

    materialize_step(
        context,
        {"save_full_state": True, "save_model_state": True},
        artifacts,
    )

    assert artifacts.metrics["materialized_artifacts"] == 2.0
    assert artifacts.metrics["quantization_manager_removed"] == 1.0
    assert (artifacts.step_dir / "meta.json").exists()
    assert context.runtime_namespace("quantization")["manager"] is None
