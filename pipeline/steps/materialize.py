from __future__ import annotations

from pathlib import Path

from pipeline.context import RunContext, StepArtifacts
from pipeline.quantization.materialize import materialize_quantized_model


def materialize_step(context: RunContext, config: dict[str, object], artifacts: StepArtifacts) -> None:
    model = context.state.get("model")
    if model is None:
        raise RuntimeError("materialize step requires model in runtime state.")

    materialized_paths: list[str] = []
    quantization_runtime = context.get_runtime_value(
        "quantization",
        "meta",
        legacy_object_key="quantization",
    )
    quantization_state = context.get_runtime_value(
        "quantization",
        "manager",
        legacy_object_key="quantization",
    )
    quantization_namespace = context.runtime_namespace("quantization")
    quantization_payload = {
        **({} if not isinstance(quantization_namespace, dict) else quantization_namespace),
        "manager": quantization_state,
        "meta": quantization_runtime,
    }

    if quantization_payload.get("backend") == "qlip":
        qlip_dir = artifacts.step_dir / "qlip"
        qlip_dir.mkdir(parents=True, exist_ok=True)
        qlip_meta = materialize_quantized_model(model, quantization_payload, qlip_dir)
        qlip_meta = {
            **qlip_meta,
            "full_state_path": str(qlip_meta["full_state_path"]),
            "model_state_path": str(qlip_meta["model_state_path"]),
        }
        materialized_paths.extend(
            [
                qlip_meta["full_state_path"],
                qlip_meta["model_state_path"],
            ]
        )
        context.record_runtime_value("quantization", "manager", None)
    else:
        qlip_meta = {"quantization_manager_removed": False}

    meta = {
        "step_kind": "materialize",
        "materialized_paths": materialized_paths,
        "quantization": qlip_meta,
        "config": dict(config),
    }
    context.write_json(artifacts.step_dir / "meta.json", meta)
    artifacts.metrics["materialized_artifacts"] = float(len(materialized_paths))
    artifacts.metrics["quantization_manager_removed"] = float(
        bool(qlip_meta.get("quantization_manager_removed"))
    )
