from __future__ import annotations

from pathlib import Path
from typing import Any

from pipeline.context import RunContext, StepArtifacts
from pipeline.quantization.materialize import materialize_quantized_model
from pipeline.transforms.rotations import materialize_spinquant


def materialize_step(context: RunContext, config: dict[str, object], artifacts: StepArtifacts) -> None:
    model = context.state.get("model")
    if model is None:
        raise RuntimeError("materialize step requires model in runtime state.")

    materialized_paths: list[str] = []
    transforms_namespace = context.runtime_namespace("transforms")
    rotate_runtime = transforms_namespace.get("rotate") if isinstance(transforms_namespace, dict) else None

    rotate_meta: dict[str, Any]
    if isinstance(rotate_runtime, dict) and _rotate_requires_materialization(rotate_runtime):
        rotate_dir = artifacts.step_dir / "rotate"
        rotate_dir.mkdir(parents=True, exist_ok=True)
        rotate_rotation_path = rotate_dir / "rotation.pt"
        rotations_payload = _extract_rotate_payload(model, rotate_runtime)

        if rotations_payload["R1"] is not None:
            import torch

            torch.save(rotations_payload, rotate_rotation_path)
            materialized_paths.append(str(rotate_rotation_path))

        rotate_meta = materialize_spinquant(
            model,
            rotations=rotate_runtime,
            apply_r4=(
                bool(rotate_runtime.get("apply_r4"))
                if rotate_runtime.get("apply_r4") is not None
                else None
            ),
        )
        context.record_runtime_value(
            "transforms",
            "rotate",
            {
                **rotate_runtime,
                **rotate_meta,
                "materialized": bool(rotate_meta.get("materialized")),
                "path": (
                    rotate_rotation_path
                    if rotations_payload["R1"] is not None
                    else rotate_runtime.get("path")
                ),
                "R1": rotations_payload["R1"],
                "R2": list(rotations_payload["R2"]),
                "down_proj_hadamard_hooks": None,
                "hooks_active": False,
            },
        )
    else:
        rotate_meta = {"materialized": False}

    quantization_namespace = context.runtime_namespace("quantization")
    quantization_payload = (
        {}
        if not isinstance(quantization_namespace, dict)
        else dict(quantization_namespace)
    )

    if quantization_payload.get("backend") == "qlip":
        if (
            bool(config.get("save_full_state", False))
            and bool(quantization_payload.get("post_quantize_weights_materialized", False))
        ):
            raise RuntimeError(
                "materialize.save_full_state is unsupported after a post-quantize weight rewrite such as OBR."
            )
        qlip_dir = artifacts.step_dir / "qlip"
        qlip_dir.mkdir(parents=True, exist_ok=True)
        qlip_meta = materialize_quantized_model(
            model,
            quantization_payload,
            qlip_dir,
            save_full_state=bool(config.get("save_full_state", False)),
            save_model_state=bool(config.get("save_model_state", False)),
        )
        serialized_paths = {
            key: (str(path) if path is not None else None)
            for key, path in qlip_meta.items()
            if key.endswith("_path")
        }
        qlip_meta = {
            **qlip_meta,
            **serialized_paths,
        }
        materialized_paths.extend(
            [
                path
                for path in (
                    qlip_meta.get("full_state_path"),
                    qlip_meta.get("model_state_path"),
                )
                if path is not None
            ]
        )
        context.replace_runtime_namespace(
            "quantization",
            {
                **quantization_payload,
                "manager": None,
                "materialized": True,
                **qlip_meta,
            },
        )
    else:
        qlip_meta = {"quantization_manager_removed": False}

    meta = {
        "step_kind": "materialize",
        "materialized_paths": materialized_paths,
        "transforms": {
            "rotate": rotate_meta,
        },
        "quantization": qlip_meta,
        "config": dict(config),
    }
    context.write_json(artifacts.step_dir / "meta.json", meta)
    artifacts.metrics["materialized_artifacts"] = float(len(materialized_paths))
    artifacts.metrics["rotate_materialized"] = float(bool(rotate_meta.get("materialized")))
    artifacts.metrics["rotate_parametrized_modules_removed"] = float(
        rotate_meta.get("parametrized_modules_removed", 0)
    )
    artifacts.metrics["quantization_manager_removed"] = float(
        bool(qlip_meta.get("quantization_manager_removed"))
    )


def _rotate_requires_materialization(rotate_runtime: dict[str, Any]) -> bool:
    if bool(rotate_runtime.get("materialized", False)):
        return False
    return bool(
        rotate_runtime.get("trainable")
        or rotate_runtime.get("hooks_active")
        or rotate_runtime.get("R1") is not None
        or rotate_runtime.get("path") is not None
    )


def _extract_rotate_payload(
    model: Any,
    rotate_runtime: dict[str, Any],
) -> dict[str, Any]:
    rotations_payload = {
        "R1": None,
        "R2": [],
    }
    if hasattr(model, "_sq_R1"):
        rotations_payload["R1"] = model._sq_R1.detach().cpu()
        r2_names = sorted(
            [
                name
                for name in model._parameters.keys()
                if name.startswith("_sq_R2_")
            ],
            key=lambda item: int(item.rsplit("_", 1)[1]),
        )
        rotations_payload["R2"] = [getattr(model, name).detach().cpu() for name in r2_names]
        return rotations_payload

    raw_r1 = rotate_runtime.get("R1")
    if raw_r1 is not None:
        rotations_payload["R1"] = raw_r1.detach().cpu()
    rotations_payload["R2"] = [
        tensor.detach().cpu()
        for tensor in (rotate_runtime.get("R2") or [])
    ]
    return rotations_payload
