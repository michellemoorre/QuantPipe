from __future__ import annotations

from pathlib import Path

from pipeline.context import RunContext, StepArtifacts
from pipeline.quantization.materialize import materialize_quantized_model
from pipeline.transforms.rotations import materialize_spinquant


def materialize_step(context: RunContext, config: dict[str, object], artifacts: StepArtifacts) -> None:
    model = context.state.get("model")
    if model is None:
        raise RuntimeError("materialize step requires model in runtime state.")

    materialized_paths: list[str] = []
    transforms_namespace = context.runtime_namespace("transforms")
    spinquant_runtime = (
        transforms_namespace.get("spinquant_rotations")
        if isinstance(transforms_namespace, dict)
        else None
    )
    spinquant_meta_state = (
        transforms_namespace.get("spinquant_meta")
        if isinstance(transforms_namespace, dict)
        else None
    )

    spinquant_meta: dict[str, object]
    if (
        hasattr(model, "_sq_R1")
        or getattr(model, "_spinquant_trainable_r1_hooks", None) is not None
        or getattr(model, "_spinquant_residual_rotation_hooks", None) is not None
        or getattr(model, "_spinquant_down_proj_hadamard_hooks", None) is not None
    ):
        spinquant_dir = artifacts.step_dir / "spinquant"
        spinquant_dir.mkdir(parents=True, exist_ok=True)
        spinquant_rotation_path = spinquant_dir / "rotation.pt"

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
        elif isinstance(spinquant_runtime, dict):
            if spinquant_runtime.get("R1") is not None:
                rotations_payload["R1"] = spinquant_runtime["R1"].detach().cpu()
            rotations_payload["R2"] = [
                tensor.detach().cpu()
                for tensor in (spinquant_runtime.get("R2") or [])
            ]

        if rotations_payload["R1"] is not None:
            import torch

            torch.save(rotations_payload, spinquant_rotation_path)
            materialized_paths.append(str(spinquant_rotation_path))

        spinquant_meta = materialize_spinquant(
            model,
            rotations=spinquant_runtime if isinstance(spinquant_runtime, dict) else None,
            apply_r4=None,
        )
        spinquant_meta = {
            **({} if not isinstance(spinquant_meta_state, dict) else spinquant_meta_state),
            **spinquant_meta,
            "rotation_path": (
                str(spinquant_rotation_path)
                if rotations_payload["R1"] is not None
                else None
            ),
        }
        context.record_runtime_value(
            "transforms",
            "spinquant_runtime_r1_hooks",
            None,
            legacy_object_key="spinquant_runtime_r1_hooks",
        )
        context.record_runtime_value(
            "transforms",
            "down_proj_hadamard_hooks",
            None,
            legacy_object_key="down_proj_hadamard_hooks",
        )
        if rotations_payload["R1"] is not None:
            context.record_runtime_value(
                "transforms",
                "spinquant_rotations",
                {
                    "R1": rotations_payload["R1"],
                    "R2": list(rotations_payload["R2"]),
                    "path": spinquant_rotation_path,
                },
                legacy_object_key="spinquant_rotations",
            )
        context.record_runtime_value("transforms", "spinquant_meta", spinquant_meta)
    else:
        spinquant_meta = {"materialized": False}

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
        quant_meta_state = quantization_payload.get("meta") or {}
        if (
            bool(config.get("save_full_state", False))
            and isinstance(quant_meta_state, dict)
            and bool(quant_meta_state.get("post_quantize_weights_materialized", False))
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
        context.record_runtime_value("quantization", "manager", None)
    else:
        qlip_meta = {"quantization_manager_removed": False}

    meta = {
        "step_kind": "materialize",
        "materialized_paths": materialized_paths,
        "transforms": {
            "spinquant": spinquant_meta,
        },
        "quantization": qlip_meta,
        "config": dict(config),
    }
    context.write_json(artifacts.step_dir / "meta.json", meta)
    artifacts.metrics["materialized_artifacts"] = float(len(materialized_paths))
    artifacts.metrics["spinquant_materialized"] = float(bool(spinquant_meta.get("materialized")))
    artifacts.metrics["spinquant_parametrized_modules_removed"] = float(
        spinquant_meta.get("parametrized_modules_removed", 0)
    )
    artifacts.metrics["quantization_manager_removed"] = float(
        bool(qlip_meta.get("quantization_manager_removed"))
    )
