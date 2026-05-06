from __future__ import annotations

from pathlib import Path
from typing import Any

from pipeline.context import RunContext, StepArtifacts
from pipeline.sparsity.magnitude import materialize_runtime_magnitude
from pipeline.quantization.materialize import materialize_quantized_model
from pipeline.transforms.rotations import materialize_rotate_runtime


def materialize_step(context: RunContext, config: dict[str, object], artifacts: StepArtifacts) -> None:
    model = context.state.get("model")
    if model is None:
        raise RuntimeError("materialize step requires model in runtime state.")

    materialized_paths: list[str] = []
    transforms_namespace = context.runtime_namespace("transforms")
    rotate_runtime = transforms_namespace.get("rotate") if isinstance(transforms_namespace, dict) else None

    rotate_meta: dict[str, Any]
    if isinstance(rotate_runtime, dict) and _rotate_requires_materialization(rotate_runtime):
        rotate_result = materialize_rotate_runtime(
            model,
            rotate_runtime,
            artifacts.step_dir / "rotate",
        )
        rotate_meta = rotate_result["meta"]
        materialized_paths.extend(rotate_result["materialized_paths"])
        context.record_runtime_value(
            "transforms",
            "rotate",
            rotate_result["runtime_update"],
        )
    else:
        rotate_meta = {"materialized": False}

    sparsity_namespace = context.runtime_namespace("sparsity")
    sparsity_payload = (
        {}
        if not isinstance(sparsity_namespace, dict)
        else dict(sparsity_namespace)
    )
    pending_runtime_sparsity = (
        sparsity_payload.get("mode") == "runtime"
        and not bool(sparsity_payload.get("materialized", False))
    )

    quantization_namespace = context.runtime_namespace("quantization")
    quantization_payload = (
        {}
        if not isinstance(quantization_namespace, dict)
        else dict(quantization_namespace)
    )
    qlip_dir: Path | None = None

    if quantization_payload.get("backend") == "qlip":
        if quantization_payload.get("method") == "awq":
            raise RuntimeError(
                "materialize is not supported for AWQ yet; keep AWQ equalization and "
                "quantization managers live for eval until scale fusion is wired."
            )
        if (
            bool(config.get("save_full_state", False))
            and bool(quantization_payload.get("post_quantize_weights_materialized", False))
        ):
            raise RuntimeError(
                "materialize.save_full_state is unsupported after a post-quantize weight rewrite such as OBR."
            )
        if bool(config.get("save_full_state", False)) and pending_runtime_sparsity:
            raise RuntimeError(
                "materialize.save_full_state is unsupported while runtime sparsity still needs to be baked into weights."
            )

        qlip_dir = artifacts.step_dir / "qlip"
        qlip_dir.mkdir(parents=True, exist_ok=True)
        qlip_meta = materialize_quantized_model(
            model,
            quantization_payload,
            qlip_dir,
            save_full_state=bool(config.get("save_full_state", False)),
            save_model_state=(
                bool(config.get("save_model_state", False))
                and not pending_runtime_sparsity
            ),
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

    if pending_runtime_sparsity:
        sparsity_result = materialize_runtime_magnitude(sparsity_payload)
        sparsity_meta = sparsity_result["meta"]
        context.replace_runtime_namespace(
            "sparsity",
            sparsity_result["runtime_update"],
        )
    else:
        sparsity_meta = {"materialized": bool(sparsity_payload.get("materialized", False))}

    if bool(config.get("save_model_state", False)) and pending_runtime_sparsity:
        import torch

        model_state_path = (
            (qlip_dir / "model_state_dict.pt")
            if qlip_dir is not None
            else (artifacts.step_dir / "model_state_dict.pt")
        )
        torch.save(model.state_dict(), model_state_path)
        materialized_paths.append(str(model_state_path))
        if qlip_dir is not None:
            qlip_meta["model_state_path"] = str(model_state_path)
            context.record_runtime_value(
                "quantization",
                "model_state_path",
                str(model_state_path),
            )

    meta = {
        "step_kind": "materialize",
        "materialized_paths": materialized_paths,
        "transforms": {
            "rotate": rotate_meta,
        },
        "sparsity": sparsity_meta,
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
    artifacts.metrics["sparsity_materialized"] = float(bool(sparsity_meta.get("materialized")))


def _rotate_requires_materialization(rotate_runtime: dict[str, Any]) -> bool:
    if bool(rotate_runtime.get("materialized", False)):
        return False
    return bool(
        rotate_runtime.get("trainable")
        or rotate_runtime.get("hooks_active")
        or rotate_runtime.get("R1") is not None
        or rotate_runtime.get("path") is not None
    )
