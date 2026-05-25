from __future__ import annotations

from pathlib import Path
from typing import Any

from pipeline.context import RunContext, StepArtifacts
from pipeline.quantization.packed_checkpoint import (
    HYBRID_CHECKPOINT_FORMAT,
    load_hybrid_checkpoint,
    make_hybrid_checkpoint_payload,
    packed_module_state_key,
    save_hybrid_checkpoint,
)
from pipeline.sparsity.magnitude import materialize_runtime_magnitude
from pipeline.quantization.materialize import materialize_quantized_model
from pipeline.transforms.rotations import materialize_rotate_runtime


_DEFAULT_HYBRID_TEXT_CORE_EXCLUDE_PREFIXES = (
    "model.audio_tower.",
    "model.vision_tower.",
    "model.embed_audio.",
    "model.embed_vision.",
)


def materialize_step(context: RunContext, config: dict[str, object], artifacts: StepArtifacts) -> None:
    model = context.state.get("model")
    if model is None:
        raise RuntimeError("materialize step requires model in runtime state.")

    adapter_state_meta = _apply_adapter_state_checkpoint(
        context,
        model=model,
        config=config,
    )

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

    if bool(config.get("save_model_state", False)) and not qlip_meta.get("model_state_path"):
        import torch

        model_state_path = (
            (qlip_dir / "model_state_dict.pt")
            if qlip_dir is not None
            else (artifacts.step_dir / "model_state_dict.pt")
        )
        torch.save(model.state_dict(), model_state_path)
        materialized_paths.append(str(model_state_path))
        qlip_meta["model_state_path"] = str(model_state_path)
        if qlip_dir is not None:
            context.record_runtime_value(
                "quantization",
                "model_state_path",
                str(model_state_path),
            )

    hybrid_meta = {"saved": False}
    if bool(config.get("save_packed_checkpoint", config.get("save_hybrid_checkpoint", False))):
        hybrid_meta = _save_hybrid_checkpoint_package(
            context,
            model=model,
            config=config,
            output_dir=artifacts.step_dir / "hybrid_checkpoint",
            exclude_tied_lm_head=bool(config.get("exclude_tied_lm_head", True)),
        )
        materialized_paths.append(hybrid_meta["path"])

    meta = {
        "step_kind": "materialize",
        "materialized_paths": materialized_paths,
        "transforms": {
            "rotate": rotate_meta,
        },
        "sparsity": sparsity_meta,
        "quantization": qlip_meta,
        "adapter_state": adapter_state_meta,
        "hybrid_checkpoint": hybrid_meta,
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
    artifacts.metrics["hybrid_checkpoint_saved"] = float(bool(hybrid_meta.get("saved")))
    artifacts.metrics["adapter_state_applied"] = float(bool(adapter_state_meta.get("applied")))


def _rotate_requires_materialization(rotate_runtime: dict[str, Any]) -> bool:
    if bool(rotate_runtime.get("materialized", False)):
        return False
    return bool(
        rotate_runtime.get("trainable")
        or rotate_runtime.get("hooks_active")
        or rotate_runtime.get("R1") is not None
        or rotate_runtime.get("path") is not None
    )


def _apply_adapter_state_checkpoint(
    context: RunContext,
    *,
    model: Any,
    config: dict[str, Any],
) -> dict[str, Any]:
    path_value = config.get("adapter_state_path", config.get("adapter_checkpoint_path"))
    if not path_value:
        return {
            "applied": False,
            "path": None,
            "loaded_key_count": 0,
            "missing_key_count": 0,
            "unexpected_key_count": 0,
            "missing_keys_sample": [],
            "unexpected_keys_sample": [],
        }

    import torch

    path = Path(str(path_value))
    if not path.exists():
        raise FileNotFoundError(f"materialize adapter_state_path does not exist: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(key, str) for key in state):
        raise ValueError(f"materialize adapter_state_path must contain a tensor state dict: {path}")

    strict = bool(config.get("adapter_state_strict", config.get("adapter_checkpoint_strict", True)))
    target_params = {
        name: param
        for name, param in _materialize_checkpoint_named_params(context, model)
    }
    loaded: list[str] = []
    unexpected: list[str] = []
    for name, value in state.items():
        if name not in target_params:
            unexpected.append(name)
            continue
        if not torch.is_tensor(value):
            raise ValueError(f"Adapter checkpoint entry {name!r} is not a tensor.")
        param = target_params[name]
        if tuple(param.shape) != tuple(value.shape):
            raise ValueError(
                f"Adapter checkpoint entry {name!r} shape mismatch: "
                f"{tuple(value.shape)} vs {tuple(param.shape)}."
            )
        with torch.no_grad():
            param.copy_(value.to(device=param.device, dtype=param.dtype))
        loaded.append(name)

    missing = [name for name in target_params if name in state and name not in loaded]
    if strict and unexpected:
        raise RuntimeError(
            "materialize adapter checkpoint has unexpected keys: "
            + ", ".join(unexpected[:20])
        )
    if strict and missing:
        raise RuntimeError(
            "materialize adapter checkpoint has missing target keys: "
            + ", ".join(missing[:20])
        )

    return {
        "applied": True,
        "path": str(path),
        "loaded_key_count": len(loaded),
        "missing_key_count": len(missing),
        "unexpected_key_count": len(unexpected),
        "loaded_keys_sample": loaded[:20],
        "missing_keys_sample": missing[:20],
        "unexpected_keys_sample": unexpected[:20],
    }


def _materialize_checkpoint_named_params(
    context: RunContext,
    model: Any,
) -> list[tuple[str, Any]]:
    result = list(model.named_parameters())
    seen = {id(param) for _, param in result}
    for name, param in _materialize_manager_checkpoint_named_params(context):
        if id(param) in seen:
            continue
        seen.add(id(param))
        result.append((name, param))
    return result


def _materialize_manager_checkpoint_named_params(context: RunContext) -> list[tuple[str, Any]]:
    named: list[tuple[str, Any]] = []
    for namespace in ("packed_scale_training", "trainable_packed_scales", "quantization"):
        namespace_state = context.runtime_namespace(namespace)
        raw_groups = namespace_state.get("param_groups") or []
        if not isinstance(raw_groups, list):
            continue
        for group_index, group in enumerate(raw_groups):
            if not isinstance(group, dict):
                continue
            group_name = str(group.get("name") or group.get("namespace") or f"group_{group_index}")
            raw_names = group.get("param_names") or group.get("names") or []
            names = [str(name) for name in raw_names] if isinstance(raw_names, (list, tuple)) else []
            for param_index, param in enumerate(group.get("params") or []):
                if not hasattr(param, "data"):
                    continue
                name = names[param_index] if param_index < len(names) else f"{group_name}.param_{param_index}"
                named.append((f"manager.{group_name}.{name}", param))
    return named


def _save_hybrid_checkpoint_package(
    context: RunContext,
    *,
    model: Any,
    config: dict[str, Any],
    output_dir: Path,
    exclude_tied_lm_head: bool,
) -> dict[str, Any]:
    import torch

    quantization_namespace = context.runtime_namespace("quantization")
    packed_path = quantization_namespace.get("packed_quant_checkpoint_path")
    base_hybrid_payload: dict[str, Any] | None = None
    if packed_path:
        packed_payload = torch.load(Path(str(packed_path)), map_location="cpu", weights_only=False)
        if not isinstance(packed_payload, dict) or "modules" not in packed_payload:
            raise ValueError(f"Invalid packed quant checkpoint payload: {packed_path}")
        quantized_modules = dict(packed_payload["modules"])
    else:
        base_hybrid_payload = _load_base_hybrid_payload_for_materialize(context)
        if base_hybrid_payload is None:
            raise RuntimeError(
                "materialize.save_packed_checkpoint requires a previous quantize step with "
                "gptq.save_packed_checkpoint=true, or a loaded hybrid GGUF/PT checkpoint."
            )
        quantized_modules = dict(base_hybrid_payload.get("quantized_modules") or {})
        packed_path = base_hybrid_payload.get("metadata", {}).get("packed_quant_checkpoint_path")
    if not quantized_modules:
        raise RuntimeError(
            "materialize.save_packed_checkpoint could not find any packed quantized modules."
        )
    _apply_quantized_module_runtime_overrides(context, quantized_modules)
    runtime_excluded_dense_keys = _collect_runtime_excluded_dense_state_keys(context)

    ple_payloads: dict[str, Any] = dict((base_hybrid_payload or {}).get("ple_payloads") or {})
    ple_targets: set[str] = set()
    for entry in ple_payloads.values():
        if isinstance(entry, dict) and entry.get("target"):
            ple_targets.add(str(entry["target"]))
    ple_namespace = context.runtime_namespace("ple_aqlm_coding")
    for step_name, entry in list(ple_namespace.items()):
        if not isinstance(entry, dict):
            continue
        payload_path = entry.get("payload_path")
        target = entry.get("target")
        if not payload_path or not target:
            continue
        ple_payloads[str(step_name)] = {
            "target": str(target),
            "payload": torch.load(Path(str(payload_path)), map_location="cpu", weights_only=False),
        }
        ple_targets.add(str(target))

    exclude_state_keys = {
        packed_module_state_key(name)
        for name in quantized_modules
    }
    exclude_state_keys.update(runtime_excluded_dense_keys)
    exclude_state_keys.update(str(key) for key in config.get("exclude_dense_state_keys") or [])
    exclude_default_text_core_state = bool(config.get("exclude_default_text_core_state", True))
    if bool(config.get("include_multimodal_state", False)):
        exclude_default_text_core_state = False
    explicit_exclude_state_prefixes = tuple(
        str(prefix) for prefix in config.get("exclude_dense_state_prefixes") or []
    )
    exclude_state_prefixes = tuple(
        dict.fromkeys(
            (
                *(
                    _DEFAULT_HYBRID_TEXT_CORE_EXCLUDE_PREFIXES
                    if exclude_default_text_core_state
                    else ()
                ),
                *explicit_exclude_state_prefixes,
            )
        )
    )
    if exclude_state_prefixes:
        for key in model.state_dict().keys():
            if key.startswith(exclude_state_prefixes):
                exclude_state_keys.add(key)
    if exclude_tied_lm_head and _lm_head_is_tied_to_input_embeddings(model):
        exclude_state_keys.add("lm_head.weight")
    state_dict_keys = tuple(model.state_dict().keys())
    for target in ple_targets:
        exclude_state_keys.add(f"{target}.weight")
        target_prefix = f"{target}."
        for key in state_dict_keys:
            if key.startswith(target_prefix):
                exclude_state_keys.add(key)

    payload = make_hybrid_checkpoint_payload(
        model=model,
        model_id=context.state.get("model_id"),
        quantized_modules=quantized_modules,
        ple_payloads=ple_payloads,
        exclude_state_keys=exclude_state_keys,
        metadata={
            "source_run": context.run_name,
            "packed_quant_checkpoint_path": str(packed_path) if packed_path else None,
            "exclude_tied_lm_head": exclude_tied_lm_head,
            "exclude_default_text_core_state": exclude_default_text_core_state,
            "exclude_dense_state_prefixes": list(exclude_state_prefixes),
        },
    )
    checkpoint_format = str(
        config.get(
            "packed_checkpoint_format",
            config.get("hybrid_checkpoint_format", "gguf"),
        )
    ).lower()
    if checkpoint_format not in {"gguf", "pt", "torch"}:
        raise ValueError(
            "materialize.packed_checkpoint_format must be one of gguf, pt, or torch, "
            f"got {checkpoint_format!r}."
        )
    output_name = "hybrid_checkpoint.gguf" if checkpoint_format == "gguf" else "hybrid_checkpoint.pt"
    output_path = output_dir / output_name
    save_hybrid_checkpoint(output_path, payload)
    context.record_runtime_value(
        "quantization",
        "hybrid_checkpoint_path",
        str(output_path),
    )
    return {
        "saved": True,
        "path": str(output_path),
        "format": payload["format"],
        "quantized_module_count": len(quantized_modules),
        "ple_payload_count": len(ple_payloads),
        "dense_state_tensors": len(payload["dense_state_dict"]),
        "excluded_dense_state_keys": sorted(exclude_state_keys),
    }


def _load_base_hybrid_payload_for_materialize(context: RunContext) -> dict[str, Any] | None:
    quantization_namespace = context.runtime_namespace("quantization")
    hybrid_path = quantization_namespace.get("hybrid_checkpoint_path")
    checkpoint_meta = context.state.get("model_checkpoint") or {}
    checkpoint_path = hybrid_path or checkpoint_meta.get("path") or checkpoint_meta.get("resolved_path")
    if not checkpoint_path:
        return None
    path = Path(str(checkpoint_path))
    if not path.exists():
        return None
    try:
        payload = load_hybrid_checkpoint(path)
    except Exception:
        return None
    if not isinstance(payload, dict) or payload.get("format") != HYBRID_CHECKPOINT_FORMAT:
        return None
    return payload


def _apply_quantized_module_runtime_overrides(
    context: RunContext,
    quantized_modules: dict[str, Any],
) -> None:
    for namespace in ("packed_scale_training", "trainable_packed_scales"):
        namespace_state = context.runtime_namespace(namespace)
        drop_modules = namespace_state.get("drop_quantized_modules") or []
        for module_name in drop_modules:
            quantized_modules.pop(str(module_name), None)
        overrides = namespace_state.get("payload_overrides") or {}
        if not isinstance(overrides, dict):
            raise TypeError(f"Runtime namespace {namespace!r} payload_overrides must be a mapping.")
        for module_name, override in overrides.items():
            if callable(override):
                payload = override()
            elif hasattr(override, "to_packed_payload"):
                payload = override.to_packed_payload()
            else:
                payload = override
            if not isinstance(payload, dict):
                raise TypeError(
                    f"Runtime namespace {namespace!r} override for {module_name!r} "
                    "did not return a packed payload mapping."
                )
            quantized_modules[str(module_name)] = payload


def _collect_runtime_excluded_dense_state_keys(context: RunContext) -> set[str]:
    excluded: set[str] = set()
    for namespace in ("packed_scale_training", "trainable_packed_scales"):
        namespace_state = context.runtime_namespace(namespace)
        for key in namespace_state.get("exclude_dense_state_keys") or []:
            excluded.add(str(key))
    return excluded


def _lm_head_is_tied_to_input_embeddings(model: Any) -> bool:
    input_embeddings = None
    get_input_embeddings = getattr(model, "get_input_embeddings", None)
    if callable(get_input_embeddings):
        input_embeddings = get_input_embeddings()
    if input_embeddings is None:
        try:
            from pipeline.selectors import get_named_module

            input_embeddings = get_named_module(model, "model.language_model.embed_tokens")
        except Exception:
            input_embeddings = None
    lm_head = getattr(model, "lm_head", None)
    if input_embeddings is None or lm_head is None:
        return False
    input_weight = getattr(input_embeddings, "weight", None)
    lm_head_weight = getattr(lm_head, "weight", None)
    if input_weight is None or lm_head_weight is None:
        return False
    return input_weight is lm_head_weight or input_weight.data_ptr() == lm_head_weight.data_ptr()
