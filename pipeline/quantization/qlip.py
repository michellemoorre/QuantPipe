from __future__ import annotations

from typing import Any

import pipeline.logging as log
from pipeline.selectors import (
    filter_named_modules,
    is_excluded_module_name,
    iter_named_linear_modules,
    resolve_excluded_module_names,
)


def describe_qlip_quantization(config: dict[str, Any]) -> str:
    if is_weights_only_config(config):
        return f"W{config['weights']['n_bit']}  |  weight-only"
    activations_cfg = resolve_activation_config(config)
    return (
        f"W{config['weights']['n_bit']}A{activations_cfg['n_bit']}  |  "
        f"mode: {config.get('quantization_mode', 'static')}"
    )


def requires_qlip_calibration(model: Any, config: dict[str, Any]) -> bool:
    if is_weights_only_config(config):
        return False
    quantization_mode = config.get("quantization_mode", "dynamic")
    if quantization_mode != "dynamic":
        return True

    rotate_meta = getattr(model, "_rotate_meta", None) or {}
    return bool(rotate_meta) and not rotate_meta.get("baseline_only")


def run_qlip_quantization(
    model: Any,
    config: dict[str, Any],
    calibration_batches: list[dict[str, Any]],
    device: str,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    try:
        from qlip_algorithms.quantization.post_training_quantization import (
            PostTrainingQuantization,
        )
    except ImportError as exc:
        raise RuntimeError(
            "QLIP dependencies are missing. Install `qlip.core` and `qlip.algorithms` "
            "from TheStage's package index before running quantize steps."
        ) from exc
    import torch

    method = config["method"]
    weights_cfg = config["weights"]
    weights_only = is_weights_only_config(config)
    activations_cfg = resolve_activation_config(config)
    quantization_mode = config.get("quantization_mode", "dynamic" if weights_only else "static")

    weights_scheme = {
        "type": weights_cfg["type"],
        "n_bit": int(weights_cfg["n_bit"]),
        "symmetric": bool(weights_cfg["symmetric"]),
    }
    activations_scheme = {
        "type": activations_cfg["type"],
        "n_bit": int(activations_cfg["n_bit"]),
        "symmetric": bool(activations_cfg["symmetric"]),
    }

    except_layers = resolve_excluded_linear_layer_names(model, config)

    observer_kwargs: dict[str, Any] = config.get("observer_kwargs") or {}
    data_cfg = config.get("data") or {}
    calibration_iterations = int(data_cfg["n_samples"]) if data_cfg.get("n_samples") else 0

    qlip_meta: dict[str, Any] = {
        "backend": "qlip",
        "method": method,
        "quantization_mode": quantization_mode,
        "weights_only": weights_only,
        "weights": {**weights_scheme, "granularity": weights_cfg["granularity"]},
        "activations": (
            None
            if weights_only
            else {**activations_scheme, "granularity": activations_cfg["granularity"]}
        ),
        "except_layers": except_layers,
    }
    if observer_kwargs:
        qlip_meta["observer_kwargs"] = observer_kwargs
    if calibration_iterations > 0:
        qlip_meta["calibration_iterations"] = calibration_iterations

    shared_kwargs: dict[str, Any] = dict(
        model=model,
        weights_scheme=weights_scheme,
        weights_granularity=weights_cfg["granularity"],
        activations_scheme=activations_scheme,
        activations_granularity=activations_cfg["granularity"],
        placement=config.get("placement", "input"),
        quantization_mode=quantization_mode,
        calibration_iterations=calibration_iterations,
        inplace=True,
    )
    if observer_kwargs:
        shared_kwargs["observer_kwargs"] = observer_kwargs

    if method != "ptq":
        raise ValueError(f"Unsupported qlip method: {method}")

    preflight_meta = prepare_model_for_quantization(model)
    materialize_parameters_for_qlip(model)
    module_groups = build_rotate_aware_ptq_groups(
        model=model,
        config=config,
        except_layers=except_layers,
        shared_kwargs=shared_kwargs,
    )
    if module_groups:
        quantization_manager = PostTrainingQuantization.setup_modules_groups(module_groups)
        PostTrainingQuantization.configure_model(model)
        param_groups = quantization_manager.make_param_groups(model)
        qlip_meta["module_groups"] = [
            {
                "name": group["name"],
                "count": len(group["modules"]),
                "activations_granularity": group["config"]["activations_granularity"],
            }
            for group in module_groups
        ]
    else:
        setup_result = PostTrainingQuantization.setup_model(
            **shared_kwargs,
            modules_types=(torch.nn.Linear,),
            except_layers=except_layers,
        )
        model, quantization_manager, param_groups = _unpack_ptq_setup_result(model, setup_result)
        PostTrainingQuantization.configure_model(model)

    if calibration_batches and quantization_mode != "dynamic":
        with torch.no_grad():
            for batch in log.progress(calibration_batches, "calibration", total=len(calibration_batches)):
                batch = {k: v.to(device) for k, v in batch.items()}
                model(**batch)

    qlip_meta["model_preflight"] = preflight_meta
    return model, quantization_manager, param_groups, qlip_meta


def _unpack_ptq_setup_result(
    original_model: Any,
    setup_result: Any,
) -> tuple[Any, Any, Any]:
    if not isinstance(setup_result, tuple):
        return setup_result, None, None

    if len(setup_result) >= 3:
        first, second, third = setup_result[0], setup_result[1], setup_result[2]
        if _looks_like_quantization_manager(first):
            return second, first, third
        if second is not None and _looks_like_quantization_manager(second):
            return first, second, third

    if len(setup_result) >= 2:
        first, second = setup_result[0], setup_result[1]
        if _looks_like_quantization_manager(first):
            return second, first, None
        if second is not None and _looks_like_quantization_manager(second):
            return first, second, None

    if len(setup_result) >= 1 and _looks_like_quantization_manager(setup_result[0]):
        param_groups = setup_result[1] if len(setup_result) >= 2 else None
        return original_model, setup_result[0], param_groups

    param_groups = setup_result[2] if len(setup_result) >= 3 else None
    return setup_result[0], None, param_groups


def _looks_like_quantization_manager(candidate: Any) -> bool:
    return candidate is not None and candidate.__class__.__name__ == "QuantizationManager"


def resolve_activation_config(config: dict[str, Any]) -> dict[str, Any]:
    if not is_weights_only_config(config):
        return dict(config["activations"])
    return {
        "type": "int",
        "n_bit": 32,
        "symmetric": True,
        "granularity": "per-batch",
    }


def is_weights_only_config(config: dict[str, Any]) -> bool:
    return config.get("activations") is None


_resolve_activation_config = resolve_activation_config


def save_qlip_config(
    model: Any,
    path: Any,
    *,
    use_full_state_dict: bool = False,
) -> None:
    try:
        from qlip.base import QlipConfig
    except ImportError as exc:
        raise RuntimeError("QLIP is required for saving quantization state.") from exc

    qlip_config = QlipConfig.from_model(model, use_full_state_dict=use_full_state_dict)
    qlip_config.save(path)


def materialize_parameters_for_qlip(model: Any) -> None:
    """Replace inference-mode Parameters with normal cloned Parameters."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("torch is required for QLIP parameter materialization.") from exc

    for module in model.modules():
        for name, param in list(module._parameters.items()):
            if param is None:
                continue
            module._parameters[name] = torch.nn.Parameter(
                param.detach().clone(),
                requires_grad=param.requires_grad,
            )


def prepare_model_for_quantization(model: Any) -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("torch is required for QLIP quantization preflight.") from exc

    preflight = {"detached_lm_head": False}
    if not getattr(model.config, "tie_word_embeddings", False):
        return preflight
    if not hasattr(model, "lm_head"):
        return preflight

    input_embeddings = model.get_input_embeddings()
    if input_embeddings is None or getattr(input_embeddings, "weight", None) is None:
        return preflight

    model.lm_head.weight = torch.nn.Parameter(input_embeddings.weight.detach().clone())
    model.config.tie_word_embeddings = False
    preflight["detached_lm_head"] = True
    return preflight


def resolve_excluded_linear_layer_names(model: Any, config: dict[str, Any]) -> list[str]:
    exclude = resolve_excluded_module_names(config, exclude_lm_head_default=False)
    if not exclude:
        return []
    return [
        name
        for name, _module in iter_named_linear_modules(model)
        if is_excluded_module_name(name, exclude)
    ]


def build_rotate_aware_ptq_groups(
    *,
    model: Any,
    config: dict[str, Any],
    except_layers: list[str],
    shared_kwargs: dict[str, Any],
) -> list[dict[str, Any]]:
    if is_weights_only_config(config):
        return []

    rotate_meta = getattr(model, "_rotate_meta", None) or {}
    if not rotate_meta or rotate_meta.get("baseline_only"):
        return []

    named_linears = filter_named_modules(
        iter_named_linear_modules(model),
        exclude=set(except_layers),
    )
    if not named_linears:
        return []

    head_dim = int(model.config.hidden_size) // int(model.config.num_attention_heads)
    base_cfg = _make_ptq_group_config(shared_kwargs)

    o_proj_modules = [module for name, module in named_linears if name.endswith("self_attn.o_proj")]
    down_proj_modules = [module for name, module in named_linears if name.endswith("mlp.down_proj")]
    generic_modules = [
        module
        for name, module in named_linears
        if not name.endswith("self_attn.o_proj") and not name.endswith("mlp.down_proj")
    ]

    groups: list[dict[str, Any]] = []
    if generic_modules:
        groups.append(
            {
                "name": "default",
                "modules": generic_modules,
                "config": dict(base_cfg),
            }
        )

    if o_proj_modules:
        groups.append(
            {
                "name": "o_proj",
                "modules": o_proj_modules,
                "config": _make_o_proj_group_config(base_cfg, head_dim=head_dim),
            }
        )

    down_proj_granularity = _resolve_down_proj_activations_granularity(
        model,
        base_cfg["activations_granularity"],
    )
    if down_proj_modules:
        groups.append(
            {
                "name": "down_proj",
                "modules": down_proj_modules,
                "config": {
                    **base_cfg,
                    "activations_granularity": down_proj_granularity,
                },
            }
        )

    if len(groups) <= 1:
        return []
    return groups


def _make_ptq_group_config(shared_kwargs: dict[str, Any]) -> dict[str, Any]:
    group_keys = (
        "weights_scheme",
        "weights_granularity",
        "activations_scheme",
        "activations_granularity",
        "placement",
        "quantization_mode",
        "observer_kwargs",
        "calibration_iterations",
    )
    return {
        key: value
        for key, value in shared_kwargs.items()
        if key in group_keys
    }


def _make_o_proj_group_config(base_cfg: dict[str, Any], *, head_dim: int) -> dict[str, Any]:
    group_cfg = {
        **base_cfg,
        "activations_granularity": {"type": "block", "block_size": head_dim},
    }
    if group_cfg.get("quantization_mode") == "dynamic":
        group_cfg["quantization_mode"] = "static"
    return group_cfg


def _resolve_down_proj_activations_granularity(
    model: Any,
    granularity: Any,
) -> Any:
    if not isinstance(granularity, dict) or granularity.get("type") != "block":
        return granularity

    block_size = int(granularity["block_size"])
    if block_size <= 0:
        return granularity

    hidden_size = int(model.config.hidden_size)
    intermediate_size = int(model.config.intermediate_size)
    if intermediate_size % block_size == 0:
        return granularity

    group_num = hidden_size // block_size
    if group_num * block_size != hidden_size:
        raise ValueError(f"Invalid activation block size for model hidden size: {block_size}")

    derived_block_size = intermediate_size // group_num
    if derived_block_size * group_num != intermediate_size:
        raise ValueError(
            f"Invalid derived down_proj activation block size for model: {block_size}"
        )
    return {"type": "block", "block_size": derived_block_size}
