from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pipeline.logging as log
from pipeline.selectors import (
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


def run_qlip_quantization(
    model: Any,
    config: dict[str, Any],
    calibration_batches: list[dict[str, Any]],
    device: str,
) -> tuple[Any, Any, dict[str, Any]]:
    try:
        import torch
        from qlip_algorithms.quantization.post_training_quantization import (
            PostTrainingQuantization,
        )
    except ImportError as exc:
        try:
            PostTrainingQuantization = _load_ptq_class_without_package_init()
        except Exception as fallback_exc:
            raise RuntimeError(
                "QLIP dependencies are missing. Install `qlip.core` and `qlip.algorithms` "
                "from TheStage's package index before running quantize steps."
            ) from fallback_exc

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
    if weights_only:
        qlip_meta["weights_only_compat_mode"] = "WnA32_per_batch"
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
    setup_result = PostTrainingQuantization.setup_model(
        **shared_kwargs,
        modules_types=(torch.nn.Linear,),
        except_layers=except_layers,
    )
    model, quantization_manager = _unpack_ptq_setup_result(model, setup_result)
    PostTrainingQuantization.configure_model(model)

    if calibration_batches and quantization_mode != "dynamic":
        with torch.no_grad():
            for batch in log.progress(calibration_batches, "calibration", total=len(calibration_batches)):
                batch = {k: v.to(device) for k, v in batch.items()}
                model(**batch)

    qlip_meta["model_preflight"] = preflight_meta
    return model, quantization_manager, qlip_meta


def _unpack_ptq_setup_result(
    original_model: Any,
    setup_result: Any,
) -> tuple[Any, Any]:
    if not isinstance(setup_result, tuple):
        return setup_result, None

    if len(setup_result) >= 2:
        first, second = setup_result[0], setup_result[1]
        if _looks_like_quantization_manager(first):
            return second, first
        if second is not None and _looks_like_quantization_manager(second):
            return first, second

    if len(setup_result) >= 1 and _looks_like_quantization_manager(setup_result[0]):
        return original_model, setup_result[0]

    return setup_result[0], None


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


def _load_ptq_class_without_package_init() -> Any:
    module_path = _resolve_site_module_path(
        "qlip_algorithms/quantization/post_training_quantization.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_torsionquant_post_training_quantization",
        module_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec for {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)
    spec.loader.exec_module(module)
    return module.PostTrainingQuantization


def _resolve_site_module_path(relative_path: str) -> Path:
    for entry in sys.path:
        candidate = Path(entry) / relative_path
        if candidate.exists():
            return candidate
    raise ImportError(f"Could not locate {relative_path} on sys.path")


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
