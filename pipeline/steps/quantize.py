from __future__ import annotations

from typing import Any

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.datasets import load_token_batches


def quantize_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    backend = config.get("backend")
    method = config.get("method")
    if backend != "qlip":
        raise ValueError(f"Unsupported quantize.backend: {backend}")

    model = context.state.get("model")
    tokenizer = context.state.get("tokenizer")
    if model is None or tokenizer is None:
        raise RuntimeError("quantize step requires model and tokenizer in runtime state.")

    quantization_mode = config.get("quantization_mode", "static")
    data_cfg = config.get("data") or {}

    log.info(
        f"method: {backend}/{method}  |  "
        f"W{config['weights']['n_bit']}A{config['activations']['n_bit']}  |  "
        f"mode: {quantization_mode}"
    )

    calibration_batches: list[dict[str, Any]] = []
    if quantization_mode == "dynamic":
        log.info("dynamic mode: skipping calibration (activation scales computed per-token at inference)")
    else:
        log.info(f"loading calibration data ... ({data_cfg.get('n_samples')}×{data_cfg.get('seq_len')})")
        calibration_batches, snapshot = load_token_batches(
            data_cfg=data_cfg,
            tokenizer=tokenizer,
            seed=context.seed,
        )
        context.write_json(artifacts.step_dir / "data_snapshot.json", snapshot)

    log.info("running quantization ...")
    quantized_model, qlip_meta = run_qlip_quantization(
        model=model,
        config=config,
        calibration_batches=calibration_batches,
        device=context.state["device"],
    )
    context.state["model"] = quantized_model

    qlip_dir = artifacts.step_dir / "qlip"
    qlip_dir.mkdir(parents=True, exist_ok=True)
    context.write_json(qlip_dir / "config.json", qlip_meta)
    artifacts.metrics["backend"] = backend
    artifacts.metrics["method"] = method


def run_qlip_quantization(
    model: Any,
    config: dict[str, Any],
    calibration_batches: list[dict[str, Any]],
    device: str,
) -> tuple[Any, dict[str, Any]]:
    try:
        import torch
        from qlip_algorithms.quantization import PostTrainingQuantization
    except ImportError as exc:
        raise RuntimeError(
            "QLIP dependencies are missing. Install `qlip.core` and `qlip.algorithms` "
            "from TheStage's package index before running quantize steps."
        ) from exc

    method = config["method"]
    weights_cfg = config["weights"]
    activations_cfg = config["activations"]
    quantization_mode = config.get("quantization_mode", "static")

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

    except_layers: list[str] = []
    if config.get("exclude_lm_head", False):
        except_layers.append("lm_head")

    observer_kwargs: dict[str, Any] = config.get("observer_kwargs") or {}
    data_cfg = config.get("data") or {}
    calibration_iterations = int(data_cfg["n_samples"]) if data_cfg.get("n_samples") else 0

    qlip_meta: dict[str, Any] = {
        "backend": "qlip",
        "method": method,
        "quantization_mode": quantization_mode,
        "weights": {**weights_scheme, "granularity": weights_cfg["granularity"]},
        "activations": {**activations_scheme, "granularity": activations_cfg["granularity"]},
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
        quantization_mode=quantization_mode,
        calibration_iterations=calibration_iterations,
        inplace=True,
    )
    if observer_kwargs:
        shared_kwargs["observer_kwargs"] = observer_kwargs

    if method != "ptq":
        raise ValueError(f"Unsupported qlip method: {method}")

    _materialize_parameters_for_qlip(model)
    model, _handle, _param_groups = PostTrainingQuantization.setup_model(
        **shared_kwargs,
        modules_types=(torch.nn.Linear,),
        except_layers=except_layers,
    )
    PostTrainingQuantization.configure_model(model)

    if calibration_batches and quantization_mode != "dynamic":
        with torch.no_grad():
            for batch in log.progress(calibration_batches, "calibration", total=len(calibration_batches)):
                batch = {k: v.to(device) for k, v in batch.items()}
                model(**batch)

    return model, qlip_meta


def _materialize_parameters_for_qlip(model: Any) -> None:
    """Replace inference-mode Parameters with normal cloned Parameters.

    SpinQuant baked prepare runs under inference_mode and mutates weights in-place.
    QLIP later registers parametrizations that require autograd-saveable tensors.
    """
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
