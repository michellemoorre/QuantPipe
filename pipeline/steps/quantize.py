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

    data_cfg = config["data"]
    log.info(f"method: {backend}/{method}  |  W{config['weights']['bits']}A{config['activations']['bits']}  |  calib: {data_cfg['n_samples']}×{data_cfg['seq_len']}")
    log.info("loading calibration data ...")
    calibration_batches, snapshot = load_token_batches(
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        seed=context.seed,
    )
    context.write_json(artifacts.step_dir / "data_snapshot.json", snapshot)

    log.info("running quantization ...")
    quantized_model, qlip_meta = _run_qlip_quantization(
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


def _run_qlip_quantization(
    model: Any,
    config: dict[str, Any],
    calibration_batches: list[dict[str, Any]],
    device: str,
) -> tuple[Any, dict[str, Any]]:
    try:
        import torch
        from qlip_algorithms.quantization import PostTrainingQuantization, SmoothQuant
    except ImportError as exc:
        raise RuntimeError(
            "QLIP dependencies are missing. Install `qlip.core` and `qlip.algorithms` "
            "from TheStage's package index before running quantize steps."
        ) from exc

    method = config["method"]
    weights_cfg = config["weights"]
    activations_cfg = config["activations"]

    weights_scheme = {
        "type": "int",
        "n_bit": int(weights_cfg["bits"]),
        "symmetric": bool(weights_cfg["symmetric"]),
    }
    activations_scheme = {
        "type": "uint" if not activations_cfg["symmetric"] else "int",
        "n_bit": int(activations_cfg["bits"]),
        "symmetric": bool(activations_cfg["symmetric"]),
    }
    calibration_iterations = int(config["data"]["n_samples"])

    qlip_meta = {
        "backend": "qlip",
        "method": method,
        "weights_scheme": weights_scheme,
        "weights_granularity": weights_cfg["granularity"],
        "activations_scheme": activations_scheme,
        "activations_granularity": activations_cfg["granularity"],
        "calibration_iterations": calibration_iterations,
    }

    shared_kwargs: dict[str, Any] = dict(
        model=model,
        weights_scheme=weights_scheme,
        weights_granularity=weights_cfg["granularity"],
        activations_scheme=activations_scheme,
        activations_granularity=activations_cfg["granularity"],
        calibration_iterations=calibration_iterations,
        inplace=True,
    )

    if method == "ptq":
        model, _handle, _param_groups = PostTrainingQuantization.setup_model(
            **shared_kwargs,
            modules_types=(torch.nn.Linear,),
        )
        PostTrainingQuantization.configure_model(model)

    elif method == "smoothquant":
        block_type = config.get("transformer_block_type", "LlamaDecoderLayer")
        model, _managers = SmoothQuant.setup_model(
            **shared_kwargs,
            transformer_block_type=block_type,
            alpha=float(config.get("alpha", 0.8)),
        )
        SmoothQuant.configure_equalization(model)

    else:
        raise ValueError(f"Unsupported qlip method: {method}")

    with torch.no_grad():
        for batch in log.progress(calibration_batches, "calibration", total=len(calibration_batches)):
            batch = {k: v.to(device) for k, v in batch.items()}
            model(**batch)

    if method == "smoothquant":
        SmoothQuant.configure_quantization(model)
        with torch.no_grad():
            for batch in log.progress(calibration_batches, "calibration (phase 2)", total=len(calibration_batches)):
                batch = {k: v.to(device) for k, v in batch.items()}
                model(**batch)

    return model, qlip_meta
