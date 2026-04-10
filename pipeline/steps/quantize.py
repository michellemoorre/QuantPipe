from __future__ import annotations

from typing import Any

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.datasets import load_token_batches
from pipeline.quantization.qlip import (
    describe_qlip_quantization,
    is_weights_only_config,
    resolve_activation_config,
    run_qlip_quantization,
    save_qlip_config,
)


def quantize_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    backend = config.get("backend")
    method = config.get("method")
    if backend != "qlip":
        raise ValueError(f"Unsupported quantize.backend: {backend}")

    model = context.state.get("model")
    tokenizer = context.state.get("tokenizer")
    if model is None or tokenizer is None:
        raise RuntimeError("quantize step requires model and tokenizer in runtime state.")

    weights_only = is_weights_only_config(config)
    quantization_mode = config.get("quantization_mode", "dynamic" if weights_only else "static")
    data_cfg = config.get("data") or {}

    log.info(
        f"method: {backend}/{method}  |  "
        f"{describe_qlip_quantization(config)}"
    )

    calibration_batches: list[dict[str, Any]] = []
    if weights_only:
        log.info("weight-only mode: skipping activation calibration")
    elif quantization_mode == "dynamic":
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
    quantized_model, quantization_manager, qlip_meta = run_qlip_quantization(
        model=model,
        config=config,
        calibration_batches=calibration_batches,
        device=context.state["device"],
    )
    context.state["model"] = quantized_model

    qlip_dir = artifacts.step_dir / "qlip"
    qlip_dir.mkdir(parents=True, exist_ok=True)
    state_path = qlip_dir / "state.pth"
    save_qlip_config(quantized_model, state_path)
    context.write_json(qlip_dir / "config.json", qlip_meta)
    step_meta = {
        "step_kind": "quantize",
        **qlip_meta,
        "artifacts_dir": str(qlip_dir),
        "state_path": str(state_path),
    }
    context.write_json(artifacts.step_dir / "meta.json", step_meta)
    context.replace_runtime_namespace(
        "quantization",
        {
            "backend": backend,
            "method": method,
            "weights_only": weights_only,
            "manager": quantization_manager,
            "meta": qlip_meta,
            "artifacts_dir": qlip_dir,
            "state_path": state_path,
        },
        legacy_object_key="quantization",
    )
    artifacts.metrics["weight_bits"] = float(config["weights"]["n_bit"])
    artifacts.metrics["activation_bits"] = (
        float(resolve_activation_config(config)["n_bit"])
        if not weights_only
        else 0.0
    )
    artifacts.metrics["excluded_layers"] = float(len(qlip_meta.get("except_layers") or []))
    artifacts.metrics["calibration_iterations"] = float(
        qlip_meta.get("calibration_iterations", 0)
    )


_resolve_activation_config = resolve_activation_config
