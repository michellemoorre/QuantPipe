from __future__ import annotations

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.datasets import load_token_batches, resolve_text_encoder
from pipeline.quantization.qlip import (
    describe_qlip_quantization,
    resolve_activation_config,
    run_qlip_quantization,
)


def quantize_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    backend = config.get("backend")
    method = config.get("method")
    if backend != "qlip":
        raise ValueError(f"Unsupported quantize.backend: {backend}")

    model = context.state.get("model")
    tokenizer = context.state.get("tokenizer")
    processor = context.state.get("processor")
    if model is None or tokenizer is None:
        raise RuntimeError("quantize step requires model and tokenizer in runtime state.")

    quantization_mode = config.get("quantization_mode", "static")
    weights_only = bool(config.get("weights_only", False))
    data_cfg = config.get("data") or {}

    log.info(
        f"method: {backend}/{method}  |  "
        f"{describe_qlip_quantization(config)}"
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
            text_encoder=resolve_text_encoder(
                tokenizer=tokenizer,
                processor=processor,
                model_profile=context.state.get("model_profile"),
            ),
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
    step_meta = {
        "step_kind": "quantize",
        **qlip_meta,
        "artifacts_dir": str(qlip_dir),
    }
    context.write_json(artifacts.step_dir / "meta.json", step_meta)
    context.replace_runtime_namespace(
        "quantization",
        {
            "backend": backend,
            "method": method,
            "weights_only": weights_only,
            "meta": qlip_meta,
            "artifacts_dir": qlip_dir,
        },
        legacy_object_key="quantization",
    )
    artifacts.metrics["backend"] = backend
    artifacts.metrics["method"] = method
    artifacts.metrics["weights_only"] = weights_only


_resolve_activation_config = resolve_activation_config
