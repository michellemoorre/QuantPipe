from __future__ import annotations

from typing import Any

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.datasets import load_token_batches
from pipeline.quantization.qlip import (
    describe_qlip_quantization,
    is_weights_only_config,
    requires_qlip_calibration,
    resolve_activation_config,
    run_qlip_quantization,
    save_qlip_config,
)
from pipeline.quantization.llama_k import (
    describe_llama_k_quantization,
    run_llama_k_quantization,
)
from pipeline.quantization.gptq import (
    describe_gptq_quantization,
    run_gptq_quantization,
)
from pipeline.quantization.packed_checkpoint import compact_packed_quant_checkpoint_payload
from pipeline.quantization.spinquant_ptq import (
    describe_spinquant_ptq,
    run_spinquant_ptq,
)
from pipeline.transforms.spinquant_runtime import get_optimization_runtime


def quantize_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    backend = config.get("backend")
    method = config.get("method")
    if backend not in {"qlip", "spinquant", "torch"}:
        raise ValueError(f"Unsupported quantize.backend: {backend}")

    model = context.state.get("model")
    tokenizer = context.state.get("tokenizer")
    if model is None or tokenizer is None:
        raise RuntimeError("quantize step requires model and tokenizer in runtime state.")

    weights_only = is_weights_only_config(config)
    quantization_mode = config.get(
        "quantization_mode",
        (
            "static"
            if backend == "qlip" and method == "awq"
            else ("dynamic" if weights_only else "static")
        ),
    )
    data_cfg = config.get("data") or {}

    _activate_pre_quant_runtime_if_needed(context)

    if backend == "qlip":
        log.info(
            f"method: {backend}/{method}  |  "
            f"{describe_qlip_quantization(config)}"
        )
    elif backend == "torch" and method == "llama_k":
        log.info(
            f"method: {backend}/{method}  |  "
            f"{describe_llama_k_quantization(config)}"
        )
    elif backend == "torch" and method == "gptq":
        log.info(
            f"method: {backend}/{method}  |  "
            f"{describe_gptq_quantization(config)}"
        )
    else:
        log.info(
            f"method: {backend}/{method}  |  "
            f"{describe_spinquant_ptq(config)}"
        )

    calibration_batches: list[dict[str, Any]] = []
    llama_k_cfg = config.get("imatrix") or {}
    llama_k_preconditioner_cfg = config.get("preconditioner") or {}
    llama_k_uses_imatrix = bool(llama_k_cfg.get("enabled", True))
    llama_k_uses_awq_preconditioner = (
        backend == "torch"
        and method == "llama_k"
        and str(llama_k_preconditioner_cfg.get("method") or "").lower() == "awq"
        and bool(llama_k_preconditioner_cfg.get("enabled", True))
    )

    if backend == "spinquant":
        log.info("spinquant ptq: calibration data is not used by this backend")
    elif backend == "torch" and method == "gptq":
        log.info(
            "loading GPTQ calibration data ... "
            f"({data_cfg.get('n_samples')}×{data_cfg.get('seq_len')})"
        )
        calibration_batches, snapshot = load_token_batches(
            data_cfg=data_cfg,
            tokenizer=tokenizer,
            seed=context.seed,
            processor=context.state.get("processor"),
        )
        context.write_json(artifacts.step_dir / "data_snapshot.json", snapshot)
    elif backend == "torch" and method == "llama_k" and (llama_k_uses_imatrix or llama_k_uses_awq_preconditioner):
        log.info(
            "loading llama_k calibration data ... "
            f"({data_cfg.get('n_samples')}×{data_cfg.get('seq_len')})"
        )
        calibration_batches, snapshot = load_token_batches(
            data_cfg=data_cfg,
            tokenizer=tokenizer,
            seed=context.seed,
            processor=context.state.get("processor"),
        )
        context.write_json(artifacts.step_dir / "data_snapshot.json", snapshot)
    elif backend == "torch" and method == "llama_k":
        log.info("llama_k imatrix disabled: skipping calibration data")
    elif backend == "qlip" and method == "awq":
        log.info(
            "loading AWQ calibration data ... "
            f"({data_cfg.get('n_samples')}×{data_cfg.get('seq_len')})"
        )
        calibration_batches, snapshot = load_token_batches(
            data_cfg=data_cfg,
            tokenizer=tokenizer,
            seed=context.seed,
            processor=context.state.get("processor"),
        )
        context.write_json(artifacts.step_dir / "data_snapshot.json", snapshot)
    elif weights_only:
        log.info("weight-only mode: skipping activation calibration")
    elif quantization_mode == "dynamic" and not requires_qlip_calibration(model, config):
        log.info("dynamic mode: skipping calibration (activation scales computed per-token at inference)")
    else:
        log.info(f"loading calibration data ... ({data_cfg.get('n_samples')}×{data_cfg.get('seq_len')})")
        calibration_batches, snapshot = load_token_batches(
            data_cfg=data_cfg,
            tokenizer=tokenizer,
            seed=context.seed,
            processor=context.state.get("processor"),
        )
        context.write_json(artifacts.step_dir / "data_snapshot.json", snapshot)

    log.info("running quantization ...")
    if backend == "qlip":
        quantized_model, quantization_manager, setup_param_groups, quant_meta = run_qlip_quantization(
            model=model,
            config=config,
            calibration_batches=calibration_batches,
            device=context.state["device"],
        )
        context.state["model"] = quantized_model
        param_groups = _make_manager_param_groups(
            quantization_manager,
            quantized_model,
            raw_groups=setup_param_groups,
        )

        quant_dir = artifacts.step_dir / "qlip"
        quant_dir.mkdir(parents=True, exist_ok=True)
        state_path = quant_dir / "state.pth"
        save_qlip_config(quantized_model, state_path)
        context.write_json(quant_dir / "config.json", quant_meta)
        step_meta = {
            "step_kind": "quantize",
            **quant_meta,
            "materialized": False,
            "artifacts_dir": str(quant_dir),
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
                "param_groups": param_groups,
                "materialized": False,
                "weights": quant_meta["weights"],
                "activations": quant_meta.get("activations"),
                "quantization_mode": quant_meta["quantization_mode"],
                "except_layers": list(quant_meta.get("except_layers") or []),
                "observer_kwargs": quant_meta.get("observer_kwargs"),
                "calibration_iterations": int(quant_meta.get("calibration_iterations", 0)),
                "model_preflight": quant_meta.get("model_preflight"),
                "awq": quant_meta.get("awq"),
                "awq_runtime": quant_meta.get("awq_runtime"),
                "weight_schedule": quant_meta.get("weight_schedule"),
                "module_groups": quant_meta.get("module_groups"),
                "artifacts_dir": quant_dir,
                "state_path": state_path,
            },
        )
    elif backend == "spinquant":
        quantized_model, quant_meta = run_spinquant_ptq(
            model=model,
            config=config,
        )
        context.state["model"] = quantized_model
        quant_dir = artifacts.step_dir / "spinquant"
        quant_dir.mkdir(parents=True, exist_ok=True)
        context.write_json(quant_dir / "config.json", quant_meta)
        step_meta = {
            "step_kind": "quantize",
            **quant_meta,
            "materialized": True,
            "artifacts_dir": str(quant_dir),
        }
        context.write_json(artifacts.step_dir / "meta.json", step_meta)
        context.replace_runtime_namespace(
            "quantization",
            {
                "backend": backend,
                "method": method,
                "weights_only": weights_only,
                "manager": None,
                "param_groups": [],
                "materialized": True,
                "weights": quant_meta["weights"],
                "activations": quant_meta.get("activations"),
                "quantization_mode": None,
                "except_layers": [],
                "observer_kwargs": None,
                "calibration_iterations": 0,
                "model_preflight": None,
                "artifacts_dir": quant_dir,
                "state_path": None,
            },
        )
    elif backend == "torch" and method == "llama_k":
        quantized_model, quant_meta = run_llama_k_quantization(
            model=model,
            config=config,
            calibration_batches=calibration_batches,
            device=context.state["device"],
        )
        context.state["model"] = quantized_model
        quant_dir = artifacts.step_dir / "llama_k"
        quant_dir.mkdir(parents=True, exist_ok=True)
        context.write_json(quant_dir / "config.json", quant_meta)
        step_meta = {
            "step_kind": "quantize",
            **quant_meta,
            "materialized": True,
            "artifacts_dir": str(quant_dir),
        }
        context.write_json(artifacts.step_dir / "meta.json", step_meta)
        context.replace_runtime_namespace(
            "quantization",
            {
                "backend": backend,
                "method": method,
                "weights_only": weights_only,
                "manager": None,
                "param_groups": [],
                "materialized": True,
                "weights": quant_meta["weights"],
                "activations": None,
                "quantization_mode": quant_meta["quantization_mode"],
                "except_layers": list(quant_meta.get("except_layers") or []),
                "observer_kwargs": None,
                "calibration_iterations": int(quant_meta.get("calibration_iterations", 0)),
                "model_preflight": quant_meta.get("model_preflight"),
                "imatrix": quant_meta.get("imatrix"),
                "k_quant": quant_meta.get("k_quant"),
                "weight_schedule": quant_meta.get("weight_schedule"),
                "artifacts_dir": quant_dir,
                "state_path": None,
            },
        )
    elif backend == "torch" and method == "gptq":
        quantized_model, quant_meta = run_gptq_quantization(
            model=model,
            config=config,
            calibration_batches=calibration_batches,
            device=context.state["device"],
        )
        context.state["model"] = quantized_model
        quant_dir = artifacts.step_dir / "gptq"
        quant_dir.mkdir(parents=True, exist_ok=True)
        packed_payload = quant_meta.pop("_packed_quant_checkpoint", None)
        packed_checkpoint_path = None
        if packed_payload is not None:
            import torch

            packed_payload = compact_packed_quant_checkpoint_payload(packed_payload)
            packed_checkpoint_path = quant_dir / "packed_quant_checkpoint.pt"
            torch.save(packed_payload, packed_checkpoint_path)
            packed_modules = packed_payload.get("modules") if isinstance(packed_payload, dict) else None
            quant_meta["packed_quant_checkpoint"] = {
                "path": str(packed_checkpoint_path),
                "format": packed_payload.get("format") if isinstance(packed_payload, dict) else None,
                "module_count": len(packed_modules) if isinstance(packed_modules, dict) else None,
            }
        context.write_json(quant_dir / "config.json", quant_meta)
        step_meta = {
            "step_kind": "quantize",
            **quant_meta,
            "materialized": True,
            "artifacts_dir": str(quant_dir),
        }
        context.write_json(artifacts.step_dir / "meta.json", step_meta)
        context.replace_runtime_namespace(
            "quantization",
            {
                "backend": backend,
                "method": method,
                "weights_only": weights_only,
                "manager": None,
                "param_groups": [],
                "materialized": True,
                "weights": quant_meta["weights"],
                "activations": None,
                "quantization_mode": quant_meta["quantization_mode"],
                "except_layers": list(quant_meta.get("except_layers") or []),
                "observer_kwargs": None,
                "calibration_iterations": int(quant_meta.get("calibration_iterations", 0)),
                "model_preflight": quant_meta.get("model_preflight"),
                "gptq": quant_meta.get("gptq"),
                "weight_schedule": quant_meta.get("weight_schedule"),
                "artifacts_dir": quant_dir,
                "packed_quant_checkpoint_path": str(packed_checkpoint_path) if packed_checkpoint_path is not None else None,
                "state_path": None,
            },
        )
    else:
        raise ValueError(f"Unsupported quantize method: {backend}/{method}")
    artifacts.metrics["weight_bits"] = float(config["weights"]["n_bit"])
    artifacts.metrics["activation_bits"] = (
        float(resolve_activation_config(config)["n_bit"])
        if not weights_only
        else 0.0
    )
    artifacts.metrics["excluded_layers"] = float(len(quant_meta.get("except_layers") or []))
    artifacts.metrics["calibration_iterations"] = float(
        quant_meta.get("calibration_iterations", 0)
    )


def _activate_pre_quant_runtime_if_needed(context: RunContext) -> None:
    runtime = get_optimization_runtime(context)
    if runtime is None or not bool(getattr(runtime, "activate_before_quantize", False)):
        return
    activate = getattr(runtime, "activate", None)
    if activate is None:
        raise TypeError(
            "optimization.runtime requested pre-quant activation but does not define activate(context)."
        )
    activate(context)


_resolve_activation_config = resolve_activation_config


def _make_manager_param_groups(
    manager: Any,
    model: Any,
    *,
    raw_groups: Any = None,
) -> list[dict[str, Any]]:
    if manager is None and raw_groups is None:
        return []
    if raw_groups is None:
        make_param_groups = getattr(manager, "make_param_groups", None)
        if not callable(make_param_groups):
            return []
        raw_groups = make_param_groups(model)

    raw_groups = _coerce_param_groups(raw_groups)

    normalized: list[dict[str, Any]] = []
    for raw_group in raw_groups:
        if not isinstance(raw_group, dict):
            raise TypeError("Quantization manager param group must be a mapping.")
        params = list(raw_group.get("params") or [])
        if not params:
            continue
        normalized.append(
            {
                **{key: value for key, value in raw_group.items() if key != "params"},
                "params": params,
            }
        )
    return normalized


def _coerce_param_groups(raw_groups: Any) -> list[dict[str, Any]]:
    if raw_groups is None:
        return []
    if isinstance(raw_groups, list):
        return raw_groups
    if isinstance(raw_groups, tuple):
        return list(raw_groups)
    if isinstance(raw_groups, dict):
        if "params" in raw_groups:
            return [raw_groups]
        coerced_groups: list[dict[str, Any]] = []
        for group_name, group_value in raw_groups.items():
            if isinstance(group_value, dict):
                coerced_groups.append(
                    {
                        **group_value,
                        "name": group_value.get("name", str(group_name)),
                    }
                )
            else:
                coerced_groups.append({"name": str(group_name), "params": group_value})
        return coerced_groups
    raise TypeError(
        "Quantization manager make_param_groups() must return a list, tuple, or mapping."
    )
