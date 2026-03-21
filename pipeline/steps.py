from __future__ import annotations

import json
import math
import os
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pipeline.context import RunContext, StepArtifacts
from pipeline.datasets import load_token_batches


StepFn = Callable[[RunContext, dict[str, Any], StepArtifacts], None]


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def load_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    if config.get("kind") != "hf_causal_lm":
        raise ValueError(f"Unsupported load.kind: {config.get('kind')}")

    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "transformers and torch are required for the load step."
        ) from exc

    dtype = getattr(torch, config.get("dtype", "float16"))
    device = config.get("device", "cuda")
    hf_id = config["hf_id"]
    hf_token = (
        config.get("hf_token")
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )

    try:
        tokenizer = AutoTokenizer.from_pretrained(hf_id, token=hf_token)
    except Exception as exc:
        message = str(exc)
        if "PyPreTokenizerTypeWrapper" not in message:
            raise
        tokenizer = AutoTokenizer.from_pretrained(hf_id, token=hf_token, use_fast=False)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=dtype, token=hf_token)
    model.eval()
    model.to(device)

    context.state["model"] = model
    context.state["tokenizer"] = tokenizer
    context.state["device"] = device
    context.state["model_id"] = hf_id

    artifacts.metrics.update(
        {
            "model": hf_id,
            "dtype": config.get("dtype", "float16"),
            "device": device,
        }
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

    calibration_batches, snapshot = load_token_batches(
        data_cfg=config["data"],
        tokenizer=tokenizer,
        seed=context.seed,
    )
    context.write_json(artifacts.step_dir / "data_snapshot.json", snapshot)

    quantized_model, qlip_meta = run_qlip_quantization(
        model=model,
        tokenizer=tokenizer,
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


def eval_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    model = context.state.get("model")
    tokenizer = context.state.get("tokenizer")
    device = context.state.get("device")
    if model is None or tokenizer is None or device is None:
        raise RuntimeError("eval step requires model, tokenizer, and device in runtime state.")

    batches, snapshot = load_token_batches(
        data_cfg=config["data"],
        tokenizer=tokenizer,
        seed=context.seed,
    )
    context.write_json(artifacts.step_dir / "data_snapshot.json", snapshot)

    results = run_eval(
        model=model,
        tokenizer=tokenizer,
        device=device,
        batches=batches,
        eval_config=config,
        run_name=context.run_name,
        step_name=artifacts.step_name,
        step_dir=artifacts.step_dir,
        model_id=context.state.get("model_id", "unknown"),
    )
    artifacts.metrics.update(results)


def run_eval(
    model: Any,
    tokenizer: Any,
    device: str,
    batches: list[dict[str, Any]],
    eval_config: dict[str, Any],
    run_name: str,
    step_name: str,
    step_dir: Path,
    model_id: str,
) -> dict[str, Any]:
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise RuntimeError("torch is required for eval.") from exc

    activations_cfg = eval_config.get("activations") or {}
    metrics_cfg = eval_config.get("metrics") or {}
    dump_activations = bool(activations_cfg.get("dump"))

    capture_store: dict[str, list[Any]] = {}
    hooks = []
    layer_meta: dict[str, dict[str, Any]] = {}

    if dump_activations:
        for alias, module_name, module in iter_activation_modules(model, activations_cfg.get("layers") or []):
            capture_store[alias] = []
            layer_meta[alias] = {"module": module_name}
            hooks.append(
                module.register_forward_hook(build_capture_hook(alias, capture_store))
            )

    token_count = 0
    total_nll = 0.0
    model.eval()
    with torch.no_grad():
        for batch in batches:
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch, labels=batch["input_ids"])
            if "perplexity" in metrics_cfg:
                labels = batch["input_ids"][:, 1:]
                valid_tokens = int(labels.numel())
                token_count += valid_tokens
                total_nll += float(outputs.loss.detach().cpu()) * valid_tokens

    for hook in hooks:
        hook.remove()

    results: dict[str, Any] = {}
    if "perplexity" in metrics_cfg:
        results["perplexity"] = math.exp(total_nll / token_count)

    activations_dir: Path | None = None
    if dump_activations:
        activations_dir = write_activations(
            capture_store=capture_store,
            layer_meta=layer_meta,
            activations_cfg=activations_cfg,
            data_cfg=eval_config["data"],
            output_dir=step_dir / "activations",
            run_name=run_name,
            step_name=step_name,
            model_id=model_id,
        )

    if "activations_match" in metrics_cfg:
        if activations_dir is None:
            raise ValueError("activations_match metric requires activations.dump: true")
        results["activations_match"] = compare_activations(
            current_dir=activations_dir,
            reference_dir=Path(metrics_cfg["activations_match"]["reference"]),
        )

    return results


def build_capture_hook(alias: str, capture_store: dict[str, list[Any]]):
    def _hook(_module: Any, _inputs: Any, output: Any) -> None:
        try:
            import torch  # type: ignore
        except ImportError as exc:
            raise RuntimeError("torch is required for activation capture.") from exc

        tensor = output[0] if isinstance(output, tuple) else output
        if not isinstance(tensor, torch.Tensor):
            return
        capture_store[alias].append(tensor.detach().cpu().to(torch.float16))

    return _hook


def iter_activation_modules(model: Any, requested_layers: list[str]):
    named = list(model.named_modules())
    if requested_layers:
        by_name = {name: module for name, module in named}
        for module_name in requested_layers:
            if module_name not in by_name:
                raise ValueError(f"Requested activation layer not found: {module_name}")
            yield sanitize_layer_name(module_name), module_name, by_name[module_name]
        return

    default_matches = []
    for name, module in named:
        if not name:
            continue
        if ".mlp" in name and name.endswith("mlp"):
            default_matches.append((sanitize_layer_name(name), name, module))
    if default_matches:
        for match in default_matches:
            yield match
        return

    for name, module in named:
        if name:
            yield sanitize_layer_name(name), name, module


def sanitize_layer_name(module_name: str) -> str:
    return module_name.replace(".", "_").replace("/", "_")


def write_activations(
    capture_store: dict[str, list[Any]],
    layer_meta: dict[str, dict[str, Any]],
    activations_cfg: dict[str, Any],
    data_cfg: dict[str, Any],
    output_dir: Path,
    run_name: str,
    step_name: str,
    model_id: str,
) -> Path:
    try:
        import torch  # type: ignore
        from safetensors.torch import save_file  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "safetensors and torch are required for activation dumps."
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    meta_layers: dict[str, Any] = {}
    for alias, chunks in capture_store.items():
        if not chunks:
            continue
        tensor = pad_and_stack_activation_chunks(chunks)
        save_file({"activations": tensor}, str(output_dir / f"{alias}.safetensors"))
        meta_layers[alias] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).replace("torch.", ""),
            "module": layer_meta[alias]["module"],
        }

    meta = {
        "schema_version": 1,
        "run_name": run_name,
        "step_name": step_name,
        "model": model_id,
        "data": data_cfg,
        "axes": ["sample", "token", "hidden"],
        "layers": meta_layers,
        "requested_layers": activations_cfg.get("layers") or [],
    }
    with (output_dir / "meta.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)
    return output_dir


def pad_and_stack_activation_chunks(chunks: list[Any]) -> Any:
    try:
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "torch is required for activation dumps."
        ) from exc

    if len(chunks) == 1:
        return chunks[0]

    max_seq_len = max(int(chunk.shape[1]) for chunk in chunks)
    padded_chunks = []
    for chunk in chunks:
        pad_tokens = max_seq_len - int(chunk.shape[1])
        if pad_tokens > 0:
            # Pad token dimension on the right so all samples can be stacked.
            chunk = F.pad(chunk, (0, 0, 0, pad_tokens))
        padded_chunks.append(chunk)
    return torch.cat(padded_chunks, dim=0)


def compare_activations(current_dir: Path, reference_dir: Path) -> dict[str, Any]:
    try:
        import torch  # type: ignore
        from safetensors.torch import load_file  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "safetensors and torch are required for activation comparison."
        ) from exc

    if not reference_dir.exists():
        raise FileNotFoundError(f"Activation reference directory not found: {reference_dir}")

    current_meta = json.loads((current_dir / "meta.json").read_text(encoding="utf-8"))
    reference_meta = json.loads((reference_dir / "meta.json").read_text(encoding="utf-8"))

    results: dict[str, Any] = {}
    for layer_name in current_meta["layers"]:
        if layer_name not in reference_meta["layers"]:
            continue
        current_tensor = load_file(str(current_dir / f"{layer_name}.safetensors"))["activations"]
        reference_tensor = load_file(str(reference_dir / f"{layer_name}.safetensors"))["activations"]
        diff = (current_tensor.to(torch.float32) - reference_tensor.to(torch.float32)).abs()
        results[layer_name] = {
            "max_abs_diff": float(diff.max().item()),
            "mean_abs_diff": float(diff.mean().item()),
        }
    return results


def run_qlip_quantization(
    model: Any,
    tokenizer: Any,
    config: dict[str, Any],
    calibration_batches: list[dict[str, Any]],
    device: str,
) -> tuple[Any, dict[str, Any]]:
    del tokenizer

    try:
        import torch  # type: ignore
        from qlip_algorithms.quantization import PostTrainingQuantization, SmoothQuant  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "QLIP dependencies are missing. Install `qlip.core` and `qlip.algorithms` "
            "from TheStage's package index before running quantize steps."
        ) from exc

    method = config.get("method")
    weights_scheme = {
        "scheme": "int",
        "bits": int(config["weights"]["bits"]),
        "symmetric": bool(config["weights"]["symmetric"]),
    }
    activations_scheme = {
        "scheme": "uint" if not config["activations"]["symmetric"] else "int",
        "bits": int(config["activations"]["bits"]),
        "symmetric": bool(config["activations"]["symmetric"]),
    }

    calibration_iterations = int(config["data"]["n_samples"])
    qlip_meta = {
        "backend": "qlip",
        "method": method,
        "weights_scheme": weights_scheme,
        "weights_granularity": config["weights"]["granularity"],
        "activations_scheme": activations_scheme,
        "activations_granularity": config["activations"]["granularity"],
        "calibration_iterations": calibration_iterations,
    }

    if method == "ptq":
        model, _handle, _param_groups = PostTrainingQuantization.setup_model(
            model=model,
            weights_scheme=weights_scheme,
            weights_granularity=config["weights"]["granularity"],
            activations_scheme=activations_scheme,
            activations_granularity=config["activations"]["granularity"],
            modules_types=(torch.nn.Linear,),
            calibration_iterations=calibration_iterations,
            inplace=True,
        )
        PostTrainingQuantization.configure_model(model)
    elif method == "smoothquant":
        model, _managers = SmoothQuant.setup_model(
            model=model,
            transformer_block_type="LlamaDecoderLayer",
            alpha=float(config.get("alpha", 0.8)),
            weights_scheme=weights_scheme,
            weights_granularity=config["weights"]["granularity"],
            activations_scheme=activations_scheme,
            activations_granularity=config["activations"]["granularity"],
            calibration_iterations=calibration_iterations,
            inplace=True,
        )
        SmoothQuant.configure_equalization(model)
    else:
        raise ValueError(f"Unsupported qlip method: {method}")

    with torch.no_grad():
        for batch in calibration_batches:
            batch = {key: value.to(device) for key, value in batch.items()}
            model(**batch)

    if method == "smoothquant":
        SmoothQuant.configure_quantization(model)
        with torch.no_grad():
            for batch in calibration_batches:
                batch = {key: value.to(device) for key, value in batch.items()}
                model(**batch)

    return model, qlip_meta


STEP_REGISTRY: dict[str, StepFn] = {
    "load": load_step,
    "quantize": quantize_step,
    "eval": eval_step,
}
