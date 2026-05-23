from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.quantization.packed_checkpoint import (
    HYBRID_CHECKPOINT_FORMAT,
    dequantize_packed_weight,
    load_hybrid_checkpoint,
)
from pipeline.selectors import get_named_module


def load_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    _validate_load_config(config)
    if config.get("kind") != "hf_causal_lm":
        raise ValueError(f"Unsupported load.kind: {config.get('kind')}")

    try:
        import torch
        import transformers
        from huggingface_hub import get_token as hf_get_token
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("transformers and torch are required for the load step.") from exc

    dtype = getattr(torch, config.get("dtype", "float16"))
    device = config.get("device", "cuda")
    hf_id = config["hf_id"]
    model_class_name = config.get("model_class")
    processor_mode = _resolve_processor_mode(config.get("processor"))
    hf_tokens = _resolve_hf_tokens(config, env=os.environ, cached_token=hf_get_token())
    model_loader_cls = _resolve_model_loader_class(
        transformers_module=transformers,
        model_class_name=model_class_name,
        default_class=AutoModelForCausalLM,
    )

    log.info(f"model:  {hf_id}  [{config.get('dtype', 'float16')} -> {device}]")
    model_inputs, model, used_token = _load_hf_model(
        hf_id=hf_id,
        dtype=dtype,
        tokens=hf_tokens,
        auto_tokenizer_cls=AutoTokenizer,
        auto_processor_cls=getattr(transformers, "AutoProcessor", None),
        processor_mode=processor_mode,
        model_loader_cls=model_loader_cls,
    )
    tokenizer = model_inputs["tokenizer"]
    processor = model_inputs.get("processor")
    if used_token:
        log.info("loaded with explicit HF token")
    else:
        log.info("loaded with default Hugging Face auth state")

    checkpoint_meta = _maybe_load_checkpoint(model=model, config=config)
    if checkpoint_meta["applied"]:
        strip_suffix = (
            f", strip={checkpoint_meta['stripped_prefix']}"
            if checkpoint_meta["stripped_prefix"]
            else ""
        )
        log.info(
            "loaded external checkpoint"
            f" [{checkpoint_meta['loaded_key_count']} tensors"
            f"{strip_suffix}]"
        )

    model.eval()
    model.to(device)
    log.info(f"model on {device}")

    context.state["model"] = model
    context.state["tokenizer"] = tokenizer
    if processor is not None:
        context.state["processor"] = processor
    else:
        context.state.pop("processor", None)
    context.state.pop("model_profile", None)
    context.state["device"] = device
    context.state["model_id"] = hf_id
    context.state["model_checkpoint"] = checkpoint_meta
    context.write_json(
        artifacts.step_dir / "meta.json",
        {
            "step_kind": "load",
            "kind": config.get("kind"),
            "model": hf_id,
            "model_class": _describe_model_loader_class(model_loader_cls),
            "dtype": config.get("dtype", "float16"),
            "device": device,
            "processor": processor_mode,
            "processor_loaded": processor is not None,
            "hf_token_source": _describe_token_source(used_token),
            "checkpoint": checkpoint_meta,
        },
    )

    artifacts.metrics.update({
        "parameter_count": float(sum(param.numel() for param in model.parameters())),
        "trainable_parameter_count": float(
            sum(param.numel() for param in model.parameters() if param.requires_grad)
        ),
    })


def _resolve_hf_tokens(
    config: dict[str, Any],
    *,
    env: dict[str, str],
    cached_token: str | None,
) -> list[str | None]:
    tokens: list[str | None] = []

    config_token = config.get("hf_token")
    if config_token:
        tokens.append(str(config_token))

    primary_token = env.get("HF_TOKEN")
    if primary_token:
        tokens.append(primary_token)

    fallback_index = 1
    while True:
        fallback_token = env.get(f"HF_TOKEN_FALLBACK_{fallback_index}")
        if not fallback_token:
            break
        tokens.append(fallback_token)
        fallback_index += 1

    for legacy_name in ("HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        legacy_token = env.get(legacy_name)
        if legacy_token:
            tokens.append(legacy_token)

    if cached_token:
        tokens.append(cached_token)

    deduped: list[str | None] = []
    seen: set[str | None] = set()
    for token in tokens or [None]:
        if token in seen:
            continue
        seen.add(token)
        deduped.append(token)
    return deduped


def _load_hf_model(
    *,
    hf_id: str,
    dtype: Any,
    tokens: list[str | None],
    auto_tokenizer_cls: Any,
    auto_processor_cls: Any,
    processor_mode: str,
    model_loader_cls: Any,
) -> tuple[dict[str, Any], Any, str | None]:
    last_error: Exception | None = None

    for token in tokens:
        try:
            if processor_mode == "auto":
                log.info("loading processor ...")
                processor = _load_processor(auto_processor_cls, hf_id=hf_id, token=token)
                tokenizer = getattr(processor, "tokenizer", None)
                if tokenizer is None:
                    log.info("processor has no tokenizer; loading tokenizer ...")
                    tokenizer = _load_tokenizer(auto_tokenizer_cls, hf_id=hf_id, token=token)
            else:
                processor = None
                log.info("loading tokenizer ...")
                tokenizer = _load_tokenizer(auto_tokenizer_cls, hf_id=hf_id, token=token)
            log.info("loading model weights ...")
            model = model_loader_cls.from_pretrained(hf_id, torch_dtype=dtype, token=token)
            return {"tokenizer": tokenizer, "processor": processor}, model, token
        except Exception as exc:
            last_error = exc
            if not _is_hf_auth_error(exc):
                raise
            log.info("HF auth failed for one token candidate, trying fallback ...")

    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Could not load Hugging Face model {hf_id}: no token candidates available.")


def _maybe_load_checkpoint(
    *,
    model: Any,
    config: dict[str, Any],
) -> dict[str, Any]:
    checkpoint_cfg = config.get("checkpoint")
    if checkpoint_cfg is None:
        return {
            "applied": False,
            "path": None,
            "resolved_path": None,
            "requested_key": None,
            "source_key": None,
            "strict": None,
            "stripped_prefix": None,
            "loaded_key_count": 0,
            "missing_key_count": 0,
            "unexpected_key_count": 0,
            "missing_keys_sample": [],
            "unexpected_keys_sample": [],
        }
    if not isinstance(checkpoint_cfg, dict):
        raise ValueError("load.checkpoint must be a mapping.")
    if "path" not in checkpoint_cfg:
        raise ValueError("load.checkpoint.path is required.")

    checkpoint_path = Path(str(checkpoint_cfg["path"]))
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint_path}")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required to load an external checkpoint.") from exc

    raw_checkpoint = (
        load_hybrid_checkpoint(checkpoint_path)
        if checkpoint_path.suffix.lower() == ".gguf"
        else torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    )
    if isinstance(raw_checkpoint, dict) and raw_checkpoint.get("format") == HYBRID_CHECKPOINT_FORMAT:
        return _apply_hybrid_checkpoint(
            model=model,
            checkpoint=raw_checkpoint,
            checkpoint_path=checkpoint_path,
            strict=bool(checkpoint_cfg.get("strict", False)),
        )

    requested_key = checkpoint_cfg.get("key")
    state_dict, source_key = _extract_checkpoint_state_dict(
        raw_checkpoint,
        requested_key=requested_key,
    )
    normalized_state_dict, stripped_prefix = _normalize_checkpoint_state_dict(
        state_dict=state_dict,
        reference_keys=list(model.state_dict().keys()),
        strip_prefixes=checkpoint_cfg.get("strip_prefixes"),
    )

    strict = bool(checkpoint_cfg.get("strict", True))
    incompatible = model.load_state_dict(normalized_state_dict, strict=strict)
    missing_keys = list(getattr(incompatible, "missing_keys", []))
    unexpected_keys = list(getattr(incompatible, "unexpected_keys", []))
    return {
        "applied": True,
        "path": str(checkpoint_path),
        "resolved_path": str(checkpoint_path.resolve()),
        "requested_key": str(requested_key) if requested_key is not None else None,
        "source_key": source_key,
        "strict": strict,
        "stripped_prefix": stripped_prefix,
        "loaded_key_count": len(normalized_state_dict),
        "missing_key_count": len(missing_keys),
        "unexpected_key_count": len(unexpected_keys),
        "missing_keys_sample": missing_keys[:20],
        "unexpected_keys_sample": unexpected_keys[:20],
    }


def _apply_hybrid_checkpoint(
    *,
    model: Any,
    checkpoint: dict[str, Any],
    checkpoint_path: Path,
    strict: bool,
) -> dict[str, Any]:
    import torch

    dense_state = checkpoint.get("dense_state_dict") or {}
    if not isinstance(dense_state, dict):
        raise ValueError("Hybrid checkpoint dense_state_dict must be a mapping.")
    incompatible = model.load_state_dict(dense_state, strict=False)
    dense_missing = list(getattr(incompatible, "missing_keys", []))
    dense_unexpected = list(getattr(incompatible, "unexpected_keys", []))

    quantized_modules = checkpoint.get("quantized_modules") or {}
    if not isinstance(quantized_modules, dict):
        raise ValueError("Hybrid checkpoint quantized_modules must be a mapping.")
    applied_quantized: list[str] = []
    for module_name, payload in quantized_modules.items():
        if not isinstance(payload, dict):
            raise ValueError(f"Hybrid quantized module payload for {module_name!r} must be a mapping.")
        module = get_named_module(model, str(module_name))
        weight = getattr(module, "weight", None)
        if isinstance(weight, torch.nn.Parameter):
            tensor = weight.data
        elif isinstance(weight, torch.Tensor):
            tensor = weight
        else:
            raise ValueError(f"Hybrid quantized module {module_name!r} does not expose a weight tensor.")
        dequant = dequantize_packed_weight(payload, dtype=tensor.dtype, device=tensor.device)
        if tuple(dequant.shape) != tuple(tensor.shape):
            raise ValueError(
                f"Hybrid quantized module {module_name!r} shape mismatch: "
                f"{tuple(dequant.shape)} vs {tuple(tensor.shape)}."
            )
        tensor.copy_(dequant)
        applied_quantized.append(str(module_name))

    ple_payloads = checkpoint.get("ple_payloads") or {}
    applied_ple: list[str] = []
    if ple_payloads:
        from experiments.ple_sparse_coding.clean_aqlm_codec import clean_aqlm_from_payload

        for step_name, entry in ple_payloads.items():
            if not isinstance(entry, dict):
                raise ValueError(f"Hybrid PLE payload entry {step_name!r} must be a mapping.")
            target = str(entry["target"])
            owner, attr = _resolve_module_attr(model, target)
            current = getattr(owner, attr)
            current_weight = getattr(current, "weight", None)
            dtype = current_weight.dtype if isinstance(current_weight, torch.Tensor) else torch.bfloat16
            module = clean_aqlm_from_payload(entry["payload"], compute_dtype=dtype)
            device = current_weight.device if isinstance(current_weight, torch.Tensor) else torch.device("cpu")
            setattr(owner, attr, module.to(device))
            applied_ple.append(target)

    if "model.language_model.embed_tokens" in quantized_modules and "lm_head.weight" not in dense_state:
        tie_weights = getattr(model, "tie_weights", None)
        if callable(tie_weights):
            tie_weights()

    excluded = set(str(item) for item in (checkpoint.get("excluded_dense_state_keys") or []))
    unresolved_missing = [key for key in dense_missing if key not in excluded]
    if strict and unresolved_missing:
        raise RuntimeError(
            "Hybrid checkpoint strict load has unresolved missing keys: "
            + ", ".join(unresolved_missing[:20])
        )
    if strict and dense_unexpected:
        raise RuntimeError(
            "Hybrid checkpoint strict load has unexpected dense keys: "
            + ", ".join(dense_unexpected[:20])
        )

    return {
        "applied": True,
        "format": HYBRID_CHECKPOINT_FORMAT,
        "path": str(checkpoint_path),
        "resolved_path": str(checkpoint_path.resolve()),
        "requested_key": None,
        "source_key": "hybrid_checkpoint",
        "strict": strict,
        "stripped_prefix": None,
        "loaded_key_count": len(dense_state) + len(applied_quantized) + len(applied_ple),
        "dense_loaded_key_count": len(dense_state),
        "quantized_module_count": len(applied_quantized),
        "ple_payload_count": len(applied_ple),
        "missing_key_count": len(unresolved_missing),
        "unexpected_key_count": len(dense_unexpected),
        "missing_keys_sample": unresolved_missing[:20],
        "unexpected_keys_sample": dense_unexpected[:20],
        "applied_quantized_modules": applied_quantized[:50],
        "applied_ple_targets": applied_ple,
    }


def _extract_checkpoint_state_dict(
    checkpoint: Any,
    *,
    requested_key: Any,
) -> tuple[dict[str, Any], str | None]:
    if requested_key is not None:
        key_path = [part for part in str(requested_key).split(".") if part]
        current = checkpoint
        for part in key_path:
            if not isinstance(current, dict) or part not in current:
                raise KeyError(
                    f"Checkpoint key path '{requested_key}' not found in checkpoint payload."
                )
            current = current[part]
        if not _looks_like_state_dict(current):
            raise ValueError(
                f"Checkpoint key path '{requested_key}' does not resolve to a tensor state_dict."
            )
        return dict(current), str(requested_key)

    if _looks_like_state_dict(checkpoint):
        return dict(checkpoint), None
    if isinstance(checkpoint, dict):
        common_keys = ("state_dict", "model_state_dict", "model", "module")
        for key in common_keys:
            candidate = checkpoint.get(key)
            if _looks_like_state_dict(candidate):
                return dict(candidate), key
        for key, candidate in checkpoint.items():
            if _looks_like_state_dict(candidate):
                return dict(candidate), str(key)
            if isinstance(candidate, dict):
                for nested_key, nested_candidate in candidate.items():
                    if _looks_like_state_dict(nested_candidate):
                        return dict(nested_candidate), f"{key}.{nested_key}"

    raise ValueError(
        "Could not find a tensor state_dict in checkpoint payload. "
        "Specify load.checkpoint.key if the weights are nested under a non-standard path."
    )


def _resolve_module_attr(root: Any, qualified_name: str) -> tuple[Any, str]:
    parts = [part for part in str(qualified_name).split(".") if part]
    if not parts:
        raise ValueError("checkpoint target cannot be empty")
    owner_path = ".".join(parts[:-1])
    attr = parts[-1]
    if not owner_path:
        return root, attr
    modules = dict(root.named_modules())
    if owner_path not in modules:
        raise ValueError(f"Could not find module path {owner_path!r} for target {qualified_name!r}")
    return modules[owner_path], attr


def _looks_like_state_dict(candidate: Any) -> bool:
    if not isinstance(candidate, dict) or not candidate:
        return False
    try:
        import torch
    except ImportError:
        return False
    if not all(isinstance(key, str) for key in candidate):
        return False
    values = list(candidate.values())
    return all(torch.is_tensor(value) for value in values)


def _normalize_checkpoint_state_dict(
    *,
    state_dict: dict[str, Any],
    reference_keys: list[str],
    strip_prefixes: Any,
) -> tuple[dict[str, Any], str | None]:
    target_keys = set(reference_keys)
    configured_prefixes = _coerce_strip_prefixes(strip_prefixes)
    candidate_prefixes = list(dict.fromkeys([*configured_prefixes, "model.", "module."]))

    best_state_dict = state_dict
    best_prefix: str | None = None
    best_score = _state_dict_overlap_score(state_dict, target_keys)

    for prefix in candidate_prefixes:
        if not any(key.startswith(prefix) for key in state_dict):
            continue
        candidate = _strip_state_dict_prefix(state_dict, prefix)
        candidate_score = _state_dict_overlap_score(candidate, target_keys)
        if candidate_score > best_score:
            best_state_dict = candidate
            best_prefix = prefix
            best_score = candidate_score
    return best_state_dict, best_prefix


def _coerce_strip_prefixes(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        prefixes = [str(item) for item in value]
        if not all(prefixes):
            raise ValueError("load.checkpoint.strip_prefixes entries must be non-empty strings.")
        return prefixes
    raise ValueError("load.checkpoint.strip_prefixes must be a string or a list of strings.")


def _strip_state_dict_prefix(state_dict: dict[str, Any], prefix: str) -> dict[str, Any]:
    stripped: dict[str, Any] = {}
    for key, value in state_dict.items():
        new_key = key[len(prefix):] if key.startswith(prefix) else key
        if new_key in stripped:
            raise ValueError(
                f"Checkpoint prefix normalization '{prefix}' produced duplicate key '{new_key}'."
            )
        stripped[new_key] = value
    return stripped


def _state_dict_overlap_score(state_dict: dict[str, Any], target_keys: set[str]) -> int:
    return sum(1 for key in state_dict if key in target_keys)


def _load_tokenizer(
    auto_tokenizer_cls: Any,
    *,
    hf_id: str,
    token: str | None,
) -> Any:
    try:
        return auto_tokenizer_cls.from_pretrained(hf_id, token=token)
    except Exception as exc:
        if "PyPreTokenizerTypeWrapper" not in str(exc):
            raise
        return auto_tokenizer_cls.from_pretrained(hf_id, token=token, use_fast=False)


def _load_processor(
    auto_processor_cls: Any,
    *,
    hf_id: str,
    token: str | None,
) -> Any:
    if auto_processor_cls is None:
        raise RuntimeError("load.processor=auto requires transformers.AutoProcessor.")
    return auto_processor_cls.from_pretrained(hf_id, token=token)


def _resolve_processor_mode(value: Any) -> str:
    if value in (None, False, "none", "None"):
        return "none"
    if value in (True, "auto", "Auto"):
        return "auto"
    raise ValueError("load.processor must be either 'auto' or 'none'.")


def _is_hf_auth_error(exc: Exception) -> bool:
    text = str(exc).lower()
    auth_markers = (
        "403",
        "401",
        "gatedrepoerror",
        "repository not found",
        "repositorynotfounderror",
        "access to model",
        "authentication",
        "authorization",
        "invalid username or password",
        "cannot access gated repo",
        "you are trying to access a gated repo",
    )
    return any(marker in text for marker in auth_markers)


def _describe_token_source(token: str | None) -> str:
    return "explicit_or_env" if token else "default_auth"


def _describe_model_loader_class(model_loader_cls: Any) -> str:
    return getattr(model_loader_cls, "__name__", model_loader_cls.__class__.__name__)


def _resolve_model_loader_class(
    *,
    transformers_module: Any,
    model_class_name: Any,
    default_class: Any,
) -> Any:
    if not model_class_name:
        return default_class
    try:
        return getattr(transformers_module, str(model_class_name))
    except AttributeError as exc:
        raise ValueError(f"Unknown transformers model_class: {model_class_name}") from exc


def _validate_load_config(config: dict[str, Any]) -> None:
    allowed_keys = {
        "kind",
        "hf_id",
        "dtype",
        "device",
        "hf_token",
        "model_class",
        "processor",
        "checkpoint",
    }
    unknown_keys = sorted(set(config) - allowed_keys)
    if unknown_keys:
        raise ValueError(f"Unsupported load config keys: {', '.join(unknown_keys)}")
