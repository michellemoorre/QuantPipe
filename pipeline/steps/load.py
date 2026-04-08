from __future__ import annotations

import os
from typing import Any

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts


def load_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    if config.get("kind") != "hf_causal_lm":
        raise ValueError(f"Unsupported load.kind: {config.get('kind')}")

    try:
        import torch
        import torch.nn as nn
        import transformers
        from huggingface_hub import get_token as hf_get_token
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("transformers and torch are required for the load step.") from exc

    dtype = getattr(torch, config.get("dtype", "float16"))
    device = config.get("device", "cuda")
    hf_id = config["hf_id"]
    profile = _validate_load_profile(config.get("profile", "causal_lm"))
    model_class_name = config.get("model_class")
    tokenizer_config = _validate_tokenizer_config(config.get("tokenizer") or {})
    processor_config = _validate_processor_config(config.get("processor") or {})
    hf_tokens = _resolve_hf_tokens(config, env=os.environ, cached_token=hf_get_token())
    model_loader_cls = _resolve_model_loader_class(
        transformers_module=transformers,
        model_class_name=model_class_name,
        default_class=AutoModelForCausalLM,
    )
    processor_loader_cls = _resolve_processor_loader_class(
        transformers_module=transformers,
        processor_config=processor_config,
        default_class=AutoProcessor,
    )

    log.info(f"model:  {hf_id}  [{config.get('dtype', 'float16')} → {device}]")
    tokenizer, processor, model, used_token = _load_hf_model(
        hf_id=hf_id,
        dtype=dtype,
        tokens=hf_tokens,
        auto_tokenizer_cls=AutoTokenizer,
        model_loader_cls=model_loader_cls,
        processor_loader_cls=processor_loader_cls,
        profile=profile,
        tokenizer_config=tokenizer_config,
        processor_config=processor_config,
    )
    if used_token:
        log.info("loaded with explicit HF token")
    else:
        log.info("loaded with default Hugging Face auth state")
    applied_tokenizer_settings = _apply_tokenizer_config(tokenizer, tokenizer_config)

    # SpinQuant clones tied Llama v3.2 embeddings before PTQ/RTN so lm_head can be handled separately.
    if getattr(model.config, "tie_word_embeddings", False) and hasattr(model, "lm_head"):
        input_embeddings = model.get_input_embeddings()
        if input_embeddings is not None and getattr(input_embeddings, "weight", None) is not None:
            model.lm_head.weight = nn.Parameter(input_embeddings.weight.detach().clone())
            model.config.tie_word_embeddings = False
    model.eval()
    model.to(device)
    log.info(f"model on {device}")

    context.state["model"] = model
    context.state["tokenizer"] = tokenizer
    if processor is not None:
        context.state["processor"] = processor
    else:
        context.state.pop("processor", None)
    context.state["device"] = device
    context.state["model_id"] = hf_id
    context.state["model_profile"] = profile
    context.write_json(
        artifacts.step_dir / "meta.json",
        {
            "step_kind": "load",
            "kind": config.get("kind"),
            "model": hf_id,
            "profile": profile,
            "model_class": _describe_model_loader_class(model_loader_cls),
            "processor_class": _describe_loader_class(processor_loader_cls) if processor is not None else None,
            "dtype": config.get("dtype", "float16"),
            "device": device,
            "hf_token_source": _describe_token_source(used_token),
            "tokenizer": applied_tokenizer_settings,
        },
    )

    artifacts.metrics.update({
        "model": hf_id,
        "profile": profile,
        "model_class": _describe_model_loader_class(model_loader_cls),
        "processor_class": _describe_loader_class(processor_loader_cls) if processor is not None else None,
        "dtype": config.get("dtype", "float16"),
        "device": device,
        "tokenizer": applied_tokenizer_settings,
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
    model_loader_cls: Any,
    processor_loader_cls: Any,
    profile: str,
    tokenizer_config: dict[str, Any],
    processor_config: dict[str, Any],
) -> tuple[Any, Any | None, Any, str | None]:
    last_error: Exception | None = None

    for token in tokens:
        try:
            processor = _load_processor_if_needed(
                processor_loader_cls,
                hf_id=hf_id,
                token=token,
                profile=profile,
                processor_config=processor_config,
            )
            tokenizer = _resolve_tokenizer_for_profile(
                auto_tokenizer_cls,
                processor=processor,
                hf_id=hf_id,
                token=token,
                profile=profile,
                tokenizer_config=tokenizer_config,
            )
            log.info("loading model weights ...")
            model = model_loader_cls.from_pretrained(hf_id, torch_dtype=dtype, token=token)
            return tokenizer, processor, model, token
        except Exception as exc:
            last_error = exc
            if not _is_hf_auth_error(exc):
                raise
            log.info("HF auth failed for one token candidate, trying fallback ...")

    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Could not load Hugging Face model {hf_id}: no token candidates available.")


def _load_tokenizer(
    auto_tokenizer_cls: Any,
    *,
    hf_id: str,
    token: str | None,
    tokenizer_config: dict[str, Any],
) -> Any:
    kwargs = dict(tokenizer_config.get("from_pretrained_kwargs") or {})
    kwargs.setdefault("use_fast", tokenizer_config.get("use_fast", True))
    try:
        return auto_tokenizer_cls.from_pretrained(hf_id, token=token, **kwargs)
    except Exception as exc:
        if "PyPreTokenizerTypeWrapper" not in str(exc) or kwargs.get("use_fast") is False:
            raise
        slow_kwargs = dict(kwargs)
        slow_kwargs["use_fast"] = False
        return auto_tokenizer_cls.from_pretrained(hf_id, token=token, **slow_kwargs)


def _load_processor_if_needed(
    processor_loader_cls: Any,
    *,
    hf_id: str,
    token: str | None,
    profile: str,
    processor_config: dict[str, Any],
) -> Any | None:
    if profile != "multimodal_text" and not processor_config:
        return None

    kwargs = dict(processor_config.get("from_pretrained_kwargs") or {})
    log.info("loading processor ...")
    return processor_loader_cls.from_pretrained(hf_id, token=token, **kwargs)


def _resolve_tokenizer_for_profile(
    auto_tokenizer_cls: Any,
    *,
    processor: Any | None,
    hf_id: str,
    token: str | None,
    profile: str,
    tokenizer_config: dict[str, Any],
) -> Any:
    if processor is not None:
        processor_tokenizer = getattr(processor, "tokenizer", None)
        if processor_tokenizer is None:
            raise ValueError(
                f"Load profile '{profile}' requires processor.tokenizer to be available for text evaluation."
            )
        log.info("using tokenizer from processor ...")
        return processor_tokenizer

    log.info("loading tokenizer ...")
    return _load_tokenizer(
        auto_tokenizer_cls,
        hf_id=hf_id,
        token=token,
        tokenizer_config=tokenizer_config,
    )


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


def _describe_loader_class(loader_cls: Any) -> str:
    return getattr(loader_cls, "__name__", loader_cls.__class__.__name__)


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


def _resolve_processor_loader_class(
    *,
    transformers_module: Any,
    processor_config: dict[str, Any],
    default_class: Any,
) -> Any:
    processor_class_name = processor_config.get("class")
    if not processor_class_name:
        return default_class
    try:
        return getattr(transformers_module, str(processor_class_name))
    except AttributeError as exc:
        raise ValueError(f"Unknown transformers processor class: {processor_class_name}") from exc


def _validate_load_profile(profile: Any) -> str:
    profile_name = str(profile)
    allowed_profiles = {"causal_lm", "multimodal_text"}
    if profile_name not in allowed_profiles:
        raise ValueError(f"Unsupported load.profile: {profile_name}")
    return profile_name


def _validate_tokenizer_config(tokenizer_config: dict[str, Any]) -> dict[str, Any]:
    allowed_keys = {
        "use_fast",
        "from_pretrained_kwargs",
        "add_bos_token",
        "add_eos_token",
        "pad_token",
        "padding_side",
        "truncation_side",
    }
    unknown_keys = sorted(set(tokenizer_config) - allowed_keys)
    if unknown_keys:
        raise ValueError(f"Unsupported load.tokenizer keys: {', '.join(unknown_keys)}")
    from_pretrained_kwargs = tokenizer_config.get("from_pretrained_kwargs")
    if from_pretrained_kwargs is not None and not isinstance(from_pretrained_kwargs, dict):
        raise ValueError("load.tokenizer.from_pretrained_kwargs must be a mapping.")
    return dict(tokenizer_config)


def _validate_processor_config(processor_config: dict[str, Any]) -> dict[str, Any]:
    allowed_keys = {"class", "from_pretrained_kwargs"}
    unknown_keys = sorted(set(processor_config) - allowed_keys)
    if unknown_keys:
        raise ValueError(f"Unsupported load.processor keys: {', '.join(unknown_keys)}")
    from_pretrained_kwargs = processor_config.get("from_pretrained_kwargs")
    if from_pretrained_kwargs is not None and not isinstance(from_pretrained_kwargs, dict):
        raise ValueError("load.processor.from_pretrained_kwargs must be a mapping.")
    return dict(processor_config)


def _apply_tokenizer_config(tokenizer: Any, tokenizer_config: dict[str, Any]) -> dict[str, Any]:
    applied: dict[str, Any] = {}
    for key in ("add_bos_token", "add_eos_token", "padding_side", "truncation_side"):
        if key not in tokenizer_config:
            continue
        if not hasattr(tokenizer, key):
            raise ValueError(f"Tokenizer does not expose attribute '{key}'.")
        setattr(tokenizer, key, tokenizer_config[key])
        applied[key] = getattr(tokenizer, key)

    if "pad_token" in tokenizer_config:
        if not hasattr(tokenizer, "pad_token"):
            raise ValueError("Tokenizer does not expose attribute 'pad_token'.")
        tokenizer.pad_token = _resolve_tokenizer_token_value(tokenizer, tokenizer_config["pad_token"])
        applied["pad_token"] = tokenizer.pad_token

    return applied


def _resolve_tokenizer_token_value(tokenizer: Any, value: Any) -> Any:
    if value is None:
        return None
    if value == "eos":
        resolved = getattr(tokenizer, "eos_token", None)
        if resolved is None:
            raise ValueError("Tokenizer does not define eos_token.")
        return resolved
    if value == "bos":
        resolved = getattr(tokenizer, "bos_token", None)
        if resolved is None:
            raise ValueError("Tokenizer does not define bos_token.")
        return resolved
    if value == "unk":
        resolved = getattr(tokenizer, "unk_token", None)
        if resolved is None:
            raise ValueError("Tokenizer does not define unk_token.")
        return resolved
    return value
