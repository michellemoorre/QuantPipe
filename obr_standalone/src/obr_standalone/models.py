"""Model helpers for the standalone Llama OBR path."""

from __future__ import annotations

import os

import torch
import transformers

from .checkpoints import load_state_dict
from .config import StandaloneConfig
from .runtime import hf_token, install_default_env, install_paths

install_paths()
install_default_env()

from eval_utils.modeling_llama import LlamaForCausalLM


def load_llama_model(
    config: StandaloneConfig,
    dtype: torch.dtype,
    *,
    qmodel_path: str | None = None,
) -> LlamaForCausalLM:
    model_config = transformers.AutoConfig.from_pretrained(
        config.model.input_model,
        token=hf_token(),
        cache_dir=os.environ.get("HF_HOME"),
    )
    process_word_embeddings = bool(model_config.tie_word_embeddings)
    if process_word_embeddings:
        model_config.tie_word_embeddings = False

    if qmodel_path:
        with transformers.modeling_utils.no_init_weights():
            model = LlamaForCausalLM(model_config)
        model = model.to(dtype=dtype)
        state_dict = load_state_dict(qmodel_path)
        msg = model.load_state_dict(state_dict, strict=False)
        print(
            "OBR_STANDALONE_LOAD_QMODEL "
            f"path={qmodel_path} "
            f"missing={len(msg.missing_keys)} "
            f"unexpected={len(msg.unexpected_keys)}",
            flush=True,
        )
    else:
        model = LlamaForCausalLM.from_pretrained(
            pretrained_model_name_or_path=config.model.input_model,
            config=model_config,
            torch_dtype=dtype,
            token=hf_token(),
            cache_dir=os.environ.get("HF_HOME"),
        )
        if process_word_embeddings:
            model.lm_head.weight.data = model.model.embed_tokens.weight.data.clone()

    model.eval()
    model.config.use_cache = False
    return model
