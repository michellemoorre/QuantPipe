#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import time
import uuid
from collections.abc import Mapping
from typing import Any

import torch
import transformers
import uvicorn
from huggingface_hub import get_token as hf_get_token
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from transformers import AutoModelForCausalLM, AutoTokenizer

from pipeline.steps.load import (
    _load_hf_model,
    _maybe_load_checkpoint,
    _resolve_hf_tokens,
    _resolve_model_loader_class,
    _resolve_processor_mode,
)


def main() -> None:
    args = parse_args()
    server = CheckpointOpenAIServer(args)
    app = Starlette(
        routes=[
            Route("/v1/models", server.models, methods=["GET"]),
            Route("/v1/chat/completions", server.chat_completions, methods=["POST"]),
        ]
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve an HF causal LM checkpoint through a tiny OpenAI-compatible API."
    )
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--model-id", default="google/gemma-4-E2B-it")
    parser.add_argument("--served-model-name", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8009)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--processor", default="auto")
    parser.add_argument("--model-class", default="")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--log-level", default="info")
    return parser.parse_args()


class CheckpointOpenAIServer:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.device = torch.device(args.device)
        dtype = getattr(torch, args.dtype)
        processor_mode = _resolve_processor_mode(args.processor)
        model_loader_cls = _resolve_model_loader_class(
            transformers_module=transformers,
            model_class_name=args.model_class or None,
            default_class=AutoModelForCausalLM,
        )
        tokens = _resolve_hf_tokens({}, env=os.environ, cached_token=hf_get_token())
        model_inputs, model, _ = _load_hf_model(
            hf_id=args.model_id,
            dtype=dtype,
            tokens=tokens,
            auto_tokenizer_cls=AutoTokenizer,
            auto_processor_cls=getattr(transformers, "AutoProcessor", None),
            processor_mode=processor_mode,
            model_loader_cls=model_loader_cls,
        )
        checkpoint_meta = _maybe_load_checkpoint(
            model=model,
            config={
                "checkpoint": {
                    "path": args.checkpoint_path,
                    "strict": bool(args.strict),
                }
            },
        )
        print(f"checkpoint loaded: {checkpoint_meta}", flush=True)
        model.eval()
        model.to(self.device)
        self.model = model
        self.tokenizer = model_inputs["tokenizer"]
        self.processor = model_inputs.get("processor")

    async def models(self, _request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": self.args.served_model_name,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "torsionquant",
                    }
                ],
            }
        )

    async def chat_completions(self, request: Request) -> JSONResponse:
        payload = await request.json()
        messages = normalize_messages(payload.get("messages") or [])
        max_tokens = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or 256)
        max_tokens = max(1, min(max_tokens, 4096))
        temperature = float(payload.get("temperature") if payload.get("temperature") is not None else 0.0)
        top_p = float(payload.get("top_p") if payload.get("top_p") is not None else 1.0)
        stop = payload.get("stop")

        input_ids, attention_mask = self.render_messages(messages)
        input_len = int(input_ids.shape[-1])
        if input_len > self.args.max_model_len:
            input_ids = input_ids[:, -self.args.max_model_len :]
            attention_mask = attention_mask[:, -self.args.max_model_len :] if attention_mask is not None else None
            input_len = int(input_ids.shape[-1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if attention_mask is not None:
            gen_kwargs["attention_mask"] = attention_mask
        if temperature > 0.0:
            gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
        else:
            gen_kwargs["do_sample"] = False

        with torch.inference_mode():
            output_ids = self.model.generate(input_ids=input_ids, **gen_kwargs)
        new_ids = output_ids[0, input_len:]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        text = apply_stop(text, stop)
        prompt_tokens = int(input_ids.numel())
        completion_tokens = int(new_ids.numel())
        return JSONResponse(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": self.args.served_model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
        )

    def render_messages(self, messages: list[dict[str, str]]) -> tuple[torch.Tensor, torch.Tensor | None]:
        template_owner = (
            self.processor
            if self.processor is not None and hasattr(self.processor, "apply_chat_template")
            else self.tokenizer
        )
        rendered = template_owner.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        attention_mask = None
        if isinstance(rendered, Mapping):
            attention_mask = rendered.get("attention_mask")
            rendered = rendered.get("input_ids")
        if not torch.is_tensor(rendered):
            rendered = torch.tensor(rendered, dtype=torch.long)
        if rendered.ndim == 1:
            rendered = rendered.unsqueeze(0)
        rendered = rendered.to(self.device)
        if attention_mask is not None:
            if not torch.is_tensor(attention_mask):
                attention_mask = torch.tensor(attention_mask, dtype=torch.long)
            if attention_mask.ndim == 1:
                attention_mask = attention_mask.unsqueeze(0)
            attention_mask = attention_mask.to(self.device)
        return rendered, attention_mask


def normalize_messages(messages: list[Any]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        role = str(message.get("role") or "user")
        content = message.get("content") or ""
        out.append({"role": role, "content": normalize_content(content)})
    return out


def normalize_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and item.get("type") in {"text", "input_text"}:
                parts.append(str(item.get("text") or ""))
        return "\n".join(part for part in parts if part)
    return str(content)


def apply_stop(text: str, stop: Any) -> str:
    stops: list[str] = []
    if isinstance(stop, str):
        stops = [stop]
    elif isinstance(stop, list):
        stops = [str(item) for item in stop if item is not None]
    first = len(text)
    for marker in stops:
        if not marker:
            continue
        index = text.find(marker)
        if index >= 0:
            first = min(first, index)
    return text[:first]


if __name__ == "__main__":
    main()
