from __future__ import annotations

import torch

from pipeline.quantization.gptq import quantize_weight_gptq, run_gptq_quantization


class _CountingLinear(torch.nn.Linear):
    def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.forward_count = 0

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        self.forward_count += 1
        return super().forward(input)


class _TinyMLP(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.up_proj = torch.nn.Linear(4, 4, bias=False)
        self.down_proj = torch.nn.Linear(4, 4, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.relu(self.up_proj(x))) + x


class _TinyLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = _TinyMLP()

    def forward(
        self,
        x: torch.Tensor,
        *,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        past_key_value: object | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        if position_embeddings is None:
            raise RuntimeError("position_embeddings must be replayed")
        if past_key_value is not None:
            raise RuntimeError("past_key_value must not be replayed")
        if use_cache:
            raise RuntimeError("use_cache must be disabled for replay")
        return self.mlp(x + 0.0 * position_embeddings[0])


class _TinyLanguageModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(8, 4)
        self.layers = torch.nn.ModuleList([_TinyLayer()])

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids % 8)
        position = torch.ones_like(x)
        fake_cache = {"mutable": []}
        for layer in self.layers:
            x = layer(
                x,
                position_embeddings=(position, position),
                past_key_value=fake_cache,
                use_cache=True,
            )
        return x


class _TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = _TinyLanguageModel()
        self.lm_head = _CountingLinear(4, 8, bias=False)
        self.config = type("Config", (), {"tie_word_embeddings": False, "use_cache": True})()

    def forward(self, input_ids: torch.Tensor, **_kwargs):
        hidden = self.model.language_model(input_ids)
        return {"logits": self.lm_head(hidden)}


def test_quantize_weight_gptq_preserves_shape_and_dtype() -> None:
    weight = torch.tensor(
        [
            [-1.0, -0.3, 0.2, 0.9, 1.5, -2.0, 0.7, 0.0],
            [0.1, 0.2, 0.3, 0.4, -0.5, -0.6, 0.7, 0.8],
        ],
        dtype=torch.float16,
    )
    hessian = torch.eye(weight.shape[1], dtype=torch.float32)

    quantized, meta = quantize_weight_gptq(
        weight,
        hessian=hessian,
        samples=1,
        module_config={
            "weights_scheme": {"type": "int", "n_bit": 4, "symmetric": False},
            "weights_granularity": {"type": "block", "axis": 0, "block_size": 4},
        },
        blocksize=4,
        percdamp=0.01,
        mse=False,
    )

    assert quantized.shape == weight.shape
    assert quantized.dtype == weight.dtype
    assert torch.isfinite(quantized).all()
    assert meta["n_bit"] == 4
    assert meta["block_size"] == 4


def test_run_gptq_quantization_quantizes_layerwise_and_rtn_extras() -> None:
    model = _TinyModel()
    embed_before = model.model.language_model.embed_tokens.weight.detach().clone()
    up_before = model.model.language_model.layers[0].mlp.up_proj.weight.detach().clone()
    down_before = model.model.language_model.layers[0].mlp.down_proj.weight.detach().clone()

    _quantized_model, meta = run_gptq_quantization(
        model=model,
        config={
            "backend": "torch",
            "method": "gptq",
            "exclude_lm_head": True,
            "include_module_patterns": ["model.language_model.*"],
            "extra_weight_module_patterns": ["model.language_model.embed_tokens"],
            "weights": {
                "type": "int",
                "n_bit": 4,
                "symmetric": False,
                "granularity": {"type": "block", "axis": 0, "block_size": 4},
            },
            "gptq": {
                "blocksize": 4,
                "percdamp": 0.01,
                "hessian_device": "cpu",
                "cache_device": "cpu",
                "sequential_groups": True,
            },
        },
        calibration_batches=[{"input_ids": torch.tensor([[0, 1, 2, 3]])}],
        device="cpu",
    )

    assert meta["backend"] == "torch"
    assert meta["method"] == "gptq"
    assert meta["gptq"]["quantized_modules"] == 3
    assert meta["gptq"]["calibration_mode"] == "decoder_layer_cache"
    assert meta["gptq"]["initial_decoder_input_captures"] == 1
    assert meta["gptq"]["hessian_layer_forwards"] == 2
    assert meta["gptq"]["propagation_layer_forwards"] == 1
    assert model.config.use_cache is True
    methods = {record["name"]: record["method"] for record in meta["gptq"]["modules"]}
    assert methods["model.language_model.embed_tokens"] == "rtn_fallback"
    assert methods["model.language_model.layers.0.mlp.up_proj"] == "gptq"
    assert methods["model.language_model.layers.0.mlp.down_proj"] == "gptq"
    assert model.lm_head.forward_count == 0
    assert not torch.equal(model.model.language_model.embed_tokens.weight, embed_before)
    assert not torch.equal(model.model.language_model.layers[0].mlp.up_proj.weight, up_before)
    assert not torch.equal(model.model.language_model.layers[0].mlp.down_proj.weight, down_before)
