from __future__ import annotations

import torch

import pipeline.quantization.gptq as gptq_module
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


class _SharedKvLayer(torch.nn.Module):
    def __init__(self, layer_idx: int, read_from: int | None = None) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.read_from = read_from
        self.mlp = _TinyMLP()
        self.saw_shared = False

    def forward(
        self,
        x: torch.Tensor,
        *,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        shared_kv_states: dict[int, torch.Tensor] | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        if position_embeddings is None:
            raise RuntimeError("position_embeddings must be replayed")
        if shared_kv_states is None:
            raise RuntimeError("shared_kv_states must be replayed")
        if use_cache:
            raise RuntimeError("use_cache must be disabled for replay")
        if self.read_from is not None:
            if self.read_from not in shared_kv_states:
                raise RuntimeError("shared_kv_states mutation was not carried across layers")
            x = x + 0.0 * shared_kv_states[self.read_from]
            self.saw_shared = True
        shared_kv_states[self.layer_idx] = x.detach()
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


class _SharedKvLanguageModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(8, 4)
        self.layers = torch.nn.ModuleList(
            [
                _SharedKvLayer(0),
                _SharedKvLayer(1, read_from=0),
            ]
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids % 8)
        position = torch.ones_like(x)
        shared_kv_states: dict[int, torch.Tensor] = {}
        for layer in self.layers:
            x = layer(
                x,
                position_embeddings=(position, position),
                shared_kv_states=shared_kv_states,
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


class _SharedKvModel(_TinyModel):
    def __init__(self) -> None:
        super().__init__()
        self.model.language_model = _SharedKvLanguageModel()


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


def test_quantize_weight_gptq_accepts_gptaq_variant() -> None:
    weight = torch.tensor(
        [
            [-1.0, -0.3, 0.2, 0.9, 1.5, -2.0, 0.7, 0.0],
            [0.1, 0.2, 0.3, 0.4, -0.5, -0.6, 0.7, 0.8],
        ],
        dtype=torch.float16,
    )
    hessian = torch.eye(weight.shape[1], dtype=torch.float32)
    hessian[0, 1] = 0.2
    hessian[1, 0] = 0.2
    qep_cross = torch.zeros_like(hessian)
    qep_cross[0, 1] = 0.25

    quantized, meta = quantize_weight_gptq(
        weight,
        hessian=hessian,
        qep_cross=qep_cross,
        samples=1,
        module_config={
            "weights_scheme": {"type": "int", "n_bit": 4, "symmetric": False},
            "weights_granularity": {"type": "block", "axis": 0, "block_size": 4},
        },
        blocksize=4,
        percdamp=0.01,
        mse=False,
        asym_cfg=gptq_module._AsymmetricCalibrationConfig(variant="gptaq", alpha=0.25),
    )

    assert quantized.shape == weight.shape
    assert torch.isfinite(quantized).all()
    assert meta["asymmetric_calibration"]["variant"] == "gptaq"
    assert meta["asymmetric_calibration"]["enabled"] is True
    assert meta["asymmetric_calibration"]["p1_norm"] > 0


def test_quantize_weight_gptq_accepts_rescomp_variant() -> None:
    weight = torch.tensor(
        [
            [-1.0, -0.3, 0.2, 0.9, 1.5, -2.0, 0.7, 0.0],
            [0.1, 0.2, 0.3, 0.4, -0.5, -0.6, 0.7, 0.8],
        ],
        dtype=torch.float16,
    )
    hessian = torch.eye(weight.shape[1], dtype=torch.float32)
    hessian[0, 1] = 0.2
    hessian[1, 0] = 0.2
    qep_cross = torch.zeros_like(hessian)

    quantized, meta = quantize_weight_gptq(
        weight,
        hessian=hessian,
        qep_cross=qep_cross,
        samples=1,
        module_config={
            "weights_scheme": {"type": "int", "n_bit": 4, "symmetric": False},
            "weights_granularity": {"type": "block", "axis": 0, "block_size": 4},
        },
        blocksize=4,
        percdamp=0.01,
        mse=False,
        asym_cfg=gptq_module._AsymmetricCalibrationConfig(
            variant="gptaq_rescomp",
            alpha=0.25,
            rescomp_alpha=0.25,
        ),
    )

    assert quantized.shape == weight.shape
    assert torch.isfinite(quantized).all()
    assert meta["asymmetric_calibration"]["variant"] == "gptaq_rescomp"
    assert meta["asymmetric_calibration"]["rescomp_enabled"] is True
    assert meta["asymmetric_calibration"]["p2_norm"] > 0


def test_hessian_aggregation_modes_are_distinct() -> None:
    assert gptq_module._resolve_hessian_aggregation("uniform") == "token"
    assert gptq_module._resolve_hessian_aggregation("sample_mean") == "maca"
    assert gptq_module._resolve_hessian_aggregation("fisher_emp") == "fisher_emp"
    assert gptq_module._resolve_hessian_aggregation("fisher") == "fisher_emp"
    assert gptq_module._resolve_hessian_aggregation("true_fisher") == "fisher_true"
    assert gptq_module._resolve_hessian_aggregation("fisher_emp_maca") == "fisher_emp_maca"
    assert gptq_module._resolve_asymmetric_calibration_config({}).variant == "gptq"
    assert gptq_module._resolve_asymmetric_calibration_config({"variant": "gptaq"}).variant == "gptaq"
    assert (
        gptq_module._resolve_asymmetric_calibration_config({"variant": "rescomp"}).variant
        == "gptaq_rescomp"
    )


def test_second_order_stats_separate_pure_fisher_from_maca_product() -> None:
    flat = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 0.0]])
    weights = torch.tensor([1.0, 2.0, 0.0])

    pure = gptq_module._HessianStats()
    gptq_module._accumulate_second_order_stats(
        pure,
        flat,
        target_flat=None,
        token_weights=weights,
        token_weight_normalizer=2.0,
        hessian_device="cpu",
        hessian_aggregation="fisher_emp",
    )

    maca_product = gptq_module._HessianStats()
    gptq_module._accumulate_second_order_stats(
        maca_product,
        flat,
        target_flat=None,
        token_weights=weights,
        token_weight_normalizer=2.0,
        hessian_device="cpu",
        hessian_aggregation="fisher_emp_maca",
    )

    torch.testing.assert_close(pure.hessian / pure.samples, torch.diag(torch.tensor([0.5, 4.0])))
    torch.testing.assert_close(
        maca_product.hessian / maca_product.samples,
        torch.diag(torch.tensor([1.0 / 3.0, 8.0 / 3.0])),
    )


def test_true_scalar_token_weights_ignore_masked_next_tokens() -> None:
    labels = torch.tensor([[1, 2, -100, 4]])
    shift_logits = torch.zeros(1, 3, 5)

    weights = gptq_module._true_scalar_token_weights(labels, shift_logits)

    assert weights.shape == (4,)
    assert gptq_module._next_token_valid_count(labels) == 2.0
    torch.testing.assert_close(weights, torch.tensor([0.8, 0.0, 0.8, 0.0]))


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


def test_empirical_fisher_uses_single_prepass_for_token_weights() -> None:
    model = _TinyModel()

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
                "hessian_aggregation": "fisher_emp",
            },
        },
        calibration_batches=[{"input_ids": torch.tensor([[0, 1, 2, 3]])}],
        device="cpu",
    )

    assert meta["gptq"]["empirical_fisher_backward_passes"] == 1
    assert meta["gptq"]["hessian_layer_forwards"] == 2
    assert meta["gptq"]["propagation_layer_forwards"] == 1
    assert model.lm_head.forward_count == 1
    records = {record["name"]: record for record in meta["gptq"]["modules"]}
    assert records["model.language_model.layers.0.mlp.up_proj"]["samples"] > 0
    assert records["model.language_model.layers.0.mlp.down_proj"]["samples"] > 0


def test_run_gptq_quantization_gptaq_collects_reference_inputs() -> None:
    model = _TinyModel()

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
                "variant": "gptaq",
            },
        },
        calibration_batches=[{"input_ids": torch.tensor([[0, 1, 2, 3]])}],
        device="cpu",
    )

    assert meta["gptq"]["qep"]["enabled"] is False
    assert meta["gptq"]["qep"]["reference_layer_forwards"] == 0
    assert meta["gptq"]["asymmetric_calibration"]["variant"] == "gptaq"
    assert meta["gptq"]["asymmetric_calibration"]["reference_layer_forwards"] == 2
    records = {record["name"]: record for record in meta["gptq"]["modules"]}
    assert records["model.language_model.layers.0.mlp.up_proj"]["asymmetric_calibration"]["enabled"] is True
    assert records["model.language_model.layers.0.mlp.down_proj"]["asymmetric_calibration"]["enabled"] is True


def test_true_fisher_uses_single_prepass_for_token_weights() -> None:
    model = _TinyModel()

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
                "hessian_aggregation": "fisher_true",
            },
        },
        calibration_batches=[{"input_ids": torch.tensor([[0, 1, 2, 3]])}],
        device="cpu",
    )

    assert meta["gptq"]["true_fisher_forward_passes"] == 1
    assert meta["gptq"]["empirical_fisher_backward_passes"] == 0
    assert meta["gptq"]["hessian_layer_forwards"] == 2
    assert meta["gptq"]["propagation_layer_forwards"] == 1
    assert model.lm_head.forward_count == 1
    records = {record["name"]: record for record in meta["gptq"]["modules"]}
    assert records["model.language_model.layers.0.mlp.up_proj"]["samples"] > 0
    assert records["model.language_model.layers.0.mlp.down_proj"]["samples"] > 0


def test_run_gptq_quantization_can_use_llama_k_rtn_backend(monkeypatch) -> None:
    model = _TinyModel()
    calls: list[dict[str, object]] = []

    def fake_quantize_weight_llama_k(
        weight,
        *,
        n_bit,
        block_size,
        symmetric,
        importance,
        n_steps,
        scale_quantization,
        superblock_size,
        row_chunk_size,
        weight_mode,
    ):
        calls.append(
            {
                "shape": tuple(weight.shape),
                "n_bit": n_bit,
                "block_size": block_size,
                "symmetric": symmetric,
                "importance": importance,
                "n_steps": n_steps,
                "scale_quantization": scale_quantization,
                "superblock_size": superblock_size,
                "row_chunk_size": row_chunk_size,
                "weight_mode": weight_mode,
            }
        )
        return weight + 0.125

    monkeypatch.setattr(gptq_module, "quantize_weight_llama_k", fake_quantize_weight_llama_k)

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
                "rtn_backend": "llama_k",
            },
            "k_quant": {
                "n_steps": 3,
                "scale_quantization": False,
                "superblock_size": 8,
                "row_chunk_size": 2,
                "weight_mode": "uniform",
            },
        },
        calibration_batches=[{"input_ids": torch.tensor([[0, 1, 2, 3]])}],
        device="cpu",
    )

    assert len(calls) == 3
    assert all(call["importance"] is None for call in calls)
    assert all(call["n_steps"] == 3 for call in calls)
    assert all(call["scale_quantization"] is False for call in calls)
    assert all(call["row_chunk_size"] == 2 for call in calls)
    assert all(call["weight_mode"] == "uniform" for call in calls)
    assert meta["gptq"]["rtn_backend"] == "llama_k"
    assert meta["gptq"]["llama_k_rtn"]["n_steps"] == 3
    records = {record["name"]: record for record in meta["gptq"]["modules"]}
    assert records["model.language_model.embed_tokens"]["method"] == "rtn_fallback"
    assert records["model.language_model.embed_tokens"]["rtn_backend"] == "llama_k"
    assert records["model.language_model.layers.0.mlp.up_proj"]["method"] == "gptq"
    assert records["model.language_model.layers.0.mlp.up_proj"]["rtn_backend"] == "llama_k"


def test_run_gptq_quantization_can_use_llama_k_for_fallback_only(monkeypatch) -> None:
    model = _TinyModel()
    calls: list[dict[str, object]] = []

    def fake_quantize_weight_llama_k(
        weight,
        *,
        n_bit,
        block_size,
        symmetric,
        importance,
        n_steps,
        scale_quantization,
        superblock_size,
        row_chunk_size,
        weight_mode,
    ):
        calls.append(
            {
                "shape": tuple(weight.shape),
                "n_bit": n_bit,
                "block_size": block_size,
                "symmetric": symmetric,
                "importance": importance,
                "n_steps": n_steps,
                "scale_quantization": scale_quantization,
                "superblock_size": superblock_size,
                "row_chunk_size": row_chunk_size,
                "weight_mode": weight_mode,
            }
        )
        return weight + 0.125

    monkeypatch.setattr(gptq_module, "quantize_weight_llama_k", fake_quantize_weight_llama_k)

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
                "fallback_rtn_backend": "llama_k",
            },
            "k_quant": {
                "n_steps": 3,
                "scale_quantization": False,
                "row_chunk_size": 2,
                "weight_mode": "uniform",
            },
        },
        calibration_batches=[{"input_ids": torch.tensor([[0, 1, 2, 3]])}],
        device="cpu",
    )

    assert len(calls) == 1
    assert meta["gptq"]["rtn_backend"] == "native"
    assert meta["gptq"]["fallback_rtn_backend"] == "llama_k"
    assert meta["gptq"]["llama_k_rtn"]["n_steps"] == 3
    records = {record["name"]: record for record in meta["gptq"]["modules"]}
    assert records["model.language_model.embed_tokens"]["method"] == "rtn_fallback"
    assert records["model.language_model.embed_tokens"]["rtn_backend"] == "llama_k"
    assert records["model.language_model.layers.0.mlp.up_proj"]["method"] == "gptq"
    assert records["model.language_model.layers.0.mlp.up_proj"]["rtn_backend"] == "native"


def test_run_gptq_quantization_carries_mutable_shared_kv_between_layers() -> None:
    model = _SharedKvModel()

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

    assert meta["gptq"]["quantized_modules"] == 5
    assert model.model.language_model.layers[1].saw_shared is True
