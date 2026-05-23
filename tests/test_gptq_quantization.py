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

    quantized, meta, _payload = quantize_weight_gptq(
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

    quantized, meta, _payload = quantize_weight_gptq(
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


def test_gptaq_update_matches_reference_loop() -> None:
    W = torch.tensor(
        [
            [-1.20, -0.35, 0.20, 0.95, 1.45, -1.80, 0.65],
            [0.10, 0.25, 0.35, 0.45, -0.55, -0.70, 0.85],
            [1.15, -0.15, -0.45, 0.75, -0.95, 0.55, 0.05],
        ],
        dtype=torch.float32,
    )
    H = torch.tensor(
        [
            [2.30, 0.12, -0.04, 0.07, 0.02, 0.00, 0.01],
            [0.12, 1.90, 0.09, -0.03, 0.05, 0.02, 0.00],
            [-0.04, 0.09, 2.10, 0.11, -0.02, 0.03, 0.04],
            [0.07, -0.03, 0.11, 2.40, 0.10, -0.05, 0.02],
            [0.02, 0.05, -0.02, 0.10, 1.80, 0.08, -0.03],
            [0.00, 0.02, 0.03, -0.05, 0.08, 2.20, 0.06],
            [0.01, 0.00, 0.04, 0.02, -0.03, 0.06, 2.00],
        ],
        dtype=torch.float32,
    )
    drift = torch.tensor(
        [
            [0.00, 0.05, -0.02, 0.01, 0.00, 0.03, -0.01],
            [0.02, -0.01, 0.03, 0.00, -0.04, 0.01, 0.02],
            [-0.03, 0.02, 0.00, 0.04, 0.01, -0.02, 0.00],
            [0.01, 0.00, -0.02, 0.02, 0.03, 0.00, -0.01],
            [0.00, -0.02, 0.01, 0.03, -0.01, 0.04, 0.02],
            [0.04, 0.01, 0.00, -0.03, 0.02, 0.00, 0.01],
            [-0.01, 0.03, 0.02, 0.00, -0.02, 0.01, 0.00],
        ],
        dtype=torch.float32,
    )

    quantizer = gptq_module._WeightQuantizer()
    quantizer.configure(bits=3, sym=True, mse=True, weight_groupsize=-1)
    quantizer.find_params(W)
    Hinv = gptq_module._inverse_hessian_cholesky(H, damp=0.02)
    gptaq_p1, _ = gptq_module._asymmetric_calibration_matrices(
        hessian=H,
        hessian_inverse_chol=Hinv,
        drift_cross=drift,
        alpha=0.25,
        rescomp_alpha=0.25,
        rescomp=False,
    )

    actual = gptq_module._gptq_quantize_with_params(
        W,
        quantizer=quantizer,
        hessian_inverse_chol=Hinv,
        blocksize=3,
        gptaq_p1=gptaq_p1,
    )

    reference_p = 0.25 * ((drift @ Hinv.T).triu(diagonal=1)) @ Hinv
    torch.testing.assert_close(gptaq_p1, reference_p)
    expected = _reference_gptaq_quantize(
        W,
        quantizer=quantizer,
        hessian_inverse_chol=Hinv,
        p=reference_p,
        blocksize=3,
    )
    torch.testing.assert_close(actual, expected)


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

    quantized, meta, _payload = quantize_weight_gptq(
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
    assert meta["asymmetric_calibration"]["rescomp_mode"] == "allw"
    assert meta["asymmetric_calibration"]["p2_norm"] > 0


def test_affine_quantizer_uses_round_after_zero_offset() -> None:
    quantizer = gptq_module._WeightQuantizer()
    quantizer.configure(bits=3, sym=False, weight_groupsize=-1)
    quantizer.scale = torch.tensor([[0.25]], dtype=torch.float32)
    quantizer.zero = torch.tensor([[0.4]], dtype=torch.float32)
    x = torch.tensor([[0.05, 0.20, 0.45, 1.80]], dtype=torch.float32)

    actual = quantizer.fake_quantize(x)
    q = torch.round(x / quantizer.scale + quantizer.zero).clamp(0, quantizer.maxq)
    expected = quantizer.scale * (q - quantizer.zero)

    torch.testing.assert_close(actual, expected)


def test_gptq_k_param_quantization_applies_llama_k_side_channels() -> None:
    torch.manual_seed(11)
    weight = torch.randn(3, 256, dtype=torch.float32)
    quantizer = gptq_module._WeightQuantizer()
    quantizer.configure(bits=3, sym=False, mse=False, weight_groupsize=32)
    quantizer.find_params(weight)
    scale_before = quantizer.scale.clone()
    zero_before = quantizer.zero.clone()

    info = gptq_module._apply_gptq_k_param_quantization(
        quantizer,
        weight,
        k_cfg={
            "gptq_scale_quantization": True,
            "scale_quantization": True,
            "superblock_size": 256,
        },
    )

    assert info["applied"] is True
    assert info["group_size"] == 32
    assert info["groups_per_super"] == 8
    assert quantizer.scale.shape == scale_before.shape
    assert quantizer.zero.shape == zero_before.shape
    assert torch.isfinite(quantizer.scale).all()
    assert torch.isfinite(quantizer.zero).all()
    assert not torch.equal(quantizer.scale, scale_before)
    quantized = quantizer.fake_quantize(weight)
    assert torch.isfinite(quantized).all()


def test_rescomp_update_matches_reference_allw_loop() -> None:
    torch.manual_seed(7)
    W = torch.randn(3, 8, dtype=torch.float32)
    A = torch.randn(8, 8, dtype=torch.float32)
    H = A @ A.T + 0.5 * torch.eye(8, dtype=torch.float32)
    drift = 0.03 * torch.randn(8, 8, dtype=torch.float32)

    quantizer = gptq_module._WeightQuantizer()
    quantizer.configure(bits=3, sym=True, mse=True, weight_groupsize=4)
    quantizer.find_params(W)
    Hinv = gptq_module._inverse_hessian_cholesky(H, damp=0.02)
    gptaq_p1, rescomp_p2 = gptq_module._asymmetric_calibration_matrices(
        hessian=H,
        hessian_inverse_chol=Hinv,
        drift_cross=drift,
        alpha=0.25,
        rescomp_alpha=0.25,
        rescomp=True,
    )

    actual = gptq_module._gptq_quantize_with_params(
        W,
        quantizer=quantizer,
        hessian_inverse_chol=Hinv,
        blocksize=5,
        gptaq_p1=gptaq_p1,
        rescomp_p2=rescomp_p2,
        original_weight=W,
        rescomp_mode="allw",
    )

    expected = _reference_rescomp_quantize(
        W,
        quantizer=quantizer,
        hessian_inverse_chol=Hinv,
        p=gptaq_p1,
        r=rescomp_p2,
        original_weight=W,
        blocksize=5,
        mode="allw",
    )
    torch.testing.assert_close(actual, expected)


def test_rescomp_auto_mode_matches_reference_policy() -> None:
    assert gptq_module._resolve_rescomp_update_mode("auto", 2) == "org"
    assert gptq_module._resolve_rescomp_update_mode("auto", 3) == "allw"
    assert gptq_module._resolve_rescomp_update_mode("reference", 4) == "allw"


def _reference_gptaq_quantize(
    W: torch.Tensor,
    *,
    quantizer: gptq_module._WeightQuantizer,
    hessian_inverse_chol: torch.Tensor,
    p: torch.Tensor,
    blocksize: int,
) -> torch.Tensor:
    columns = W.shape[1]
    row_count = W.shape[0]
    scale_matrix = gptq_module._rowwise_param_matrix(quantizer.scale, row_count, W.device)
    zero_matrix = gptq_module._rowwise_param_matrix(quantizer.zero, row_count, W.device)
    maxq = quantizer.maxq.to(W.device)

    Q = torch.zeros_like(W)
    W_work = W.clone()
    for i1 in range(0, columns, blocksize):
        i2 = min(i1 + blocksize, columns)
        count = i2 - i1
        W1 = W_work[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = hessian_inverse_chol[i1:i2, i1:i2]
        P1 = p[i1:i2, i1:i2]

        for i in range(count):
            col_idx = i1 + i
            w = W1[:, i].clone()
            d = Hinv1[i, i].clamp_min(1.0e-12)
            q = gptq_module._quantize_column_with_params(
                quantizer,
                w,
                col_idx,
                scale_matrix,
                zero_matrix,
                maxq,
            )
            Q1[:, i] = q
            err1 = (w - q) / d
            W1[:, i:] -= (
                err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                - w.unsqueeze(1).matmul(P1[i, i:].unsqueeze(0))
            )
            Err1[:, i] = err1

        Q[:, i1:i2] = Q1
        if i2 < columns:
            W_work[:, i2:] -= (
                Err1.matmul(hessian_inverse_chol[i1:i2, i2:])
                - W1.matmul(p[i1:i2, i2:])
            )
    return Q


def _reference_rescomp_quantize(
    W: torch.Tensor,
    *,
    quantizer: gptq_module._WeightQuantizer,
    hessian_inverse_chol: torch.Tensor,
    p: torch.Tensor,
    r: torch.Tensor,
    original_weight: torch.Tensor,
    blocksize: int,
    mode: str,
) -> torch.Tensor:
    columns = W.shape[1]
    row_count = W.shape[0]
    scale_matrix = gptq_module._rowwise_param_matrix(quantizer.scale, row_count, W.device)
    zero_matrix = gptq_module._rowwise_param_matrix(quantizer.zero, row_count, W.device)
    maxq = quantizer.maxq.to(W.device)

    Q = torch.zeros_like(W)
    W_work = W.clone()
    for i1 in range(0, columns, blocksize):
        i2 = min(i1 + blocksize, columns)
        count = i2 - i1
        W1 = W_work[:, i1:i2].clone()
        W_org1 = original_weight[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = hessian_inverse_chol[i1:i2, i1:i2]
        P1 = p[i1:i2, i1:i2]
        R1 = r[i1:i2, i1:i2]

        for i in range(count):
            col_idx = i1 + i
            w = W1[:, i].clone()
            d = Hinv1[i, i].clamp_min(1.0e-12)
            q = gptq_module._quantize_column_with_params(
                quantizer,
                w,
                col_idx,
                scale_matrix,
                zero_matrix,
                maxq,
            )
            Q1[:, i] = q
            err1 = (w - q) / d
            if mode == "allw":
                if i + 1 < count:
                    W1[:, i + 1 :] -= (
                        err1.unsqueeze(1).matmul(Hinv1[i, i + 1 :].unsqueeze(0))
                        - w.unsqueeze(1).matmul(P1[i, i + 1 :].unsqueeze(0))
                        - (W_org1[:, i] - w)
                        .unsqueeze(1)
                        .matmul(R1[i, i + 1 :].unsqueeze(0))
                    )
            else:
                W1[:, i:] -= (
                    err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                    - w.unsqueeze(1).matmul(P1[i, i:].unsqueeze(0))
                    - (W_org1[:, i] - w).unsqueeze(1).matmul(R1[i, i:].unsqueeze(0))
                )
            Err1[:, i] = err1

        Q[:, i1:i2] = Q1
        if i2 < columns:
            compensated = W1
            if mode == "allw":
                compensated = gptq_module._clamp_weight_block_to_quant_bounds(
                    W1,
                    quantizer=quantizer,
                    scale_matrix=scale_matrix,
                    zero_matrix=zero_matrix,
                    col_start=i1,
                    col_end=i2,
                )
            W_work[:, i2:] -= (
                Err1.matmul(hessian_inverse_chol[i1:i2, i2:])
                - compensated.matmul(p[i1:i2, i2:])
                - (W_org1 - compensated).matmul(r[i1:i2, i2:])
            )
    return Q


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
