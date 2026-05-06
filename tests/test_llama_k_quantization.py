from __future__ import annotations

import torch

import pipeline.quantization.llama_k as llama_k_module
from pipeline.quantization.llama_k import (
    collect_input_imatrix,
    quantize_weight_llama_k,
    run_llama_k_quantization,
)


class _TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(4, 3, bias=False)
        self.config = type("Config", (), {"tie_word_embeddings": False})()

    def forward(self, input_ids: torch.Tensor, **_kwargs):
        x = torch.nn.functional.one_hot(input_ids % 4, num_classes=4).to(self.proj.weight.dtype)
        return {"logits": self.proj(x)}


class _TinyEmbeddingLike(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(4, 4))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.embedding(input_ids % 4, self.weight)


class _TinyModelWithExtraWeight(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.extra = _TinyEmbeddingLike()
        self.proj = torch.nn.Linear(4, 3, bias=False)
        self.config = type("Config", (), {"tie_word_embeddings": False})()

    def forward(self, input_ids: torch.Tensor, **_kwargs):
        return {"logits": self.proj(self.extra(input_ids))}


def test_quantize_weight_llama_k_preserves_shape_and_dtype() -> None:
    weight = torch.tensor(
        [
            [-1.0, -0.3, 0.2, 0.9, 1.5, -2.0, 0.7, 0.0],
            [0.1, 0.2, 0.3, 0.4, -0.5, -0.6, 0.7, 0.8],
        ],
        dtype=torch.float16,
    )
    importance = torch.linspace(1.0, 2.0, weight.shape[1])

    quantized = quantize_weight_llama_k(
        weight,
        n_bit=4,
        block_size=4,
        symmetric=False,
        importance=importance,
        n_steps=2,
        scale_quantization=True,
        superblock_size=8,
        row_chunk_size=1,
    )

    assert quantized.shape == weight.shape
    assert quantized.dtype == weight.dtype
    assert torch.isfinite(quantized).all()


def test_quantize_weight_llama_k_ignores_superblock_when_scale_quantization_disabled() -> None:
    weight = torch.tensor(
        [
            [-1.0, -0.3, 0.2, 0.9, 1.5, -2.0, 0.7, 0.0],
            [0.1, 0.2, 0.3, 0.4, -0.5, -0.6, 0.7, 0.8],
        ],
        dtype=torch.float16,
    )

    quantized = quantize_weight_llama_k(
        weight,
        n_bit=4,
        block_size=4,
        symmetric=False,
        importance=None,
        n_steps=2,
        scale_quantization=False,
        superblock_size=7,
        row_chunk_size=1,
    )

    assert quantized.shape == weight.shape
    assert quantized.dtype == weight.dtype
    assert torch.isfinite(quantized).all()


def test_collect_input_imatrix_accumulates_per_input_channel() -> None:
    model = _TinyModel()
    batches = [{"input_ids": torch.tensor([[0, 1, 2, 3]])}]

    imatrix, meta = collect_input_imatrix(
        model=model,
        modules={"proj": model.proj},
        calibration_batches=batches,
        device="cpu",
    )

    assert meta["collected_count"] == 1
    assert "proj" in imatrix
    assert imatrix["proj"].shape == (4,)
    assert torch.allclose(imatrix["proj"], torch.ones(4) / 4)


def test_run_llama_k_quantization_supports_materialized_no_imatrix() -> None:
    model = _TinyModel()
    original = model.proj.weight.detach().clone()

    quantized_model, meta = run_llama_k_quantization(
        model=model,
        config={
            "backend": "torch",
            "method": "llama_k",
            "exclude_lm_head": True,
            "weights": {
                "type": "int",
                "n_bit": 4,
                "symmetric": False,
                "granularity": {"type": "block", "axis": 0, "block_size": 4},
            },
            "imatrix": {"enabled": False},
            "k_quant": {
                "n_steps": 2,
                "scale_quantization": True,
                "superblock_size": 8,
                "row_chunk_size": 2,
            },
        },
        calibration_batches=[],
        device="cpu",
    )

    assert quantized_model is model
    assert meta["backend"] == "torch"
    assert meta["method"] == "llama_k"
    assert meta["k_quant"]["quantized_modules"] == 1
    assert not torch.equal(model.proj.weight, original)


def test_run_llama_k_quantization_can_include_extra_2d_weight_modules() -> None:
    model = _TinyModelWithExtraWeight()
    original_extra = model.extra.weight.detach().clone()

    _quantized_model, meta = run_llama_k_quantization(
        model=model,
        config={
            "backend": "torch",
            "method": "llama_k",
            "extra_weight_module_patterns": ["extra"],
            "weights": {
                "type": "int",
                "n_bit": 4,
                "symmetric": False,
                "granularity": {"type": "block", "axis": 0, "block_size": 4},
            },
            "imatrix": {"enabled": True},
            "k_quant": {
                "n_steps": 2,
                "scale_quantization": True,
                "superblock_size": 4,
                "row_chunk_size": 2,
            },
        },
        calibration_batches=[{"input_ids": torch.tensor([[0, 1, 2, 3]])}],
        device="cpu",
    )

    records = {record["name"]: record for record in meta["k_quant"]["modules"]}
    assert set(records) == {"extra", "proj"}
    assert records["extra"]["used_imatrix"] is False
    assert records["proj"]["used_imatrix"] is True
    assert not torch.equal(model.extra.weight, original_extra)


def test_run_llama_k_quantization_applies_awq_preconditioner(monkeypatch) -> None:
    model = _TinyModel()
    with torch.no_grad():
        model.proj.weight.copy_(
            torch.tensor(
                [
                    [1.0, 2.0, 3.0, 4.0],
                    [-1.0, -2.0, -3.0, -4.0],
                    [0.5, -0.5, 1.5, -1.5],
                ]
            )
        )
    original = model.proj.weight.detach().clone()
    awq_scale = torch.tensor([2.0, 4.0, 1.0, 0.5])
    captured: dict[str, torch.Tensor] = {}

    def fake_collect_awq_preconditioner(**_kwargs):
        return {"proj": awq_scale}, {
            "enabled": True,
            "method": "awq",
            "module_count": 1,
            "collected_count": 1,
        }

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
        del n_bit, block_size, symmetric, n_steps, scale_quantization, superblock_size, row_chunk_size, weight_mode
        captured["weight"] = weight.detach().clone()
        captured["importance"] = importance.detach().clone()
        return weight + 1.0

    monkeypatch.setattr(
        llama_k_module,
        "_collect_awq_preconditioner",
        fake_collect_awq_preconditioner,
    )
    monkeypatch.setattr(
        llama_k_module,
        "quantize_weight_llama_k",
        fake_quantize_weight_llama_k,
    )

    _quantized_model, meta = run_llama_k_quantization(
        model=model,
        config={
            "backend": "torch",
            "method": "llama_k",
            "weights": {
                "type": "int",
                "n_bit": 4,
                "symmetric": False,
                "granularity": {"type": "block", "axis": 0, "block_size": 4},
            },
            "imatrix": {"enabled": True},
            "preconditioner": {"method": "awq"},
            "k_quant": {
                "n_steps": 2,
                "scale_quantization": True,
                "superblock_size": 4,
                "row_chunk_size": 2,
            },
        },
        calibration_batches=[{"input_ids": torch.tensor([[0, 1, 2, 3]])}],
        device="cpu",
    )

    assert torch.allclose(captured["weight"], original * awq_scale.view(1, -1))
    assert torch.allclose(
        captured["importance"],
        (torch.ones(4) / 4.0) / awq_scale.square(),
    )
    assert torch.allclose(
        model.proj.weight,
        (original * awq_scale.view(1, -1) + 1.0) / awq_scale.view(1, -1),
    )
    records = {record["name"]: record for record in meta["k_quant"]["modules"]}
    assert records["proj"]["awq_preconditioned"] is True
    assert meta["preconditioner"]["method"] == "awq"
