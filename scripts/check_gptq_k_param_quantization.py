from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pipeline.quantization.gptq as gptq_module
from pipeline.quantization.gptq import quantize_weight_gptq


def _check_affine_zero_offset_rounding() -> None:
    quantizer = gptq_module._WeightQuantizer()
    quantizer.configure(bits=3, sym=False, weight_groupsize=-1)
    quantizer.scale = torch.tensor([[0.25]], dtype=torch.float32)
    quantizer.zero = torch.tensor([[0.4]], dtype=torch.float32)
    x = torch.tensor([[0.05, 0.20, 0.45, 1.80]], dtype=torch.float32)

    actual = quantizer.fake_quantize(x)
    q = torch.round(x / quantizer.scale + quantizer.zero).clamp(0, quantizer.maxq)
    expected = quantizer.scale * (q - quantizer.zero)
    torch.testing.assert_close(actual, expected)


def _check_k_param_quantization_applies() -> None:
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
    assert not torch.equal(quantizer.zero, zero_before)
    quantized = quantizer.fake_quantize(weight)
    assert torch.isfinite(quantized).all()


def _check_full_gptq_metadata_path() -> None:
    torch.manual_seed(13)
    weight = torch.randn(4, 256, dtype=torch.float16)
    hessian = torch.eye(weight.shape[1], dtype=torch.float32)

    quantized, meta, _payload = quantize_weight_gptq(
        weight,
        hessian=hessian,
        samples=1,
        module_config={
            "weights_scheme": {"type": "int", "n_bit": 3, "symmetric": False},
            "weights_granularity": {"type": "block", "axis": 0, "block_size": 32},
        },
        blocksize=64,
        percdamp=0.01,
        mse=False,
        k_cfg={
            "gptq_scale_quantization": True,
            "scale_quantization": True,
            "superblock_size": 256,
        },
    )

    assert quantized.shape == weight.shape
    assert quantized.dtype == weight.dtype
    assert torch.isfinite(quantized).all()
    info = meta["gptq_param_quantization"]
    assert info["enabled"] is True
    assert info["applied"] is True
    assert info["group_size"] == 32
    assert info["groups_per_super"] == 8


def _check_obr_quant_correction_path() -> None:
    torch.manual_seed(17)
    weight = torch.randn(4, 256, dtype=torch.float16)
    hessian = torch.eye(weight.shape[1], dtype=torch.float32)
    hessian[0, 32] = 0.15
    hessian[32, 0] = 0.15

    quantized, meta, _payload = quantize_weight_gptq(
        weight,
        hessian=hessian,
        samples=1,
        module_config={
            "weights_scheme": {"type": "int", "n_bit": 3, "symmetric": False},
            "weights_granularity": {"type": "block", "axis": 0, "block_size": 32},
        },
        blocksize=64,
        percdamp=0.01,
        mse=False,
        k_cfg={
            "gptq_scale_quantization": True,
            "scale_quantization": True,
            "superblock_size": 256,
        },
        obr_quant_cfg=gptq_module._OBRQuantCorrectionConfig(
            enabled=True,
            alpha=0.5,
            beta=0.5,
            sweeps=1,
            sign="auto",
        ),
    )

    assert quantized.shape == weight.shape
    assert torch.isfinite(quantized).all()
    info = meta["obr_quant_correction"]
    assert info["enabled"] is True
    assert info["applied"] is True
    assert info["attempted_sweeps"] == 1
    assert info["relative_objective"] <= 1.0 + 1.0e-6


def _check_obr_quant_order_path() -> None:
    torch.manual_seed(19)
    weight = torch.randn(4, 256, dtype=torch.float16)
    hessian = torch.eye(weight.shape[1], dtype=torch.float32)
    hessian[0, 32] = 0.15
    hessian[32, 0] = 0.15

    quantized, meta, _payload = quantize_weight_gptq(
        weight,
        hessian=hessian,
        samples=1,
        module_config={
            "weights_scheme": {"type": "int", "n_bit": 3, "symmetric": False},
            "weights_granularity": {"type": "block", "axis": 0, "block_size": 32},
        },
        blocksize=64,
        percdamp=0.01,
        mse=False,
        qep_cfg=gptq_module._QEPConfig(alpha=0.5),
        qep_cross=hessian.clone(),
        k_cfg={
            "gptq_scale_quantization": True,
            "scale_quantization": True,
            "superblock_size": 256,
        },
        obr_order_cfg=gptq_module._OBRQuantOrderConfig(
            enabled=True,
            alpha=0.5,
            selection="hessian_error",
            direction="high_first",
        ),
    )

    assert quantized.shape == weight.shape
    assert quantized.dtype == weight.dtype
    assert torch.isfinite(quantized).all()
    info = meta["obr_quant_order"]
    assert info["enabled"] is True
    assert info["applied"] is True
    assert info["group_size"] == 32
    assert info["groups_per_super"] == 8
    assert info["evict_groups_total"] == 4
    assert info["retain_groups_total"] == 4


def main() -> None:
    _check_affine_zero_offset_rounding()
    _check_k_param_quantization_applies()
    _check_full_gptq_metadata_path()
    _check_obr_quant_correction_path()
    _check_obr_quant_order_path()
    print("GPTQ k-param quantization smoke passed")


if __name__ == "__main__":
    main()
