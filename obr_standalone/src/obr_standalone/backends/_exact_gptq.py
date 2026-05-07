# coding=utf-8
"""No-host-sync final GPTQ helpers for the standalone exact OBR backend."""

from __future__ import annotations

import torch

from ..obr_math import resolve_obr_gptq_boundary
from ._exact_quantizer_no_sync import fake_quantize_no_sync


def _maxq_on_device(quantizer, device):
    maxq = quantizer.maxq
    return maxq.to(device) if torch.is_tensor(maxq) else maxq


def _rowwise_param_matrix(param, row_count: int, device):
    param = param.to(device)
    if param.numel() == 1:
        return param.reshape(1, 1).expand(row_count, 1)
    return param.reshape(row_count, -1)


def _column_param(param_matrix, col_idx: int):
    if param_matrix.shape[1] == 1:
        return param_matrix[:, 0]
    return param_matrix[:, col_idx]


def _columns_param(param_matrix, column_slice):
    if param_matrix.shape[1] == 1:
        return param_matrix.expand(-1, column_slice.stop - column_slice.start)
    return param_matrix[:, column_slice]


def _quantize_column_with_params(quantizer, w, col_idx: int, scale_matrix, zero_matrix, maxq):
    x_dtype = w.dtype
    scale = _column_param(scale_matrix, col_idx)

    if quantizer.sym:
        q = torch.clamp(torch.round(w / scale), -(maxq + 1), maxq)
        return (scale * q).to(x_dtype)

    zero = _column_param(zero_matrix, col_idx)
    q = torch.clamp(torch.round(w / scale) + zero, 0, maxq)
    return (scale * (q - zero)).to(x_dtype)


def _quantize_columns_with_params(quantizer, x, column_slice, scale_matrix, zero_matrix, maxq):
    x_dtype = x.dtype
    scale = _columns_param(scale_matrix, column_slice)

    if quantizer.sym:
        q = torch.clamp(torch.round(x / scale), -(maxq + 1), maxq)
        return (scale * q).to(x_dtype)

    zero = _columns_param(zero_matrix, column_slice)
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return (scale * (q - zero)).to(x_dtype)


def obr_rtn_quantization_no_sync(W, quantizer):
    q, _, _ = fake_quantize_no_sync(quantizer, W)
    return q


def obr_gptq_quantization_no_sync(W, quantizer, XTX, blocksize, W_mask, start_column=0):
    columns = W.shape[1]
    row_count = W.shape[0]
    scale_matrix = _rowwise_param_matrix(quantizer.scale, row_count, W.device)
    zero_matrix = _rowwise_param_matrix(quantizer.zero, row_count, W.device)
    maxq = _maxq_on_device(quantizer, W.device)

    Q = torch.zeros_like(W)
    H = torch.linalg.cholesky(XTX)
    H = torch.cholesky_inverse(H)
    H = torch.linalg.cholesky(H, upper=True)
    Hinv = H

    for i1 in range(0, columns, blocksize):
        if i1 < start_column:
            continue
        i2 = min(i1 + blocksize, columns)
        count = i2 - i1

        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        for i in range(count):
            col_idx = i1 + i
            w = W1[:, i]
            d = Hinv1[i, i]
            q = _quantize_column_with_params(
                quantizer,
                w,
                col_idx,
                scale_matrix,
                zero_matrix,
                maxq,
            )
            q = q * W_mask[:, col_idx]

            Q1[:, i] = q
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1

        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

    return Q


def apply_obr_gptq_quantization_no_sync(
    W,
    quantizer,
    XTX,
    blocksize,
    W_mask,
    obr_alpha_final,
    quant_mode,
):
    if quant_mode == "full":
        return obr_gptq_quantization_no_sync(W, quantizer, XTX, blocksize, W_mask)

    if quant_mode == "hybrid":
        boundary = resolve_obr_gptq_boundary(W.shape[1], obr_alpha_final)
        row_count = W.shape[0]
        scale_matrix = _rowwise_param_matrix(quantizer.scale, row_count, W.device)
        zero_matrix = _rowwise_param_matrix(quantizer.zero, row_count, W.device)
        maxq = _maxq_on_device(quantizer, W.device)
        q1 = _quantize_columns_with_params(
            quantizer,
            W[:, :boundary],
            slice(0, boundary),
            scale_matrix,
            zero_matrix,
            maxq,
        )
        q2 = obr_gptq_quantization_no_sync(
            W,
            quantizer,
            XTX,
            blocksize,
            W_mask,
            start_column=boundary,
        )[:, boundary:]
        return torch.cat((q1, q2), dim=1)

    raise ValueError(f"Unsupported OBR GPTQ quant mode: {quant_mode}")
