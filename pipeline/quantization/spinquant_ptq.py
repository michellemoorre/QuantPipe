from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from pipeline.transforms.rotations import get_hadK, matmul_hadU


def describe_spinquant_ptq(config: dict[str, Any]) -> str:
    act_cfg = config.get("activations")
    if act_cfg is None:
        return f"W{config['weights']['n_bit']}  |  spinquant-ptq"
    return f"W{config['weights']['n_bit']}A{act_cfg['n_bit']}  |  spinquant-ptq"


def run_spinquant_ptq(model: nn.Module, config: dict[str, Any]) -> tuple[nn.Module, dict[str, Any]]:
    add_actquant(model)

    weight_groupsize = _resolve_weight_groupsize(config["weights"]["granularity"])
    act_groupsize = _resolve_activation_groupsize((config.get("activations") or {}).get("granularity"))
    apply_r4 = bool(
        (getattr(model, "_spinquant_down_proj_hadamard_hooks", None) is not None)
        or ((getattr(model, "_rotate_meta", None) or {}).get("apply_r4"))
        or ((getattr(model, "_spinquant_meta", None) or {}).get("apply_r4"))
    )

    qlayers = find_qlayers(model)
    _configure_activation_wrappers(model, qlayers, config, act_groupsize, apply_r4)
    _quantize_weights(qlayers, config, weight_groupsize)

    meta = {
        "backend": "spinquant",
        "method": config.get("method", "ptq"),
        "weights_only": config.get("activations") is None,
        "weights": {
            "bits": int(config["weights"]["n_bit"]),
            "symmetric": bool(config["weights"]["symmetric"]),
            "groupsize": weight_groupsize,
        },
        "activations": None,
        "apply_r4": apply_r4,
    }
    if config.get("activations") is not None:
        meta["activations"] = {
            "bits": int(config["activations"]["n_bit"]),
            "symmetric": bool(config["activations"]["symmetric"]),
            "groupsize": act_groupsize,
        }
    return model, meta


def _resolve_weight_groupsize(granularity: Any) -> int:
    if granularity == "per-channel":
        return -1
    if isinstance(granularity, dict) and granularity.get("type") == "block":
        return int(granularity["block_size"])
    raise ValueError(f"Unsupported SpinQuant weight granularity: {granularity!r}")


def _resolve_activation_groupsize(granularity: Any) -> int:
    if granularity is None:
        return -1
    if granularity == "per-token":
        return -1
    if isinstance(granularity, dict) and granularity.get("type") == "block":
        return int(granularity["block_size"])
    raise ValueError(f"Unsupported SpinQuant activation granularity: {granularity!r}")


def llama_down_proj_groupsize(model: nn.Module, groupsize: int) -> int:
    if groupsize <= 0:
        return groupsize
    if model.config.intermediate_size % groupsize == 0:
        return groupsize

    group_num = int(model.config.hidden_size / groupsize)
    if groupsize * group_num != model.config.hidden_size:
        raise ValueError(f"Invalid activation groupsize for model hidden size: {groupsize}")

    down_proj_groupsize = model.config.intermediate_size // group_num
    if down_proj_groupsize * group_num != model.config.intermediate_size:
        raise ValueError(f"Invalid derived down_proj groupsize for model: {groupsize}")
    return down_proj_groupsize


def _configure_activation_wrappers(
    model: nn.Module,
    qlayers: dict[str, "ActQuantWrapper"],
    config: dict[str, Any],
    act_groupsize: int,
    apply_r4: bool,
) -> None:
    act_cfg = config.get("activations")
    if act_cfg is None:
        return

    a_bits = int(act_cfg["n_bit"])
    a_sym = bool(act_cfg["symmetric"])
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    down_proj_groupsize = llama_down_proj_groupsize(model, act_groupsize)

    for name, wrapper in qlayers.items():
        bits = a_bits
        groupsize = act_groupsize

        if name.endswith("lm_head"):
            bits = 16
        elif name.endswith("o_proj"):
            groupsize = head_dim
        elif name.endswith("down_proj"):
            groupsize = down_proj_groupsize
            if apply_r4:
                had_K, K = get_hadK(model.config.intermediate_size)
                wrapper.online_full_had = True
                wrapper.had_K = had_K
                wrapper.K = K

        wrapper.quantizer.configure(bits=bits, groupsize=groupsize, sym=a_sym)


def _quantize_weights(
    qlayers: dict[str, "ActQuantWrapper"],
    config: dict[str, Any],
    weight_groupsize: int,
) -> None:
    w_cfg = config["weights"]
    bits = int(w_cfg["n_bit"])
    sym = bool(w_cfg["symmetric"])
    mse = bool(config.get("weight_clip", False))

    for name, wrapper in qlayers.items():
        if name.endswith("lm_head"):
            continue
        quantizer = WeightQuantizer()
        quantizer.configure(
            bits=bits,
            perchannel=True,
            sym=sym,
            mse=mse,
            weight_groupsize=weight_groupsize,
        )
        weight = wrapper.module.weight.data
        quantizer.find_params(weight)
        wrapper.module.weight.data = quantizer.quantize(weight).to(weight.dtype)


class ActQuantizer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bits = 16
        self.groupsize = -1
        self.sym = True
        self.maxq = torch.tensor(0)
        self.scale: torch.Tensor | None = None
        self.zero: torch.Tensor | None = None

    def configure(self, bits: int, groupsize: int = -1, sym: bool = True) -> None:
        self.bits = bits
        self.groupsize = groupsize
        self.sym = sym
        self.maxq = torch.tensor(2 ** (bits - 1) - 1 if sym else 2**bits - 1)

    def free(self) -> None:
        self.scale = None
        self.zero = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.bits >= 16:
            return x
        self.find_params(x)
        maxq = self.maxq.to(x.device)
        if self.sym:
            q = torch.clamp(torch.round(x / self.scale), -(maxq + 1), maxq)
            out = self.scale * q
        else:
            q = torch.clamp(torch.round(x / self.scale) + self.zero, 0, maxq)
            out = self.scale * (q - self.zero)
        self.free()
        return out.to(x.dtype)

    def find_params(self, x: torch.Tensor) -> None:
        if self.groupsize > 0:
            init_shape = x.shape
            xg = x.reshape(-1, x.shape[-2], x.shape[-1] // self.groupsize, self.groupsize)
            xmax = torch.amax(xg, dim=3, keepdim=True)
            xmin = torch.amin(xg, dim=3, keepdim=True)
            if self.sym:
                xmax = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5)
                scale = xmax / self.maxq.to(x.device)
                zero = torch.zeros_like(scale)
            else:
                tmp = (xmin == 0) & (xmax == 0)
                xmin = xmin.clone()
                xmax = xmax.clone()
                xmin[tmp] = -1
                xmax[tmp] = 1
                scale = (xmax - xmin).clamp(min=1e-5) / self.maxq.to(x.device)
                zero = torch.round(-xmin / scale)
            self.scale = scale.repeat(1, 1, 1, self.groupsize).reshape(init_shape)
            self.zero = zero.repeat(1, 1, 1, self.groupsize).reshape(init_shape)
            return

        init_shape = x.shape
        xf = x.reshape(-1, x.shape[-1])
        tmp = torch.zeros(xf.shape[0], device=x.device)
        xmin = torch.minimum(xf.min(1)[0], tmp)
        xmax = torch.maximum(xf.max(1)[0], tmp)
        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5)
            scale = xmax / self.maxq.to(x.device)
            self.scale = scale.unsqueeze(1).repeat(1, xf.shape[-1]).reshape(init_shape)
            self.zero = torch.zeros_like(self.scale)
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin = xmin.clone()
            xmax = xmax.clone()
            xmin[tmp] = -1
            xmax[tmp] = 1
            scale = (xmax - xmin).clamp(min=1e-5) / self.maxq.to(x.device)
            zero = torch.round(-xmin / scale)
            self.scale = scale.unsqueeze(1).repeat(1, xf.shape[-1]).reshape(init_shape)
            self.zero = zero.unsqueeze(1).repeat(1, xf.shape[-1]).reshape(init_shape)


class ActQuantWrapper(nn.Module):
    def __init__(self, module: nn.Linear) -> None:
        super().__init__()
        self.module = module
        self.quantizer = ActQuantizer()
        self.out_quantizer = ActQuantizer()
        self.had_K: torch.Tensor | None = None
        self.K = 1
        self.online_full_had = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_dtype = x.dtype
        if self.online_full_had:
            x = _matmul_had_full(x, self.had_K, self.K).to(x_dtype)
        x = self.quantizer(x)
        x = self.module(x).to(x_dtype)
        if self.out_quantizer.bits < 16:
            x = self.out_quantizer(x)
        return x


def _matmul_had_full(x: torch.Tensor, had_K: torch.Tensor | None, K: int) -> torch.Tensor:
    if K == 1 or had_K is None:
        return matmul_hadU(x)

    n = x.shape[-1]
    sub_n = n // K
    inp = x.reshape(-1, K, sub_n)
    inp = matmul_hadU(inp.contiguous())
    inp = inp * (sub_n ** 0.5 / n ** 0.5)
    inp = had_K.to(inp.device, dtype=inp.dtype) @ inp
    return inp.reshape(x.shape)


class WeightQuantizer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bits = 16
        self.perchannel = False
        self.sym = True
        self.mse = False
        self.norm = 2.4
        self.grid = 100
        self.maxshrink = 0.8
        self.weight_groupsize = -1
        self.maxq = torch.tensor(0)
        self.scale = torch.zeros(1)
        self.zero = torch.zeros(1)

    def configure(
        self,
        bits: int,
        *,
        perchannel: bool = False,
        sym: bool = True,
        mse: bool = False,
        weight_groupsize: int = -1,
    ) -> None:
        self.bits = bits
        self.perchannel = perchannel
        self.sym = sym
        self.mse = mse
        self.weight_groupsize = weight_groupsize
        self.maxq = torch.tensor(2 ** (bits - 1) - 1 if sym else 2**bits - 1)

    def find_params(self, x: torch.Tensor) -> None:
        if self.bits >= 16:
            return
        if self.weight_groupsize > 0:
            self._find_params_groupwise(x)
            return

        shape = x.shape
        xf = x.flatten(1) if self.perchannel else x.flatten().unsqueeze(0)
        tmp = torch.zeros(xf.shape[0], device=x.device)
        xmin = torch.minimum(xf.min(1)[0], tmp)
        xmax = torch.maximum(xf.max(1)[0], tmp)
        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5)
            self.scale = xmax / self.maxq.to(x.device)
            self.zero = torch.zeros_like(self.scale)
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin = xmin.clone()
            xmax = xmax.clone()
            xmin[tmp] = -1
            xmax[tmp] = 1
            self.scale = (xmax - xmin).clamp(min=1e-5) / self.maxq.to(x.device)
            self.zero = torch.round(-xmin / self.scale)

        if self.mse:
            self._search_mse(xf, xmin, xmax)

        if not self.perchannel:
            self.scale = self.scale.repeat(shape[0])
            self.zero = self.zero.repeat(shape[0])
        view_shape = [-1] + [1] * (len(shape) - 1)
        self.scale = self.scale.reshape(view_shape)
        self.zero = self.zero.reshape(view_shape)

    def _find_params_groupwise(self, x: torch.Tensor) -> None:
        init_shape = x.shape
        xg = x.reshape(x.shape[-2], x.shape[-1] // self.weight_groupsize, self.weight_groupsize)
        xmax = torch.amax(xg, dim=-1, keepdim=True)
        xmin = torch.amin(xg, dim=-1, keepdim=True)
        if self.sym:
            self.scale = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5) / self.maxq.to(x.device)
            self.zero = torch.zeros_like(self.scale)
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin = xmin.clone()
            xmax = xmax.clone()
            xmin[tmp] = -1
            xmax[tmp] = 1
            self.scale = (xmax - xmin).clamp(min=1e-5) / self.maxq.to(x.device)
            self.zero = torch.round(-xmin / self.scale)
        self.scale = self.scale.repeat(1, 1, self.weight_groupsize).reshape(init_shape)
        self.zero = self.zero.repeat(1, 1, self.weight_groupsize).reshape(init_shape)

    def _search_mse(self, xf: torch.Tensor, xmin: torch.Tensor, xmax: torch.Tensor) -> None:
        best = torch.full([xf.shape[0]], float("inf"), device=xf.device)
        for i in range(int(self.maxshrink * self.grid)):
            p = 1 - i / self.grid
            xmin1 = p * xmin
            xmax1 = p * xmax
            if self.sym:
                scale1 = xmax1 / self.maxq.to(xf.device)
                q = self._sym_quant_dequant(xf, scale1.unsqueeze(1))
                zero1 = torch.zeros_like(scale1)
            else:
                scale1 = (xmax1 - xmin1) / self.maxq.to(xf.device)
                zero1 = torch.round(-xmin1 / scale1)
                q = self._asym_quant_dequant(xf, scale1.unsqueeze(1), zero1.unsqueeze(1))
            err = (q - xf).abs().pow(self.norm).sum(1)
            mask = err < best
            if torch.any(mask):
                best[mask] = err[mask]
                self.scale[mask] = scale1[mask]
                self.zero[mask] = zero1[mask]

    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        if self.bits >= 16:
            return x
        if self.sym:
            q = torch.clamp(torch.round(x / self.scale), -(self.maxq + 1), self.maxq)
            return (self.scale * q).to(x.dtype)
        q = torch.clamp(torch.round(x / self.scale) + self.zero, 0, self.maxq)
        return (self.scale * (q - self.zero)).to(x.dtype)

    def _sym_quant_dequant(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        q = torch.clamp(torch.round(x / scale), -(self.maxq + 1), self.maxq)
        return scale * q

    def _asym_quant_dequant(self, x: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor) -> torch.Tensor:
        q = torch.clamp(torch.round(x / scale) + zero, 0, self.maxq)
        return scale * (q - zero)


def add_actquant(module: nn.Module) -> None:
    for attr in dir(module):
        tmp = getattr(module, attr)
        if isinstance(tmp, ActQuantWrapper):
            continue
        if isinstance(tmp, nn.Linear):
            setattr(module, attr, ActQuantWrapper(tmp))
        elif isinstance(tmp, nn.Sequential):
            setattr(
                module,
                attr,
                nn.Sequential(*[ActQuantWrapper(child) if isinstance(child, nn.Linear) else child for child in tmp]),
            )
        elif isinstance(tmp, nn.ModuleList):
            setattr(
                module,
                attr,
                nn.ModuleList([ActQuantWrapper(child) if isinstance(child, nn.Linear) else child for child in tmp]),
            )


def find_qlayers(module: nn.Module, prefix: str = "") -> dict[str, ActQuantWrapper]:
    found: dict[str, ActQuantWrapper] = {}
    for name, child in module.named_children():
        full_name = f"{prefix}.{name}" if prefix else name
        if isinstance(child, ActQuantWrapper):
            found[full_name] = child
        found.update(find_qlayers(child, full_name))
    return found
