from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from typing import Any, Iterable

import torch
import torch.nn.functional as F
from torch import nn


MASK_MODES = {"dense", "hard", "soft", "soft_st"}


@dataclass(frozen=True)
class MaskedModuleSummary:
    name: str
    in_features: int
    out_features: int
    groups: int
    trainable_logits: int


class MaskedLinear(nn.Module):
    """A frozen Linear with a trainable legal 4:8 input-axis mask."""

    def __init__(
        self,
        *,
        name: str,
        linear: nn.Linear,
        init_mask_grouped: torch.Tensor,
        init_logits_grouped: torch.Tensor,
        group_size: int = 8,
        keep: int = 4,
        logit_dtype: torch.dtype = torch.float32,
        tau: float = 1.0,
        bisection_iters: int = 10,
    ) -> None:
        super().__init__()
        if linear.in_features % group_size != 0:
            raise ValueError(
                f"{name}: in_features={linear.in_features} is not divisible by {group_size}"
            )
        expected = (linear.out_features, linear.in_features // group_size, group_size)
        if tuple(init_mask_grouped.shape) != expected:
            raise ValueError(f"{name}: init mask shape {tuple(init_mask_grouped.shape)} != {expected}")
        if tuple(init_logits_grouped.shape) != expected:
            raise ValueError(
                f"{name}: init logits shape {tuple(init_logits_grouped.shape)} != {expected}"
            )

        self.name = name
        self.linear = linear
        self.group_size = int(group_size)
        self.keep = int(keep)
        self.tau = float(tau)
        self.gumbel_scale = 0.0
        self.bisection_iters = int(bisection_iters)
        self.mask_mode = "dense"

        for param in self.linear.parameters():
            param.requires_grad_(False)

        logits = init_logits_grouped.to(device=linear.weight.device, dtype=logit_dtype)
        self.mask_logits = nn.Parameter(logits)
        self.register_buffer(
            "init_mask_grouped",
            init_mask_grouped.to(device=linear.weight.device, dtype=torch.bool),
            persistent=True,
        )
        self.register_buffer(
            "init_logits_grouped",
            logits.detach().clone(),
            persistent=True,
        )

    @property
    def in_features(self) -> int:
        return int(self.linear.in_features)

    @property
    def out_features(self) -> int:
        return int(self.linear.out_features)

    @property
    def groups(self) -> int:
        return int(self.in_features // self.group_size)

    def summary(self) -> MaskedModuleSummary:
        return MaskedModuleSummary(
            name=self.name,
            in_features=self.in_features,
            out_features=self.out_features,
            groups=self.groups,
            trainable_logits=int(self.mask_logits.numel()),
        )

    def set_mask_mode(self, mode: str) -> None:
        if mode not in MASK_MODES:
            raise ValueError(f"Unsupported mask mode: {mode!r}")
        self.mask_mode = mode

    def set_tau(self, tau: float) -> None:
        self.tau = float(tau)

    def set_gumbel_scale(self, scale: float) -> None:
        self.gumbel_scale = float(scale)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.mask_mode == "dense":
            return self.linear(input)
        mask = self.current_mask()
        weight = self.linear.weight * mask
        return F.linear(input, weight, self.linear.bias)

    def current_mask(self) -> torch.Tensor:
        logits = self._training_logits()
        if self.mask_mode == "hard":
            grouped = hard_topk_mask(logits, keep=self.keep)
        elif self.mask_mode == "soft":
            grouped = cardinality_sigmoid_mask(
                logits,
                keep=self.keep,
                tau=self.tau,
                iters=self.bisection_iters,
            )
        elif self.mask_mode == "soft_st":
            hard = hard_topk_mask(logits, keep=self.keep)
            soft = cardinality_sigmoid_mask(
                logits,
                keep=self.keep,
                tau=self.tau,
                iters=self.bisection_iters,
            )
            grouped = hard.detach() + soft - soft.detach()
        else:
            raise RuntimeError(f"current_mask called in dense/unknown mode: {self.mask_mode}")
        return grouped.reshape(self.out_features, self.in_features).to(dtype=self.linear.weight.dtype)

    def hard_mask_grouped(self) -> torch.Tensor:
        return hard_topk_mask(self.mask_logits.detach(), keep=self.keep).to(torch.bool)

    def hard_mask_flat(self) -> torch.Tensor:
        return self.hard_mask_grouped().reshape(self.out_features, self.in_features)

    def export_mask_indices(self) -> torch.Tensor:
        mask = self.hard_mask_grouped()
        return torch.topk(mask.to(torch.int8), k=self.keep, dim=-1).indices.to(torch.int64)

    def set_logits_from_grouped_mask(self, mask: torch.Tensor, *, margin: float = 1.0) -> None:
        if tuple(mask.shape) != tuple(self.mask_logits.shape):
            raise ValueError(f"{self.name}: mask shape mismatch: {tuple(mask.shape)}")
        logits = margin * (2.0 * mask.to(torch.float32) - 1.0)
        logits = logits - logits.mean(dim=-1, keepdim=True)
        self.mask_logits.data.copy_(logits.to(device=self.mask_logits.device, dtype=self.mask_logits.dtype))

    @torch.no_grad()
    def reset_to_initial_logits(self) -> None:
        self.mask_logits.data.copy_(self.init_logits_grouped.to(dtype=self.mask_logits.dtype))

    @torch.no_grad()
    def cleanup_logits(self, *, clamp_abs: float = 10.0) -> None:
        self.mask_logits.sub_(self.mask_logits.mean(dim=-1, keepdim=True))
        if clamp_abs > 0:
            self.mask_logits.clamp_(min=-float(clamp_abs), max=float(clamp_abs))

    @torch.no_grad()
    def diagnostics(self, *, tau: float) -> dict[str, float]:
        logits = self.mask_logits.detach().float()
        sorted_logits = torch.sort(logits, dim=-1, descending=True).values
        margin = sorted_logits[..., self.keep - 1] - sorted_logits[..., self.keep]
        soft = cardinality_sigmoid_mask(logits, keep=self.keep, tau=tau, iters=self.bisection_iters)
        hard = hard_topk_mask(logits, keep=self.keep)
        init = self.init_mask_grouped.to(hard.device)
        changed = (hard.to(torch.bool) != init).float().mean()
        midness = torch.minimum(soft, 1.0 - soft).mean()
        return {
            "mask_change_rate_vs_init": float(changed.item()),
            "mean_top4_margin": float(margin.mean().item()),
            "median_top4_margin": float(margin.median().item()),
            "mean_midness": float(midness.item()),
            "logit_abs_mean": float(logits.abs().mean().item()),
            "logit_abs_max": float(logits.abs().max().item()),
        }

    def _training_logits(self) -> torch.Tensor:
        logits = self.mask_logits
        if self.mask_mode == "soft_st" and self.gumbel_scale > 0:
            gumbel = sample_gumbel_like(logits).to(dtype=logits.dtype)
            return logits + float(self.gumbel_scale) * gumbel
        return logits


def hard_topk_mask(logits: torch.Tensor, *, keep: int) -> torch.Tensor:
    work = logits.float()
    indices = torch.topk(work, k=keep, dim=-1).indices
    mask = torch.zeros_like(work)
    mask.scatter_(dim=-1, index=indices, value=1.0)
    return mask.to(dtype=logits.dtype)


def cardinality_sigmoid_mask(
    logits: torch.Tensor,
    *,
    keep: int,
    tau: float,
    iters: int,
) -> torch.Tensor:
    work = logits.float()
    tau_value = max(float(tau), 1e-6)
    lower = work.amin(dim=-1, keepdim=True) - 20.0 * tau_value - 10.0
    upper = work.amax(dim=-1, keepdim=True) + 20.0 * tau_value + 10.0
    for _ in range(max(int(iters), 1)):
        mid = 0.5 * (lower + upper)
        soft = torch.sigmoid((work - mid) / tau_value)
        too_many = soft.sum(dim=-1, keepdim=True) > float(keep)
        lower = torch.where(too_many, mid, lower)
        upper = torch.where(too_many, upper, mid)
    lam = 0.5 * (lower + upper)
    return torch.sigmoid((work - lam) / tau_value).to(dtype=logits.dtype)


def sample_gumbel_like(tensor: torch.Tensor) -> torch.Tensor:
    uniform = torch.rand_like(tensor.float()).clamp_(min=1e-6, max=1.0 - 1e-6)
    return -torch.log(-torch.log(uniform))


def make_grouped_topk_mask(scores: torch.Tensor, *, group_size: int, keep: int) -> torch.Tensor:
    if scores.ndim != 2:
        raise ValueError(f"Expected 2D scores, got {scores.ndim}D.")
    out_features, in_features = scores.shape
    if in_features % group_size != 0:
        raise ValueError(f"in_features={in_features} is not divisible by {group_size}.")
    grouped = scores.reshape(out_features, in_features // group_size, group_size)
    return hard_topk_mask(grouped, keep=keep).to(torch.bool)


def init_logits_from_mask_and_score(
    mask_grouped: torch.Tensor,
    score_grouped: torch.Tensor,
    *,
    margin: float,
    beta: float,
    eps: float = 1e-12,
) -> torch.Tensor:
    mask_f = mask_grouped.to(torch.float32)
    logits = float(margin) * (2.0 * mask_f - 1.0)
    if beta:
        score = torch.log(score_grouped.float().clamp_min(float(eps)))
        mean = score.mean(dim=-1, keepdim=True)
        std = score.std(dim=-1, keepdim=True).clamp_min(1e-6)
        logits = logits + float(beta) * ((score - mean) / std)
    return logits - logits.mean(dim=-1, keepdim=True)


def select_linear_module_names(
    model: nn.Module,
    *,
    include_patterns: Iterable[str],
    exclude_patterns: Iterable[str] = (),
    require_in_features_multiple_of: int = 8,
    max_modules: int | None = None,
) -> list[str]:
    include = [str(pattern) for pattern in include_patterns]
    exclude = [str(pattern) for pattern in exclude_patterns]
    selected: list[str] = []
    for name, module in model.named_modules():
        if not name or not isinstance(module, nn.Linear):
            continue
        if include and not any(fnmatch.fnmatchcase(name, pattern) for pattern in include):
            continue
        if any(fnmatch.fnmatchcase(name, pattern) for pattern in exclude):
            continue
        if require_in_features_multiple_of and module.in_features % require_in_features_multiple_of != 0:
            continue
        selected.append(name)
        if max_modules is not None and len(selected) >= int(max_modules):
            break
    return selected


def replace_module(root: nn.Module, name: str, module: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], module)


def get_module(root: nn.Module, name: str) -> nn.Module:
    current: Any = root
    for part in name.split("."):
        current = getattr(current, part)
    return current


def set_mask_mode(wrappers: Iterable[MaskedLinear], mode: str) -> None:
    for wrapper in wrappers:
        wrapper.set_mask_mode(mode)


def set_tau(wrappers: Iterable[MaskedLinear], tau: float) -> None:
    for wrapper in wrappers:
        wrapper.set_tau(tau)


def set_gumbel_scale(wrappers: Iterable[MaskedLinear], scale: float) -> None:
    for wrapper in wrappers:
        wrapper.set_gumbel_scale(scale)


@torch.no_grad()
def cleanup_all_logits(wrappers: Iterable[MaskedLinear], *, clamp_abs: float) -> None:
    for wrapper in wrappers:
        wrapper.cleanup_logits(clamp_abs=clamp_abs)


def mask_parameters(wrappers: Iterable[MaskedLinear]) -> list[nn.Parameter]:
    return [wrapper.mask_logits for wrapper in wrappers]
