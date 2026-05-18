from __future__ import annotations

import fnmatch
from itertools import combinations
from dataclasses import dataclass
from typing import Any, Callable, Iterable

import torch
import torch.nn.functional as F
from torch import nn


MASK_MODES = {"dense", "hard", "soft", "soft_st"}
NO_SWAP = 255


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
        self._row_scale_provider: Callable[[], torch.Tensor] | torch.Tensor | None = None
        self._input_scale_provider: Callable[[], torch.Tensor] | torch.Tensor | None = None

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
        if self.mask_mode == "dense" and not self.has_runtime_scale():
            return self.linear(input)
        weight, bias = self.scaled_weight_bias()
        if self.mask_mode == "dense":
            return F.linear(input, weight, bias)
        mask = self.current_mask()
        weight = weight * mask
        return F.linear(input, weight, bias)

    def set_row_scale_provider(
        self,
        provider: Callable[[], torch.Tensor] | torch.Tensor | None,
    ) -> None:
        self._row_scale_provider = provider

    def set_input_scale_provider(
        self,
        provider: Callable[[], torch.Tensor] | torch.Tensor | None,
    ) -> None:
        self._input_scale_provider = provider

    def has_runtime_scale(self) -> bool:
        return self._row_scale_provider is not None or self._input_scale_provider is not None

    def scaled_weight_bias(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        weight = self.linear.weight
        bias = self.linear.bias
        input_scale = self.current_input_scale()
        if input_scale is not None:
            weight = weight * input_scale.to(device=weight.device, dtype=weight.dtype).reshape(1, -1)
        row_scale = self.current_row_scale()
        if row_scale is not None:
            row = row_scale.to(device=weight.device, dtype=weight.dtype)
            weight = weight * row.reshape(-1, 1)
            if bias is not None:
                bias = bias * row
        return weight, bias

    def current_row_scale(self) -> torch.Tensor | None:
        return _resolve_scale_provider(self._row_scale_provider)

    def current_input_scale(self) -> torch.Tensor | None:
        return _resolve_scale_provider(self._input_scale_provider)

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


class CandidateSwapMaskedLinear(nn.Module):
    """A frozen Linear with categorical logits over local one-swap 4:8 masks.

    Candidate 0 is the initialization mask. Other candidates drop one currently
    active coordinate and add one currently inactive coordinate inside the same
    8-wide group.
    """

    def __init__(
        self,
        *,
        name: str,
        linear: nn.Linear,
        init_mask_grouped: torch.Tensor,
        score_grouped: torch.Tensor,
        candidates_per_group: int,
        no_op_margin: float = 1.0,
        pair_gain_beta: float = 0.0,
        group_size: int = 8,
        keep: int = 4,
        logit_dtype: torch.dtype = torch.float32,
        tau: float = 1.0,
    ) -> None:
        super().__init__()
        if group_size != 8 or keep != 4:
            raise ValueError("CandidateSwapMaskedLinear currently supports only 4:8 masks.")
        if candidates_per_group < 2 or candidates_per_group > 17:
            raise ValueError("candidates_per_group must be in [2, 17] for one-swap 4:8.")
        if linear.in_features % group_size != 0:
            raise ValueError(
                f"{name}: in_features={linear.in_features} is not divisible by {group_size}"
            )
        expected = (linear.out_features, linear.in_features // group_size, group_size)
        if tuple(init_mask_grouped.shape) != expected:
            raise ValueError(f"{name}: init mask shape {tuple(init_mask_grouped.shape)} != {expected}")
        if tuple(score_grouped.shape) != expected:
            raise ValueError(f"{name}: score shape {tuple(score_grouped.shape)} != {expected}")

        self.name = name
        self.linear = linear
        self.group_size = int(group_size)
        self.keep = int(keep)
        self.candidates_per_group = int(candidates_per_group)
        self.tau = float(tau)
        self.gumbel_scale = 0.0
        self.mask_mode = "dense"
        self._row_scale_provider: Callable[[], torch.Tensor] | torch.Tensor | None = None
        self._input_scale_provider: Callable[[], torch.Tensor] | torch.Tensor | None = None

        for param in self.linear.parameters():
            param.requires_grad_(False)

        init_mask = init_mask_grouped.to(device=linear.weight.device, dtype=torch.bool)
        drop_pos, add_pos, pair_gain = build_top_one_swap_candidates(
            init_mask,
            score_grouped.to(device=linear.weight.device, dtype=torch.float32),
            candidates_per_group=self.candidates_per_group,
        )
        logits = init_candidate_logits(
            pair_gain,
            no_op_margin=float(no_op_margin),
            beta=float(pair_gain_beta),
        ).to(device=linear.weight.device, dtype=logit_dtype)

        self.mask_logits = nn.Parameter(logits)
        self.register_buffer("init_mask_grouped", init_mask, persistent=True)
        self.register_buffer("init_logits", logits.detach().clone(), persistent=True)
        self.register_buffer("drop_pos", drop_pos.to(device=linear.weight.device), persistent=True)
        self.register_buffer("add_pos", add_pos.to(device=linear.weight.device), persistent=True)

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
        if self.mask_mode == "dense" and not self.has_runtime_scale():
            return self.linear(input)
        weight, bias = self.scaled_weight_bias()
        if self.mask_mode == "dense":
            return F.linear(input, weight, bias)
        mask = self.current_mask()
        weight = weight * mask
        return F.linear(input, weight, bias)

    def set_row_scale_provider(
        self,
        provider: Callable[[], torch.Tensor] | torch.Tensor | None,
    ) -> None:
        self._row_scale_provider = provider

    def set_input_scale_provider(
        self,
        provider: Callable[[], torch.Tensor] | torch.Tensor | None,
    ) -> None:
        self._input_scale_provider = provider

    def has_runtime_scale(self) -> bool:
        return self._row_scale_provider is not None or self._input_scale_provider is not None

    def scaled_weight_bias(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        weight = self.linear.weight
        bias = self.linear.bias
        input_scale = self.current_input_scale()
        if input_scale is not None:
            weight = weight * input_scale.to(device=weight.device, dtype=weight.dtype).reshape(1, -1)
        row_scale = self.current_row_scale()
        if row_scale is not None:
            row = row_scale.to(device=weight.device, dtype=weight.dtype)
            weight = weight * row.reshape(-1, 1)
            if bias is not None:
                bias = bias * row
        return weight, bias

    def current_row_scale(self) -> torch.Tensor | None:
        return _resolve_scale_provider(self._row_scale_provider)

    def current_input_scale(self) -> torch.Tensor | None:
        return _resolve_scale_provider(self._input_scale_provider)

    def current_mask(self) -> torch.Tensor:
        logits = self._training_logits()
        if self.mask_mode == "hard":
            grouped = self._hard_grouped_mask(logits)
        elif self.mask_mode == "soft":
            grouped = self._soft_grouped_mask(logits)
        elif self.mask_mode == "soft_st":
            hard = self._hard_grouped_mask(logits)
            soft = self._soft_grouped_mask(logits)
            grouped = hard.detach() + soft - soft.detach()
        else:
            raise RuntimeError(f"current_mask called in dense/unknown mode: {self.mask_mode}")
        return grouped.reshape(self.out_features, self.in_features).to(dtype=self.linear.weight.dtype)

    def hard_mask_grouped(self) -> torch.Tensor:
        return self._hard_grouped_mask(self.mask_logits.detach()).to(torch.bool)

    def hard_mask_flat(self) -> torch.Tensor:
        return self.hard_mask_grouped().reshape(self.out_features, self.in_features)

    def export_mask_indices(self) -> torch.Tensor:
        mask = self.hard_mask_grouped()
        return torch.topk(mask.to(torch.int8), k=self.keep, dim=-1).indices.to(torch.int64)

    @torch.no_grad()
    def reset_to_initial_logits(self) -> None:
        self.mask_logits.data.copy_(self.init_logits.to(dtype=self.mask_logits.dtype))

    @torch.no_grad()
    def cleanup_logits(self, *, clamp_abs: float = 10.0) -> None:
        self.mask_logits.sub_(self.mask_logits.mean(dim=-1, keepdim=True))
        if clamp_abs > 0:
            self.mask_logits.clamp_(min=-float(clamp_abs), max=float(clamp_abs))

    @torch.no_grad()
    def diagnostics(self, *, tau: float) -> dict[str, float]:
        logits = self.mask_logits.detach().float()
        probs = F.softmax(logits / max(float(tau), 1e-6), dim=-1)
        sorted_logits = torch.sort(logits, dim=-1, descending=True).values
        margin = sorted_logits[..., 0] - sorted_logits[..., 1]
        hard = self.hard_mask_grouped()
        init = self.init_mask_grouped.to(hard.device)
        changed = (hard != init).float().mean()
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
        return {
            "mask_change_rate_vs_init": float(changed.item()),
            "mean_candidate_margin": float(margin.mean().item()),
            "median_candidate_margin": float(margin.median().item()),
            "mean_candidate_entropy": float(entropy.mean().item()),
            "mean_noop_prob": float(probs[..., 0].mean().item()),
            "mean_top_candidate_prob": float(probs.max(dim=-1).values.mean().item()),
            "logit_abs_mean": float(logits.abs().mean().item()),
            "logit_abs_max": float(logits.abs().max().item()),
        }

    def _soft_grouped_mask(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float() / max(float(self.tau), 1e-6), dim=-1)
        valid = self.drop_pos != NO_SWAP
        safe_drop = self.drop_pos.clamp(max=self.group_size - 1).to(torch.long)
        safe_add = self.add_pos.clamp(max=self.group_size - 1).to(torch.long)
        move_probs = probs * valid.to(dtype=probs.dtype)
        delta = torch.zeros(
            (*probs.shape[:-1], self.group_size),
            device=probs.device,
            dtype=probs.dtype,
        )
        delta.scatter_add_(dim=-1, index=safe_drop, src=-move_probs)
        delta.scatter_add_(dim=-1, index=safe_add, src=move_probs)
        mask = self.init_mask_grouped.to(dtype=probs.dtype) + delta
        return mask.to(dtype=logits.dtype)

    def _hard_grouped_mask(self, logits: torch.Tensor) -> torch.Tensor:
        selected = logits.float().argmax(dim=-1, keepdim=True)
        drop = self.drop_pos.gather(dim=-1, index=selected).squeeze(-1)
        add = self.add_pos.gather(dim=-1, index=selected).squeeze(-1)
        mask = self.init_mask_grouped.to(dtype=torch.float32).clone()
        valid = drop != NO_SWAP
        safe_drop = drop.clamp(max=self.group_size - 1).to(torch.long).unsqueeze(-1)
        safe_add = add.clamp(max=self.group_size - 1).to(torch.long).unsqueeze(-1)
        drop_src = mask.gather(dim=-1, index=safe_drop)
        add_src = mask.gather(dim=-1, index=safe_add)
        valid_f = valid.to(dtype=mask.dtype).unsqueeze(-1)
        mask.scatter_(dim=-1, index=safe_drop, src=drop_src * (1.0 - valid_f))
        mask.scatter_(dim=-1, index=safe_add, src=add_src * (1.0 - valid_f) + valid_f)
        return mask.to(dtype=logits.dtype)

    def _training_logits(self) -> torch.Tensor:
        logits = self.mask_logits
        if self.mask_mode == "soft_st" and self.gumbel_scale > 0:
            gumbel = sample_gumbel_like(logits).to(dtype=logits.dtype)
            return logits + float(self.gumbel_scale) * gumbel
        return logits


class CandidateSubset70MaskedLinear(nn.Module):
    """A frozen Linear with categorical logits over all legal 4:8 masks."""

    def __init__(
        self,
        *,
        name: str,
        linear: nn.Linear,
        init_mask_grouped: torch.Tensor,
        score_grouped: torch.Tensor,
        no_op_margin: float = 1.0,
        candidate_score_beta: float = 0.0,
        group_size: int = 8,
        keep: int = 4,
        logit_dtype: torch.dtype = torch.float32,
        tau: float = 1.0,
    ) -> None:
        super().__init__()
        if group_size != 8 or keep != 4:
            raise ValueError("CandidateSubset70MaskedLinear currently supports only 4:8 masks.")
        if linear.in_features % group_size != 0:
            raise ValueError(
                f"{name}: in_features={linear.in_features} is not divisible by {group_size}"
            )
        expected = (linear.out_features, linear.in_features // group_size, group_size)
        if tuple(init_mask_grouped.shape) != expected:
            raise ValueError(f"{name}: init mask shape {tuple(init_mask_grouped.shape)} != {expected}")
        if tuple(score_grouped.shape) != expected:
            raise ValueError(f"{name}: score shape {tuple(score_grouped.shape)} != {expected}")

        self.name = name
        self.linear = linear
        self.group_size = int(group_size)
        self.keep = int(keep)
        self.tau = float(tau)
        self.gumbel_scale = 0.0
        self.mask_mode = "dense"
        self._row_scale_provider: Callable[[], torch.Tensor] | torch.Tensor | None = None
        self._input_scale_provider: Callable[[], torch.Tensor] | torch.Tensor | None = None

        for param in self.linear.parameters():
            param.requires_grad_(False)

        init_mask = init_mask_grouped.to(device=linear.weight.device, dtype=torch.bool)
        candidates = all_4_8_candidate_masks(device=linear.weight.device, dtype=torch.float32)
        init_index = candidate_index_for_mask(init_mask, candidates.bool())
        logits = init_subset70_logits(
            init_index=init_index,
            score_grouped=score_grouped.to(device=linear.weight.device, dtype=torch.float32),
            candidates=candidates,
            no_op_margin=float(no_op_margin),
            beta=float(candidate_score_beta),
        ).to(device=linear.weight.device, dtype=logit_dtype)

        self.mask_logits = nn.Parameter(logits)
        self.register_buffer("init_mask_grouped", init_mask, persistent=True)
        self.register_buffer("init_logits", logits.detach().clone(), persistent=True)
        self.register_buffer("candidate_masks", candidates.to(device=linear.weight.device), persistent=True)
        self.register_buffer("init_candidate_index", init_index.to(device=linear.weight.device), persistent=True)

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
        if self.mask_mode == "dense" and not self.has_runtime_scale():
            return self.linear(input)
        weight, bias = self.scaled_weight_bias()
        if self.mask_mode == "dense":
            return F.linear(input, weight, bias)
        weight = weight * self.current_mask()
        return F.linear(input, weight, bias)

    def set_row_scale_provider(
        self,
        provider: Callable[[], torch.Tensor] | torch.Tensor | None,
    ) -> None:
        self._row_scale_provider = provider

    def set_input_scale_provider(
        self,
        provider: Callable[[], torch.Tensor] | torch.Tensor | None,
    ) -> None:
        self._input_scale_provider = provider

    def has_runtime_scale(self) -> bool:
        return self._row_scale_provider is not None or self._input_scale_provider is not None

    def scaled_weight_bias(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        weight = self.linear.weight
        bias = self.linear.bias
        input_scale = self.current_input_scale()
        if input_scale is not None:
            weight = weight * input_scale.to(device=weight.device, dtype=weight.dtype).reshape(1, -1)
        row_scale = self.current_row_scale()
        if row_scale is not None:
            row = row_scale.to(device=weight.device, dtype=weight.dtype)
            weight = weight * row.reshape(-1, 1)
            if bias is not None:
                bias = bias * row
        return weight, bias

    def current_row_scale(self) -> torch.Tensor | None:
        return _resolve_scale_provider(self._row_scale_provider)

    def current_input_scale(self) -> torch.Tensor | None:
        return _resolve_scale_provider(self._input_scale_provider)

    def current_mask(self) -> torch.Tensor:
        logits = self._training_logits()
        if self.mask_mode == "hard":
            grouped = self._hard_grouped_mask(logits)
        elif self.mask_mode == "soft":
            grouped = self._soft_grouped_mask(logits)
        elif self.mask_mode == "soft_st":
            hard = self._hard_grouped_mask(logits)
            soft = self._soft_grouped_mask(logits)
            grouped = hard.detach() + soft - soft.detach()
        else:
            raise RuntimeError(f"current_mask called in dense/unknown mode: {self.mask_mode}")
        return grouped.reshape(self.out_features, self.in_features).to(dtype=self.linear.weight.dtype)

    def hard_mask_grouped(self) -> torch.Tensor:
        return self._hard_grouped_mask(self.mask_logits.detach()).to(torch.bool)

    def hard_mask_flat(self) -> torch.Tensor:
        return self.hard_mask_grouped().reshape(self.out_features, self.in_features)

    def export_mask_indices(self) -> torch.Tensor:
        mask = self.hard_mask_grouped()
        return torch.topk(mask.to(torch.int8), k=self.keep, dim=-1).indices.to(torch.int64)

    @torch.no_grad()
    def reset_to_initial_logits(self) -> None:
        self.mask_logits.data.copy_(self.init_logits.to(dtype=self.mask_logits.dtype))

    @torch.no_grad()
    def cleanup_logits(self, *, clamp_abs: float = 10.0) -> None:
        self.mask_logits.sub_(self.mask_logits.mean(dim=-1, keepdim=True))
        if clamp_abs > 0:
            self.mask_logits.clamp_(min=-float(clamp_abs), max=float(clamp_abs))

    @torch.no_grad()
    def diagnostics(self, *, tau: float) -> dict[str, float]:
        logits = self.mask_logits.detach().float()
        probs = F.softmax(logits / max(float(tau), 1e-6), dim=-1)
        sorted_logits = torch.sort(logits, dim=-1, descending=True).values
        margin = sorted_logits[..., 0] - sorted_logits[..., 1]
        hard = self.hard_mask_grouped()
        init = self.init_mask_grouped.to(hard.device)
        changed = (hard != init).float().mean()
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
        noop_prob = probs.gather(dim=-1, index=self.init_candidate_index.unsqueeze(-1)).squeeze(-1)
        return {
            "mask_change_rate_vs_init": float(changed.item()),
            "mean_candidate_margin": float(margin.mean().item()),
            "median_candidate_margin": float(margin.median().item()),
            "mean_candidate_entropy": float(entropy.mean().item()),
            "mean_noop_prob": float(noop_prob.mean().item()),
            "mean_top_candidate_prob": float(probs.max(dim=-1).values.mean().item()),
            "logit_abs_mean": float(logits.abs().mean().item()),
            "logit_abs_max": float(logits.abs().max().item()),
        }

    def _soft_grouped_mask(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float() / max(float(self.tau), 1e-6), dim=-1)
        mask = torch.einsum("...c,cb->...b", probs, self.candidate_masks.float())
        return mask.to(dtype=logits.dtype)

    def _hard_grouped_mask(self, logits: torch.Tensor) -> torch.Tensor:
        selected = logits.float().argmax(dim=-1)
        flat = self.candidate_masks.to(dtype=torch.float32)[selected.reshape(-1)]
        return flat.reshape(*selected.shape, self.group_size).to(dtype=logits.dtype)

    def _training_logits(self) -> torch.Tensor:
        logits = self.mask_logits
        if self.mask_mode == "soft_st" and self.gumbel_scale > 0:
            gumbel = sample_gumbel_like(logits).to(dtype=logits.dtype)
            return logits + float(self.gumbel_scale) * gumbel
        return logits


class FixedMaskedLinear(nn.Module):
    """A frozen Linear with a fixed hard mask that can be toggled dense/hard."""

    def __init__(
        self,
        *,
        name: str,
        linear: nn.Linear,
        mask_grouped: torch.Tensor,
        row_scale: torch.Tensor | None = None,
        input_scale: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.linear = linear
        self.mask_mode = "hard"
        for param in self.linear.parameters():
            param.requires_grad_(False)
        self.register_buffer(
            "mask_flat",
            mask_grouped.reshape(linear.out_features, linear.in_features).to(
                device=linear.weight.device,
                dtype=torch.bool,
            ),
            persistent=True,
        )
        self.register_buffer(
            "row_scale",
            _optional_scale_buffer(row_scale, device=linear.weight.device),
            persistent=True,
        )
        self.register_buffer(
            "input_scale",
            _optional_scale_buffer(input_scale, device=linear.weight.device),
            persistent=True,
        )

    def set_mask_mode(self, mode: str) -> None:
        if mode not in {"dense", "hard"}:
            raise ValueError(f"FixedMaskedLinear supports only dense/hard, got {mode!r}")
        self.mask_mode = mode

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.mask_mode == "dense" and not self.has_runtime_scale():
            return self.linear(input)
        weight, bias = self.scaled_weight_bias()
        if self.mask_mode == "hard":
            weight = weight * self.mask_flat.to(dtype=weight.dtype)
        return F.linear(input, weight, bias)

    def has_runtime_scale(self) -> bool:
        return self.row_scale.numel() > 0 or self.input_scale.numel() > 0

    def scaled_weight_bias(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        weight = self.linear.weight
        bias = self.linear.bias
        if self.input_scale.numel() > 0:
            weight = weight * self.input_scale.to(device=weight.device, dtype=weight.dtype).reshape(1, -1)
        if self.row_scale.numel() > 0:
            row = self.row_scale.to(device=weight.device, dtype=weight.dtype)
            weight = weight * row.reshape(-1, 1)
            if bias is not None:
                bias = bias * row
        return weight, bias

    def hard_mask_flat(self) -> torch.Tensor:
        return self.mask_flat

    def hard_mask_grouped(self) -> torch.Tensor:
        return self.mask_flat.reshape(self.linear.out_features, self.linear.in_features // 8, 8)

    def export_mask_indices(self) -> torch.Tensor:
        mask = self.hard_mask_grouped()
        return torch.topk(mask.to(torch.int8), k=4, dim=-1).indices.to(torch.int64)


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


def _resolve_scale_provider(
    provider: Callable[[], torch.Tensor] | torch.Tensor | None,
) -> torch.Tensor | None:
    if provider is None:
        return None
    if callable(provider):
        return provider()
    return provider


def _optional_scale_buffer(scale: torch.Tensor | None, *, device: torch.device) -> torch.Tensor:
    if scale is None:
        return torch.empty(0, device=device, dtype=torch.float32)
    return scale.detach().to(device=device, dtype=torch.float32).clone()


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


def build_top_one_swap_candidates(
    init_mask_grouped: torch.Tensor,
    score_grouped: torch.Tensor,
    *,
    candidates_per_group: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if init_mask_grouped.shape != score_grouped.shape:
        raise ValueError("init_mask_grouped and score_grouped must have the same shape.")
    if init_mask_grouped.shape[-1] != 8:
        raise ValueError("Only 8-wide groups are supported.")

    keep_counts = init_mask_grouped.to(torch.int64).sum(dim=-1)
    if not torch.all(keep_counts == 4):
        raise ValueError("All candidate groups must start from legal 4:8 masks.")

    mask = init_mask_grouped.to(torch.bool)
    score = score_grouped.float()
    drop_score = score.masked_fill(~mask, float("inf"))
    add_score = score.masked_fill(mask, -float("inf"))
    gain = add_score.unsqueeze(-2) - drop_score.unsqueeze(-1)
    valid = mask.unsqueeze(-1) & (~mask).unsqueeze(-2)
    gain = gain.masked_fill(~valid, -float("inf"))
    flat_gain = gain.reshape(*gain.shape[:-2], 64)
    move_count = int(candidates_per_group) - 1
    top_gain, top_index = torch.topk(flat_gain, k=move_count, dim=-1)
    drop = (top_index // 8).to(torch.uint8)
    add = (top_index % 8).to(torch.uint8)

    no_swap = torch.full((*drop.shape[:-1], 1), NO_SWAP, device=drop.device, dtype=torch.uint8)
    drop_pos = torch.cat([no_swap, drop], dim=-1)
    add_pos = torch.cat([no_swap, add], dim=-1)
    zero_gain = torch.zeros((*top_gain.shape[:-1], 1), device=top_gain.device, dtype=top_gain.dtype)
    pair_gain = torch.cat([zero_gain, top_gain], dim=-1)
    pair_gain = torch.nan_to_num(pair_gain, nan=0.0, neginf=0.0, posinf=0.0)
    return drop_pos, add_pos, pair_gain


def all_4_8_candidate_masks(*, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    choices = torch.tensor(
        list(combinations(range(8), 4)),
        device=device,
        dtype=torch.long,
    )
    masks = torch.zeros((choices.shape[0], 8), device=device, dtype=dtype)
    masks.scatter_(1, choices, 1.0)
    return masks


def candidate_index_for_mask(
    init_mask_grouped: torch.Tensor,
    candidates: torch.Tensor,
) -> torch.Tensor:
    bits = (2 ** torch.arange(8, device=init_mask_grouped.device, dtype=torch.long)).reshape(
        *([1] * (init_mask_grouped.ndim - 1)),
        8,
    )
    init_code = (init_mask_grouped.to(torch.long) * bits).sum(dim=-1)
    candidate_code = (
        candidates.to(device=init_mask_grouped.device, dtype=torch.long)
        * (2 ** torch.arange(8, device=init_mask_grouped.device, dtype=torch.long)).reshape(1, 8)
    ).sum(dim=-1)
    matches = init_code.unsqueeze(-1) == candidate_code.reshape(*([1] * init_code.ndim), -1)
    if not torch.all(matches.any(dim=-1)):
        raise ValueError("Failed to map every init 4:8 mask to a full70 candidate.")
    return matches.to(torch.long).argmax(dim=-1)


def init_subset70_logits(
    *,
    init_index: torch.Tensor,
    score_grouped: torch.Tensor,
    candidates: torch.Tensor,
    no_op_margin: float,
    beta: float,
    eps: float = 1e-12,
) -> torch.Tensor:
    candidate_score = torch.einsum("...b,cb->...c", score_grouped.float(), candidates.float())
    logits = torch.zeros_like(candidate_score, dtype=torch.float32)
    logits.scatter_(dim=-1, index=init_index.unsqueeze(-1), value=float(no_op_margin))
    if beta:
        score = torch.log(candidate_score.clamp_min(float(eps)))
        mean = score.mean(dim=-1, keepdim=True)
        std = score.std(dim=-1, keepdim=True).clamp_min(1e-6)
        logits = logits + float(beta) * ((score - mean) / std)
    return logits - logits.mean(dim=-1, keepdim=True)


def init_candidate_logits(
    pair_gain: torch.Tensor,
    *,
    no_op_margin: float,
    beta: float,
) -> torch.Tensor:
    logits = torch.zeros_like(pair_gain, dtype=torch.float32)
    logits[..., 0] = float(no_op_margin)
    if beta:
        move_gain = pair_gain[..., 1:].float()
        mean = move_gain.mean(dim=-1, keepdim=True)
        std = move_gain.std(dim=-1, keepdim=True).clamp_min(1e-6)
        logits[..., 1:] += float(beta) * ((move_gain - mean) / std)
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
