from __future__ import annotations

import math
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

import pipeline.logging as log
from pipeline.quantization.packed_checkpoint import dequantize_packed_weight, load_hybrid_checkpoint
from pipeline.rco.manifold import project_gradient, retraction, vector_transport
from pipeline.rco.option_db import RCO_ASSIGNMENT_FORMAT, load_option_db_manifest
from pipeline.selectors import get_named_module


@dataclass(frozen=True)
class RcoGumbelConfig:
    target_variable_bytes: int
    train_objective: str = "plain_kl"
    train_granularity_bytes: int = 1048576
    round_granularity_bytes: int = 65536
    steps: int = 300
    lr: float = 0.05
    tau_init: float = 1.0
    tau_min: float = 0.05
    batch_size: int = 1
    batches_per_step: int = 1
    temperature: float = 1.0
    log_interval: int = 10
    val_interval: int = 50
    val_max_batches: int = 32
    save_interval: int = 50
    seed: int = 123


class PackedWeightInterpolation(nn.Module):
    """Straight-through interpolation over pre-quantized packed module options."""

    def __init__(
        self,
        *,
        deltas: list[torch.Tensor],
        delta_option_indices: list[int],
        alpha: torch.Tensor,
        group_index: int,
        shared_state: dict[str, Any],
    ) -> None:
        super().__init__()
        if len(deltas) != len(delta_option_indices):
            raise ValueError(
                f"deltas and delta_option_indices length mismatch: "
                f"{len(deltas)} != {len(delta_option_indices)}"
            )
        for index, delta in enumerate(deltas):
            self.register_buffer(f"delta_{index}", delta)
        self.n_deltas = len(deltas)
        self.delta_option_indices = [int(index) for index in delta_option_indices]
        self.alpha = alpha
        self.group_index = int(group_index)
        self.shared_state = shared_state

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        override = self.shared_state.get("probs_override")
        if override is not None:
            probs = override[self.group_index].to(device=weight.device, dtype=torch.float32)
        else:
            probs = torch.softmax(self.alpha[self.group_index].to(weight.device), dim=0)
        result = weight
        for index, option_index in enumerate(self.delta_option_indices):
            delta = getattr(self, f"delta_{index}").to(device=weight.device, dtype=weight.dtype)
            result = result + probs[option_index] * delta
        return result


class PackedOptionInterpolatedModel:
    """Original RCO-style interpolated model backed by packed checkpoint options."""

    def __init__(
        self,
        *,
        model: Any,
        option_db: dict[str, Any],
        option_payloads: dict[str, dict[str, Any]],
        option_names: list[str],
        reference_option: str,
        device: str,
    ) -> None:
        self.model = model
        self.option_db = option_db
        self.option_payloads = option_payloads
        self.option_names = option_names
        self.reference_option = reference_option
        self.reference_index = option_names.index(reference_option)
        self.modules = list(option_db["modules"])
        self.module_names = [str(module["name"]) for module in self.modules]
        self.n_groups = len(self.modules)
        self.n_options = len(option_names)
        self.control_device = torch.device(device)
        self.costs_bytes = torch.tensor(
            [[float(module["costs"][option]) for option in option_names] for module in self.modules],
            dtype=torch.float32,
            device=self.control_device,
        )
        self.alpha = torch.zeros(
            self.n_groups,
            self.n_options,
            dtype=torch.float32,
            device=self.control_device,
            requires_grad=True,
        )
        self.shared_state: dict[str, Any] = {"probs_override": None}

    def setup(self) -> None:
        self.model.requires_grad_(False)
        quantized_by_option = {
            option_name: payload.get("quantized_modules") or {}
            for option_name, payload in self.option_payloads.items()
        }
        reference_modules = quantized_by_option[self.reference_option]
        log.info(
            f"RCO setup: modules={self.n_groups} options={self.option_names} "
            f"reference={self.reference_option}"
        )
        for group_index, module_name in enumerate(self.module_names):
            module = get_named_module(self.model, module_name)
            weight = getattr(module, "weight", None)
            if not isinstance(weight, torch.nn.Parameter):
                raise ValueError(f"RCO module {module_name!r} does not expose a Parameter weight.")
            ref_weight = dequantize_packed_weight(
                reference_modules[module_name],
                dtype=weight.dtype,
                device=weight.device,
            )
            weight.data.copy_(ref_weight)
            deltas: list[torch.Tensor] = []
            delta_option_indices: list[int] = []
            for option_index, option_name in enumerate(self.option_names):
                if option_name == self.reference_option:
                    continue
                option_weight = dequantize_packed_weight(
                    quantized_by_option[option_name][module_name],
                    dtype=torch.float32,
                    device=weight.device,
                )
                deltas.append((option_weight - ref_weight.float()).to(dtype=torch.bfloat16))
                delta_option_indices.append(option_index)
            parametrization = PackedWeightInterpolation(
                deltas=deltas,
                delta_option_indices=delta_option_indices,
                alpha=self.alpha,
                group_index=group_index,
                shared_state=self.shared_state,
            )
            torch.nn.utils.parametrize.register_parametrization(module, "weight", parametrization)
        self._init_alpha_uniform()

    def _init_alpha_uniform(self) -> None:
        with torch.no_grad():
            self.alpha.zero_()

    def init_alpha_from_assignments(self, assignments: dict[str, str], *, strength: float) -> None:
        with torch.no_grad():
            self.alpha.fill_(-float(strength))
            for group_index, module_name in enumerate(self.module_names):
                option_name = assignments.get(module_name)
                if option_name is None:
                    raise ValueError(f"Missing initial RCO assignment for module {module_name!r}")
                if option_name not in self.option_names:
                    raise ValueError(
                        f"Initial RCO assignment for {module_name!r} uses unknown option "
                        f"{option_name!r}; available={self.option_names}"
                    )
                self.alpha[group_index, self.option_names.index(option_name)] = float(strength)

    def set_probs_override(self, probs: torch.Tensor) -> None:
        self.shared_state["probs_override"] = probs

    def clear_probs_override(self) -> None:
        self.shared_state["probs_override"] = None

    def expected_budget_bytes(self) -> float:
        with torch.no_grad():
            probs = torch.softmax(self.alpha, dim=-1)
            return float((probs * self.costs_bytes).sum().item())

    def retract(self, target_variable_bytes: int, granularity_bytes: int) -> float:
        costs = self.costs_bytes / float(granularity_bytes)
        target = float(target_variable_bytes) / float(granularity_bytes)
        return retraction(self.alpha, costs, target, tol=1e-3) * float(granularity_bytes)

    def probabilities(self) -> torch.Tensor:
        with torch.no_grad():
            return torch.softmax(self.alpha, dim=-1)

    def prob_dict(self) -> dict[str, dict[str, float]]:
        probs = self.probabilities().detach().cpu()
        return {
            module_name: {
                option_name: float(probs[module_index, option_index].item())
                for option_index, option_name in enumerate(self.option_names)
            }
            for module_index, module_name in enumerate(self.module_names)
        }

    def cleanup(self) -> None:
        for module_name in self.module_names:
            module = get_named_module(self.model, module_name)
            torch.nn.utils.parametrize.remove_parametrizations(module, "weight", leave_parametrized=False)


def optimize_projected_gumbel_bank(
    *,
    interp: PackedOptionInterpolatedModel,
    teacher_model: Any | None,
    train_batches: list[dict[str, Any]],
    config: RcoGumbelConfig,
    device: str,
    val_batches: list[dict[str, Any]] | None = None,
    tokenizer: Any | None = None,
    processor: Any | None = None,
    dist_proxy_config: dict[str, Any] | None = None,
    dist_proxy_interval: int = 0,
    dist_proxy_output_dir: Path | None = None,
    checkpoint_callback: Callable[[int, dict[str, Any]], None] | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    torch.manual_seed(int(config.seed))
    costs_train = interp.costs_bytes / float(config.train_granularity_bytes)
    target_train = float(config.target_variable_bytes) / float(config.train_granularity_bytes)
    interp.retract(config.target_variable_bytes, config.train_granularity_bytes)
    optimizer = torch.optim.Adam([interp.alpha], lr=float(config.lr))
    history: list[dict[str, Any]] = []
    start_time = time.time()
    batch_order = list(range(len(train_batches)))
    if not batch_order:
        raise ValueError("RCO Gumbel optimizer received no train batches.")
    if config.train_objective not in {"plain_kl", "dist_proxy"}:
        raise ValueError(f"Unsupported RCO train objective: {config.train_objective!r}")
    if config.train_objective == "plain_kl" and teacher_model is None:
        raise ValueError("plain_kl RCO objective requires a teacher_model.")

    for step in range(int(config.steps)):
        progress = step / max(int(config.steps) - 1, 1)
        tau = max(float(config.tau_min), float(config.tau_init) * (float(config.tau_min) / float(config.tau_init)) ** progress)
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        n_evals = max(1, int(config.batches_per_step))
        selected_indices = torch.randperm(len(batch_order))[:n_evals].tolist()
        gumbel_noise = -torch.log(-torch.log(torch.rand_like(interp.alpha).clamp(1e-20, 1.0 - 1e-20)) + 1e-20)
        noisy_logits = (interp.alpha + gumbel_noise) / tau
        hard_indices = _budget_constrained_argmax(
            noisy_logits=noisy_logits,
            costs_bytes=interp.costs_bytes,
            target_variable_bytes=int(config.target_variable_bytes),
            granularity_bytes=int(config.train_granularity_bytes),
        )
        soft = torch.softmax(noisy_logits, dim=-1)
        hard_onehot = F.one_hot(hard_indices, interp.n_options).to(dtype=soft.dtype)
        st_probs = hard_onehot - soft.detach() + soft
        interp.set_probs_override(st_probs)

        step_loss: torch.Tensor | None = None
        for selected in selected_indices:
            batch = train_batches[batch_order[selected]]
            if config.train_objective == "dist_proxy":
                loss = _dist_proxy_teacher_path_kl_loss(
                    student_model=interp.model,
                    example=batch,
                    device=device,
                )
            else:
                loss = _teacher_kl_loss(
                    student_model=interp.model,
                    teacher_model=teacher_model,
                    batch=batch,
                    device=device,
                    temperature=float(config.temperature),
                )
            total_loss += float(loss.detach().cpu())
            loss = loss / float(n_evals)
            step_loss = loss if step_loss is None else step_loss + loss
        if step_loss is None:
            raise AssertionError("RCO Gumbel step selected no train batches.")
        step_loss.backward()

        interp.clear_probs_override()
        if interp.alpha.grad is not None:
            project_gradient(interp.alpha, costs_train)
        grad_norm = float(interp.alpha.grad.norm().item()) if interp.alpha.grad is not None else 0.0
        optimizer.step()
        interp.retract(config.target_variable_bytes, config.train_granularity_bytes)
        vector_transport(optimizer, interp.alpha, costs_train)

        with torch.no_grad():
            probs = torch.softmax(interp.alpha, dim=-1)
            entropy = float((-(probs * probs.clamp_min(1e-12).log()).sum(dim=-1).mean()).item())
            max_probs = probs.max(dim=-1).values
            argmax_indices = probs.argmax(dim=-1)
            argmax_counts = Counter(interp.option_names[int(index)] for index in argmax_indices.detach().cpu().tolist())
            hard_counts = Counter(interp.option_names[int(index)] for index in hard_indices.detach().cpu().tolist())
            expected_budget = float((probs * interp.costs_bytes).sum().item())
            hard_budget = float(
                interp.costs_bytes[torch.arange(interp.n_groups, device=interp.control_device), hard_indices].sum().item()
            )

        entry = {
            "step": int(step),
            "loss": total_loss / float(n_evals),
            "tau": float(tau),
            "expected_variable_mib": expected_budget / 1048576.0,
            "hard_sample_variable_mib": hard_budget / 1048576.0,
            "entropy": entropy,
            "mean_max_probability": float(max_probs.mean().item()),
            "n_decided": int((max_probs > 0.9).sum().item()),
            "argmax_counts": dict(sorted(argmax_counts.items())),
            "hard_sample_counts": dict(sorted(hard_counts.items())),
            "grad_norm": grad_norm,
        }
        history.append(entry)
        should_validate = (
            val_batches is not None
            and int(config.val_interval) > 0
            and (step == 0 or step == int(config.steps) - 1 or step % int(config.val_interval) == 0)
        )
        if should_validate:
            entry.update(
                _validation_metrics(
                    interp=interp,
                    teacher_model=teacher_model,
                    val_batches=val_batches or [],
                    config=config,
                    device=device,
                )
            )
        should_dist_proxy = (
            dist_proxy_config is not None
            and int(dist_proxy_interval) > 0
            and should_validate
            and (step == 0 or step == int(config.steps) - 1 or step % int(dist_proxy_interval) == 0)
        )
        if should_dist_proxy:
            entry.update(
                _dist_proxy_metrics(
                    interp=interp,
                    tokenizer=tokenizer,
                    processor=processor,
                    config=dist_proxy_config or {},
                    device=device,
                    seed=int(config.seed),
                    step=step,
                    output_dir=dist_proxy_output_dir,
                    target_variable_bytes=int(config.target_variable_bytes),
                    byte_granularity=int(config.round_granularity_bytes),
                )
            )
        if step == 0 or step == int(config.steps) - 1 or step % int(config.log_interval) == 0:
            elapsed = time.time() - start_time
            steps_done = step + 1
            eta = (elapsed / steps_done) * max(int(config.steps) - steps_done, 0)
            val_text = ""
            if "val_soft_kl" in entry:
                val_text = (
                    f" val_soft={entry['val_soft_kl']:.6f}"
                    f" val_round={entry['val_rounded_kl']:.6f}"
                    f" round={entry['rounded_counts']}"
                )
            dist_proxy_text = ""
            if "dist_proxy_kl_mean" in entry:
                dist_proxy_text = (
                    f" dist_proxy={entry['dist_proxy_kl_mean']:.6f}"
                    f"/{entry['dist_proxy_kl_p95']:.6f}"
                    f" top1={entry['dist_proxy_top1_agree']:.6f}"
                )
            log.info(
                f"[RCO {step:04d}] KL={entry['loss']:.6f} "
                f"Ebytes={entry['expected_variable_mib']:.1f}MiB "
                f"Hbytes={entry['hard_sample_variable_mib']:.1f}MiB "
                f"tau={tau:.4f} ent={entropy:.3f} "
                f"decided={entry['n_decided']}/{interp.n_groups} "
                f"argmax={entry['argmax_counts']} hard={entry['hard_sample_counts']} "
                f"grad={grad_norm:.4f}{val_text}{dist_proxy_text} "
                f"ETA={int(eta // 60)}m{int(eta % 60):02d}s"
            )
        if checkpoint_callback is not None and int(config.save_interval) > 0 and (
            step == 0 or step == int(config.steps) - 1 or step % int(config.save_interval) == 0
        ):
            checkpoint_callback(step, _current_assignment_payload(interp=interp, config=config, history=history))
        torch.cuda.empty_cache()

    prob_dict = interp.prob_dict()
    assignment_payload = round_probabilities_with_budget(
        option_db=interp.option_db,
        probabilities=prob_dict,
        option_names=interp.option_names,
        target_variable_bytes=int(config.target_variable_bytes),
        byte_granularity=int(config.round_granularity_bytes),
    )
    metadata = {
        "solver": "projected_gumbel_bank",
        "target_variable_bytes": int(config.target_variable_bytes),
        "expected_variable_bytes": int(round(interp.expected_budget_bytes())),
        "probabilities": prob_dict,
        "history": history,
        "config": config.__dict__,
    }
    return assignment_payload["assignments"], {**assignment_payload, **metadata}


def _current_assignment_payload(
    *,
    interp: PackedOptionInterpolatedModel,
    config: RcoGumbelConfig,
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    prob_dict = interp.prob_dict()
    assignment_payload = round_probabilities_with_budget(
        option_db=interp.option_db,
        probabilities=prob_dict,
        option_names=interp.option_names,
        target_variable_bytes=int(config.target_variable_bytes),
        byte_granularity=int(config.round_granularity_bytes),
    )
    return {
        **assignment_payload,
        "solver": "projected_gumbel_bank",
        "target_variable_bytes": int(config.target_variable_bytes),
        "expected_variable_bytes": int(round(interp.expected_budget_bytes())),
        "probabilities": prob_dict,
        "history": history,
        "config": config.__dict__,
    }


def _validation_metrics(
    *,
    interp: PackedOptionInterpolatedModel,
    teacher_model: Any | None,
    val_batches: list[dict[str, Any]],
    config: RcoGumbelConfig,
    device: str,
) -> dict[str, Any]:
    n_batches = min(len(val_batches), max(1, int(config.val_max_batches)))
    if n_batches == 0:
        return {}
    with torch.no_grad():
        if config.train_objective == "dist_proxy":
            soft_kl = _mean_dist_proxy_teacher_path_kl_loss(
                student_model=interp.model,
                examples=val_batches[:n_batches],
                device=device,
            )
        else:
            if teacher_model is None:
                raise ValueError("plain_kl RCO validation requires a teacher_model.")
            soft_kl = _mean_teacher_kl_loss(
                student_model=interp.model,
                teacher_model=teacher_model,
                batches=val_batches[:n_batches],
                device=device,
                temperature=float(config.temperature),
            )
        rounded_payload = round_probabilities_with_budget(
            option_db=interp.option_db,
            probabilities=interp.prob_dict(),
            option_names=interp.option_names,
            target_variable_bytes=int(config.target_variable_bytes),
            byte_granularity=int(config.round_granularity_bytes),
        )
        rounded_probs = _assignment_one_hot(
            interp=interp,
            assignments=rounded_payload["assignments"],
        )
        interp.set_probs_override(rounded_probs)
        try:
            if config.train_objective == "dist_proxy":
                rounded_kl = _mean_dist_proxy_teacher_path_kl_loss(
                    student_model=interp.model,
                    examples=val_batches[:n_batches],
                    device=device,
                )
            else:
                if teacher_model is None:
                    raise ValueError("plain_kl RCO validation requires a teacher_model.")
                rounded_kl = _mean_teacher_kl_loss(
                    student_model=interp.model,
                    teacher_model=teacher_model,
                    batches=val_batches[:n_batches],
                    device=device,
                    temperature=float(config.temperature),
                )
        finally:
            interp.clear_probs_override()
    return {
        "val_batches": int(n_batches),
        "val_soft_kl": float(soft_kl),
        "val_rounded_kl": float(rounded_kl),
        "rounded_variable_mib": float(rounded_payload["variable_bytes"]) / 1048576.0,
        "rounded_counts": dict(sorted(Counter(rounded_payload["assignments"].values()).items())),
    }


def _dist_proxy_metrics(
    *,
    interp: PackedOptionInterpolatedModel,
    tokenizer: Any | None,
    processor: Any | None,
    config: dict[str, Any],
    device: str,
    seed: int,
    step: int,
    output_dir: Path | None,
    target_variable_bytes: int,
    byte_granularity: int,
) -> dict[str, Any]:
    if tokenizer is None:
        raise ValueError("RCO dist-proxy eval requires a tokenizer.")
    from pipeline.evaluation.distribution_proxy import run_distribution_proxy_eval

    rounded_payload = round_probabilities_with_budget(
        option_db=interp.option_db,
        probabilities=interp.prob_dict(),
        option_names=interp.option_names,
        target_variable_bytes=int(target_variable_bytes),
        byte_granularity=int(byte_granularity),
    )
    rounded_probs = _assignment_one_hot(interp=interp, assignments=rounded_payload["assignments"])
    interp.set_probs_override(rounded_probs)
    try:
        results = run_distribution_proxy_eval(
            candidate_model=interp.model,
            tokenizer=tokenizer,
            processor=processor,
            config=config,
            device=device,
            seed=seed,
        )
    finally:
        interp.clear_probs_override()

    if output_dir is not None:
        step_dir = Path(output_dir) / f"step_{int(step):05d}"
        step_dir.mkdir(parents=True, exist_ok=True)
        (step_dir / "dist_proxy_results.json").write_text(
            json.dumps(results["results"], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (step_dir / "dist_proxy_by_slice.json").write_text(
            json.dumps(results["results"]["by_slice"], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (step_dir / "metrics.json").write_text(
            json.dumps(results["metrics"], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        with (step_dir / "per_prompt_summary.jsonl").open("w", encoding="utf-8") as handle:
            for item in results["per_prompt"]:
                handle.write(json.dumps(item, sort_keys=True) + "\n")

    overall = results["results"]["overall"]
    by_slice = results["results"]["by_slice"]
    log.info(
        f"RCO dist-proxy step={step}: kl={float(overall.get('kl_mean', 0.0)):.6f}"
        f"/{float(overall.get('kl_p95', 0.0)):.6f} "
        f"top1={float(overall.get('top1_agree', 0.0)):.6f} "
        f"counts={rounded_payload['option_counts']}"
    )
    return {
        "dist_proxy_step": int(step),
        "dist_proxy_kl_mean": float(overall.get("kl_mean", 0.0)),
        "dist_proxy_kl_p95": float(overall.get("kl_p95", 0.0)),
        "dist_proxy_top1_agree": float(overall.get("top1_agree", 0.0)),
        "dist_proxy_confident_flip_rate": float(overall.get("confident_flip_rate", 0.0)),
        "dist_proxy_bf16_path_nll_gap": float(overall.get("bf16_path_nll_gap", 0.0)),
        "dist_proxy_n_prompts": int(overall.get("n_prompts", 0)),
        "dist_proxy_counts": dict(sorted(rounded_payload["option_counts"].items())),
        "dist_proxy_by_slice_kl_mean": {
            str(name): float(item.get("kl_mean", 0.0))
            for name, item in sorted(by_slice.items())
        },
    }


def _mean_teacher_kl_loss(
    *,
    student_model: Any,
    teacher_model: Any,
    batches: list[dict[str, Any]],
    device: str,
    temperature: float,
) -> float:
    total = 0.0
    for batch in batches:
        loss = _teacher_kl_loss(
            student_model=student_model,
            teacher_model=teacher_model,
            batch=batch,
            device=device,
            temperature=temperature,
        )
        total += float(loss.detach().cpu())
    return total / float(max(len(batches), 1))


def load_dist_proxy_teacher_path_examples(
    *,
    config: dict[str, Any],
    tokenizer: Any,
    processor: Any | None,
    seed: int,
    train_prompts: int,
    val_prompts: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load cached dist-proxy teacher paths and split them for differentiable RCO."""
    from pipeline.evaluation.distribution_proxy import (
        _load_teacher_cache,
        _resolve_stop_token_ids,
        _resolve_teacher_cache_config,
        _teacher_cache_key,
        _teacher_cache_path,
        load_distribution_prompt_records,
        resolve_distribution_proxy_config,
    )

    resolved = resolve_distribution_proxy_config(config)
    teacher_cfg = dict(resolved["teacher"])
    teacher_dtype_name = str(teacher_cfg.get("dtype", resolved.get("dtype", "bfloat16")))
    data_cfg = dict(resolved["data"])
    generation_cfg = dict(resolved.get("generation") or {})
    metric_cfg = dict(resolved.get("metrics") or {})
    top_k = int(metric_cfg["top_k"])
    path_length = int(generation_cfg["path_length"])
    prompt_records, data_snapshot = load_distribution_prompt_records(
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        processor=processor,
        seed=seed,
    )
    stop_token_ids = _resolve_stop_token_ids(tokenizer=tokenizer, generation_cfg=generation_cfg)
    teacher_cache_cfg = _resolve_teacher_cache_config(resolved.get("teacher_cache"))
    teacher_cache_key = _teacher_cache_key(
        teacher_cfg=teacher_cfg,
        teacher_dtype_name=teacher_dtype_name,
        prompt_records=prompt_records,
        top_k=top_k,
        path_length=path_length,
        stop_token_ids=stop_token_ids,
    )
    teacher_cache_path = _teacher_cache_path(
        cache_cfg=teacher_cache_cfg,
        cache_key=teacher_cache_key,
    )
    if teacher_cache_path is None:
        raise RuntimeError("dist-proxy RCO objective requires an enabled teacher cache.")
    teacher_cache_payload = _load_teacher_cache(path=teacher_cache_path, cache_key=teacher_cache_key)
    if teacher_cache_payload is None:
        raise RuntimeError(
            "dist-proxy RCO objective requires a cache hit; "
            f"missing teacher cache at {teacher_cache_path}"
        )
    entries = teacher_cache_payload.get("entries")
    if not isinstance(entries, list) or len(entries) != len(prompt_records):
        raise RuntimeError(
            "dist-proxy RCO teacher cache has invalid entries: "
            f"records={len(prompt_records)} entries={len(entries) if isinstance(entries, list) else 'invalid'}"
        )
    total_requested = int(train_prompts) + int(val_prompts)
    if total_requested <= 0:
        raise ValueError("dist-proxy RCO needs at least one train or validation prompt.")
    if total_requested > len(prompt_records):
        raise ValueError(
            f"dist-proxy RCO requested {total_requested} prompts, but only {len(prompt_records)} are available."
        )
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    shuffled = torch.randperm(len(prompt_records), generator=generator).tolist()
    train_indices = shuffled[: int(train_prompts)]
    val_indices = shuffled[int(train_prompts) : total_requested]

    def build_examples(indices: list[int]) -> list[dict[str, Any]]:
        return [
            {
                "record": prompt_records[index],
                "teacher_entry": entries[index],
            }
            for index in indices
        ]

    snapshot = {
        **data_snapshot,
        "objective": "dist_proxy_teacher_path",
        "teacher_cache_path": str(teacher_cache_path),
        "teacher_cache_key": teacher_cache_key,
        "top_k": top_k,
        "path_length": path_length,
        "train_prompts": int(train_prompts),
        "val_prompts": int(val_prompts),
        "train_slice_counts": _slice_counts_for_indices(prompt_records, train_indices),
        "val_slice_counts": _slice_counts_for_indices(prompt_records, val_indices),
    }
    return build_examples(train_indices), build_examples(val_indices), snapshot


def _slice_counts_for_indices(records: list[dict[str, Any]], indices: list[int]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for index in indices:
        counts[str(records[index].get("slice") or "unknown")] += 1
    return dict(sorted(counts.items()))


def _mean_dist_proxy_teacher_path_kl_loss(
    *,
    student_model: Any,
    examples: list[dict[str, Any]],
    device: str,
) -> float:
    total = 0.0
    for example in examples:
        loss = _dist_proxy_teacher_path_kl_loss(
            student_model=student_model,
            example=example,
            device=device,
        )
        total += float(loss.detach().cpu())
    return total / float(max(len(examples), 1))


def _dist_proxy_teacher_path_kl_loss(
    *,
    student_model: Any,
    example: dict[str, Any],
    device: str,
) -> torch.Tensor:
    record = example["record"]
    teacher_entry = example["teacher_entry"]
    prompt_ids = torch.tensor([record["input_ids"]], dtype=torch.long, device=device)
    bf16_tokens = [int(token) for token in teacher_entry["bf16_tokens"]]
    if not bf16_tokens:
        raise RuntimeError(f"dist-proxy RCO prompt {record.get('id')} has an empty teacher path.")
    tail = torch.tensor([bf16_tokens], dtype=prompt_ids.dtype, device=device)
    input_ids = torch.cat([prompt_ids, tail], dim=1)
    attention_mask = input_ids.new_ones(input_ids.shape)
    forward_kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
    outputs = student_model(**forward_kwargs)
    logits = outputs.logits.float()
    prompt_len = int(prompt_ids.shape[1])
    start = prompt_len - 1
    end = start + len(bf16_tokens)
    candidate_logits = logits[0, start:end, :]
    vocab_size = int(teacher_entry["vocab_size"])
    if int(candidate_logits.shape[-1]) != vocab_size:
        raise RuntimeError(
            "Cached teacher and candidate logits have different vocab sizes: "
            f"teacher={vocab_size}, candidate={int(candidate_logits.shape[-1])}"
        )
    top_indices = teacher_entry["top_indices"].to(device=device, dtype=torch.long)
    top_logp = teacher_entry["top_logp"].to(device=device, dtype=torch.float32)
    p_tail = teacher_entry["p_tail"].to(device=device, dtype=torch.float32)
    candidate_logz = torch.logsumexp(candidate_logits, dim=-1, keepdim=True)
    top_logq = candidate_logits.gather(-1, top_indices) - candidate_logz
    top_p = top_logp.exp()
    kl = (top_p * (top_logp - top_logq)).sum(dim=-1)
    if int(top_indices.shape[-1]) < vocab_size:
        top_q = top_logq.exp()
        q_tail = torch.clamp(1.0 - top_q.sum(dim=-1), min=1e-30)
        kl = kl + p_tail * (torch.log(p_tail) - torch.log(q_tail))
    weights = torch.tensor(
        [_dist_proxy_position_weight(index) for index in range(len(bf16_tokens))],
        dtype=torch.float32,
        device=device,
    )
    return (kl * weights).sum() / weights.sum().clamp_min(1e-12)


def _dist_proxy_position_weight(index: int) -> float:
    position = int(index) + 1
    if position <= 4:
        return 4.0
    if position <= 16:
        return 2.0
    return 1.0


def _assignment_one_hot(
    *,
    interp: PackedOptionInterpolatedModel,
    assignments: dict[str, str],
) -> torch.Tensor:
    indices = []
    for module_name in interp.module_names:
        option_name = assignments[module_name]
        indices.append(interp.option_names.index(option_name))
    return F.one_hot(
        torch.tensor(indices, dtype=torch.long, device=interp.control_device),
        interp.n_options,
    ).to(dtype=torch.float32)


def round_probabilities_with_budget(
    *,
    option_db: dict[str, Any],
    probabilities: dict[str, dict[str, float]],
    option_names: list[str],
    target_variable_bytes: int,
    byte_granularity: int,
) -> dict[str, Any]:
    modules = list(option_db["modules"])
    states: dict[int, tuple[float, tuple[str, ...], int]] = {0: (0.0, (), 0)}
    for module in modules:
        module_name = str(module["name"])
        next_states: dict[int, tuple[float, tuple[str, ...], int]] = {}
        for used_units, (value_so_far, assignment_so_far, bytes_so_far) in states.items():
            for option in option_names:
                cost_bytes = int(module["costs"][option])
                total_bytes = bytes_so_far + cost_bytes
                if total_bytes > target_variable_bytes:
                    continue
                total_units = used_units + math.ceil(cost_bytes / byte_granularity)
                value = value_so_far + math.log(max(float(probabilities[module_name][option]), 1e-12))
                previous = next_states.get(total_units)
                if previous is None or (value, -total_bytes) > (previous[0], -previous[2]):
                    next_states[total_units] = (value, (*assignment_so_far, option), total_bytes)
        if not next_states:
            raise ValueError(f"No feasible RCO rounding state after {module_name!r}")
        states = _prune_round_states(next_states)
    best_units, (best_value, best_options, best_bytes) = max(
        states.items(),
        key=lambda item: (item[1][0], item[0], item[1][2]),
    )
    assignments = {
        str(module["name"]): option
        for module, option in zip(modules, best_options)
    }
    return {
        "format": RCO_ASSIGNMENT_FORMAT,
        "assignments": assignments,
        "score": float(best_value),
        "variable_bytes": int(best_bytes),
        "variable_units": int(best_units),
        "target_variable_bytes": int(target_variable_bytes),
        "byte_granularity": int(byte_granularity),
        "option_counts": dict(sorted(Counter(assignments.values()).items())),
    }


def load_option_payloads(option_db: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(entry["name"]): load_hybrid_checkpoint(Path(str(entry["path"])))
        for entry in option_db["options"]
    }


def _budget_constrained_argmax(
    *,
    noisy_logits: torch.Tensor,
    costs_bytes: torch.Tensor,
    target_variable_bytes: int,
    granularity_bytes: int,
) -> torch.Tensor:
    logits = noisy_logits.detach().cpu()
    costs = costs_bytes.detach().cpu()
    n_groups, n_options = logits.shape
    budget_units = int(target_variable_bytes // granularity_bytes)
    states: dict[int, tuple[float, tuple[int, ...], int]] = {0: (0.0, (), 0)}
    for group_index in range(n_groups):
        next_states: dict[int, tuple[float, tuple[int, ...], int]] = {}
        for units, (value_so_far, assignment_so_far, bytes_so_far) in states.items():
            for option_index in range(n_options):
                cost_bytes = int(costs[group_index, option_index].item())
                total_bytes = bytes_so_far + cost_bytes
                if total_bytes > target_variable_bytes:
                    continue
                total_units = units + math.ceil(cost_bytes / granularity_bytes)
                value = value_so_far + float(logits[group_index, option_index].item())
                previous = next_states.get(total_units)
                if previous is None or (value, total_bytes) > (previous[0], previous[2]):
                    next_states[total_units] = (value, (*assignment_so_far, option_index), total_bytes)
        if not next_states:
            raise ValueError("No feasible hard RCO Gumbel assignment.")
        states = _prune_round_states(next_states)
    _, (_, best_options, _) = max(states.items(), key=lambda item: (item[1][0], item[0], item[1][2]))
    return torch.tensor(best_options, dtype=torch.long, device=noisy_logits.device)


def _prune_round_states(
    states: dict[int, tuple[float, tuple[Any, ...], int]],
) -> dict[int, tuple[float, tuple[Any, ...], int]]:
    pruned: dict[int, tuple[float, tuple[Any, ...], int]] = {}
    best_value = -float("inf")
    for units in sorted(states):
        value, assignment, actual_bytes = states[units]
        if value > best_value:
            pruned[units] = (value, assignment, actual_bytes)
            best_value = value
    return pruned


def _teacher_kl_loss(
    *,
    student_model: Any,
    teacher_model: Any,
    batch: dict[str, Any],
    device: str,
    temperature: float,
) -> torch.Tensor:
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    forward_kwargs = {"input_ids": input_ids}
    if attention_mask is not None:
        forward_kwargs["attention_mask"] = attention_mask
    with torch.no_grad():
        teacher_logits = teacher_model(**forward_kwargs).logits[:, :-1, :].float()
        teacher_log_probs = torch.log_softmax(teacher_logits / float(temperature), dim=-1)
        teacher_probs = teacher_log_probs.exp()
    student_logits = student_model(**forward_kwargs).logits[:, :-1, :].float()
    student_log_probs = torch.log_softmax(student_logits / float(temperature), dim=-1)
    per_token_kl = (teacher_probs * (teacher_log_probs - student_log_probs)).sum(dim=-1)
    return per_token_kl.mean() * (float(temperature) ** 2)
