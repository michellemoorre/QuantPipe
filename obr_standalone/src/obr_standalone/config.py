"""YAML configuration model for the standalone OBR package."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Optional, TypeVar, get_args, get_origin, get_type_hints


T = TypeVar("T")


@dataclass(frozen=True)
class ModelConfig:
    family: str = "llama"
    input_model: str = "meta-llama/Llama-2-7b-hf"
    dtype: str = "bf16"
    model_max_length: int = 2048


@dataclass(frozen=True)
class RotationConfig:
    enabled: bool = False
    optimized_rotation_path: Optional[str] = None
    train_rotations: bool = False


@dataclass(frozen=True)
class CalibrationConfig:
    dataset: str = "wikitext2"
    nsamples: int = 128
    seqlen: int = 2048
    seed: int = 0


@dataclass(frozen=True)
class CompressionConfig:
    w_bits: int = 4
    w_groupsize: int = 64
    w_symmetric: bool = True
    w_clip: bool = True
    module_weight_specs: dict[str, dict[str, Any]] = field(default_factory=dict)
    sparsity_ratio: Optional[float] = None
    prune_n: int = 4
    prune_m: int = 8
    percdamp: float = 0.01
    obr_alpha: float = 0.5
    obr_alpha_final: Optional[float] = None
    qep_alpha: float = 0.5
    pruning_only: bool = False
    quant_fit_mode: str = "post_prune_comp"
    gptq_quant_mode: str = "full"
    prune_score: str = "wanda"
    ria_alpha: float = 0.5
    obr_rtn: bool = False
    permutation: str = "none"
    permutation_reverse: bool = False
    max_obr_layers: Optional[int] = None
    debug_sync: bool = False
    profile_stdout: bool = True


@dataclass(frozen=True)
class BackendConfig:
    name: str = "exact_quantopt"
    row_batch_size: int = 4096
    pcg_iters: int = 24
    pcg_preconditioner: str = "jacobi"
    prune_score_alpha: float = 1.0
    prune_flow_mode: str = "none"
    prune_flow_steps: int = 0
    prune_flow_eta: float = 0.1
    prune_flow_refresh_every: int = 1
    prune_flow_inner_pcg_iters: Optional[int] = None
    prune_flow_log_interval: int = 0
    eoq_steps: int = 64
    eoq_lr_mask: float = 0.03
    eoq_lr_scale: float = 0.01
    eoq_tau_start: float = 0.3
    eoq_tau_end: float = 0.05
    eoq_row_batch_size: int = 512
    eoq_scale_refit_sweeps: int = 4
    eoq_init_logit_gap: float = 2.0
    eoq_logit_noise: float = 0.001
    eoq_grad_clip: float = 1.0
    eoq_trace_interval: int = 0
    eoq_trace_hard_eval: bool = False
    eoq_finalize_best_trace: bool = False
    eoq_objective: str = "reconstruction"
    eoq_mask_parameterization: str = "coord"
    eoq_subset_temperature: float = 1.0
    eoq_oracle_distill_tau_start: float = 0.1
    eoq_oracle_distill_tau_end: float = 0.1
    eoq_oracle_distill_model_tau: float = 1.0
    eoq_oracle_distill_scale_loss_weight: float = 0.0
    eoq_oracle_mirror_eta_scale: float = 1.0
    eoq_oracle_target_mode: str = "raw"
    eoq_oracle_teacher_mode: str = "softmax"
    eoq_oracle_diagnostics: bool = False
    eoq_oracle_row_batch_size: int = 64
    eoq_oracle_eps: float = 1e-12
    eoq_postquant_diagnostics: bool = False
    eoq_postquant_polish_mode: str = "none"
    eoq_postquant_polish_steps: int = 0
    eoq_postquant_polish_accept: bool = True
    eoq_discrete_diagnostics: bool = False
    eoq_discrete_diagnostics_row_batch_size: int = 64
    eoq_discrete_polish_mode: str = "none"
    eoq_discrete_polish_rounds: int = 0
    eoq_discrete_polish_budget_frac: float = 0.001
    eoq_discrete_polish_scale_refit_sweeps: Optional[int] = None
    eoq_discrete_polish_eps: float = 1e-12
    eoq_discrete_polish_accept: bool = True
    eoq_discrete_support_target_mode: str = "postquant_block8"
    eoq_inactive_target: str = "raw"
    eoq_compute_exact_baseline: bool = False
    kfac_g_mode: str = "identity"
    kfac_g_transform: str = "raw"
    kfac_g_alpha: float = 1.0
    kfac_g_damping: float = 0.0
    kfac_g_rho: float = 1.0
    kfac_g_corr_clip: Optional[float] = None
    kfac_g_spectral_clip_min: Optional[float] = None
    kfac_g_spectral_clip_max: Optional[float] = None
    kfac_g_spectral_delta_neg: Optional[float] = None
    kfac_g_spectral_delta_pos: Optional[float] = None
    kfac_g_max_rows: Optional[int] = None
    kfac_warm_start: str = "none"
    kfac_warm_start_iters: int = 24
    kfac_pcg_log_residual: bool = False


@dataclass(frozen=True)
class EvaluationConfig:
    ppl_eval: bool = True
    ppl_max_samples: Optional[int] = None
    ppl_batch_size: int = 1
    lm_eval: bool = False
    load_qmodel_path: Optional[str] = None
    save_qmodel_path: Optional[str] = None


@dataclass(frozen=True)
class RuntimeConfig:
    run_root: str = "/workspace/obr/runs/obr_standalone"
    checkpoint_root: str = "/workspace/obr/checkpoints"


@dataclass(frozen=True)
class StandaloneConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    rotation: RotationConfig = field(default_factory=RotationConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    compression: CompressionConfig = field(default_factory=CompressionConfig)
    backend: BackendConfig = field(default_factory=BackendConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


def load_config(path: str | Path) -> StandaloneConfig:
    """Load a standalone OBR YAML config."""

    config_path = Path(path)
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - dependency comes from repo env.
        raise RuntimeError("PyYAML is required to load OBR standalone configs") from exc

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Config must be a mapping, got {type(raw).__name__}")
    return _dataclass_from_mapping(StandaloneConfig, raw)


def _dataclass_from_mapping(cls: type[T], raw: dict[str, Any]) -> T:
    if not is_dataclass(cls):
        raise TypeError(f"{cls!r} is not a dataclass type")

    known = {field.name: field for field in fields(cls)}
    type_hints = get_type_hints(cls)
    unknown = sorted(set(raw) - set(known))
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {', '.join(unknown)}")

    kwargs: dict[str, Any] = {}
    for name, dataclass_field in known.items():
        if name not in raw:
            continue
        value = raw[name]
        target_type = _resolve_optional_type(type_hints[name])
        if is_dataclass(target_type):
            if not isinstance(value, dict):
                raise TypeError(f"Config section {name!r} must be a mapping")
            kwargs[name] = _dataclass_from_mapping(target_type, value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def _resolve_optional_type(type_hint: Any) -> Any:
    origin = get_origin(type_hint)
    if origin is None:
        return type_hint
    args = [arg for arg in get_args(type_hint) if arg is not type(None)]
    if len(args) == 1:
        return args[0]
    return type_hint
