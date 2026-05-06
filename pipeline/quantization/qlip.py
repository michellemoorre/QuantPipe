from __future__ import annotations

import fnmatch
from typing import Any

import torch

import pipeline.logging as log
from pipeline.quantization.spinquant_ptq import ActQuantizer
from pipeline.selectors import (
    filter_named_modules,
    is_excluded_module_name,
    iter_named_linear_modules,
    resolve_excluded_module_names,
    validate_protected_module_selection,
)

try:
    from qlip.adapters import BaseAdapter
except ImportError:  # pragma: no cover - local unit tests may not have qlip installed
    class BaseAdapter(torch.nn.Module):
        def __init__(self, detach_input: bool = False) -> None:
            super().__init__()
            self.detach_input = detach_input
            self.enabled = True

        def enable(self, value: bool) -> None:
            self.enabled = value

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if not self.enabled:
                return x.detach() if self.detach_input else x
            if self.detach_input:
                x = x.detach()
            return self.apply_adapter(x)

        def apply_adapter(self, x: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError


class SpinQuantActivationAdapter(BaseAdapter):
    """Dynamic groupwise activation quantization matching SpinQuant semantics."""

    def __init__(self, bits: int, groupsize: int = -1, sym: bool = True) -> None:
        super().__init__(detach_input=False)
        self.bits = int(bits)
        self.groupsize = int(groupsize)
        self.sym = bool(sym)
        self.register_buffer("_sq_bits", torch.tensor(self.bits, dtype=torch.int32))
        self.register_buffer("_sq_groupsize", torch.tensor(self.groupsize, dtype=torch.int32))
        self.register_buffer("_sq_sym", torch.tensor(int(self.sym), dtype=torch.int32))
        self.quantizer = ActQuantizer()
        self.quantizer.configure(bits=self.bits, groupsize=self.groupsize, sym=self.sym)

    def apply_adapter(self, x: torch.Tensor) -> torch.Tensor:
        return self.quantizer(x)


class CompositeQuantizationManager:
    """Keep QLIP quantization manager and auxiliary adapter managers in one runtime handle."""

    def __init__(
        self,
        primary_manager: Any,
        *,
        persistent_aux_managers: list[Any] | None = None,
        removable_aux_managers: list[Any] | None = None,
    ) -> None:
        self.primary_manager = primary_manager
        self.persistent_aux_managers = list(persistent_aux_managers or [])
        self.removable_aux_managers = list(removable_aux_managers or [])

    def make_param_groups(self, model: Any) -> Any:
        groups = []
        for manager in self._iter_managers():
            make_param_groups = getattr(manager, "make_param_groups", None)
            if not callable(make_param_groups):
                continue
            manager_groups = make_param_groups(model)
            if manager_groups is None:
                continue
            if isinstance(manager_groups, list):
                groups.extend(manager_groups)
            else:
                groups.append(manager_groups)
        return groups

    def get_quantizers(self) -> dict[Any, Any]:
        quantizers = {}
        for manager in self._iter_managers():
            get_quantizers = getattr(manager, "get_quantizers", None)
            if not callable(get_quantizers):
                continue
            quantizers.update(get_quantizers())
        return quantizers

    def enable(self, value: bool) -> None:
        for manager in self._iter_managers():
            enable = getattr(manager, "enable", None)
            if callable(enable):
                enable(value)

    def remove(self, leave_parametrized: bool = False) -> None:
        remove = getattr(self.primary_manager, "remove", None)
        if callable(remove):
            remove(leave_parametrized=leave_parametrized)

        aux_managers = [] if leave_parametrized else self.persistent_aux_managers
        aux_managers = [*aux_managers, *self.removable_aux_managers]
        for manager in aux_managers:
            aux_remove = getattr(manager, "remove", None)
            if callable(aux_remove):
                aux_remove(leave_parametrized=leave_parametrized)

    def _iter_managers(self) -> list[Any]:
        return [
            manager
            for manager in (
                self.primary_manager,
                *self.persistent_aux_managers,
                *self.removable_aux_managers,
            )
            if manager is not None
        ]


def describe_qlip_quantization(config: dict[str, Any]) -> str:
    schedule_cfg = config.get("bitwidth_schedule")
    if schedule_cfg:
        bits = [
            int(
                schedule_cfg.get("default_n_bit")
                or schedule_cfg.get("default_bits")
                or config["weights"]["n_bit"]
            )
        ]
        bits.extend(
            int(group.get("n_bit") or group.get("bits"))
            for group in (schedule_cfg.get("groups") or [])
        )
        bit_text = "/".join(f"W{bit}" for bit in sorted(set(bits)))
        return f"{bit_text}  |  mixed-bit {config.get('method', 'qlip')}"
    if is_weights_only_config(config):
        return f"W{config['weights']['n_bit']}  |  weight-only"
    activations_cfg = resolve_activation_config(config)
    return (
        f"W{config['weights']['n_bit']}A{activations_cfg['n_bit']}  |  "
        f"mode: {config.get('quantization_mode', 'static')}"
    )


def requires_qlip_calibration(model: Any, config: dict[str, Any]) -> bool:
    if is_weights_only_config(config):
        return False
    quantization_mode = config.get("quantization_mode", "dynamic")
    if quantization_mode != "dynamic":
        return True

    weights_cfg = config["weights"]
    activations_cfg = resolve_activation_config(config)
    except_layers = resolve_excluded_linear_layer_names(model, config)
    shared_kwargs = {
        "weights_scheme": {
            "type": weights_cfg["type"],
            "n_bit": int(weights_cfg["n_bit"]),
            "symmetric": bool(weights_cfg["symmetric"]),
        },
        "weights_granularity": weights_cfg["granularity"],
        "activations_scheme": {
            "type": activations_cfg["type"],
            "n_bit": int(activations_cfg["n_bit"]),
            "symmetric": bool(activations_cfg["symmetric"]),
        },
        "activations_granularity": activations_cfg["granularity"],
        "placement": config.get("placement", "input"),
        "quantization_mode": quantization_mode,
        "calibration_iterations": 0,
    }
    module_groups = build_rotate_aware_ptq_groups(
        model=model,
        config=config,
        except_layers=except_layers,
        shared_kwargs=shared_kwargs,
    )
    return any(group["config"].get("quantization_mode") != "dynamic" for group in module_groups)


def run_qlip_quantization(
    model: Any,
    config: dict[str, Any],
    calibration_batches: list[dict[str, Any]],
    device: str,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    try:
        from qlip_algorithms.quantization.awq import AWQ
        from qlip_algorithms.quantization.post_training_quantization import (
            PostTrainingQuantization,
        )
    except ImportError as exc:
        raise RuntimeError(
            "QLIP dependencies are missing. Install `qlip.core` and `qlip.algorithms` "
            "from TheStage's package index before running quantize steps."
        ) from exc
    import torch

    method = config["method"]
    weights_cfg = config["weights"]
    weights_only = is_weights_only_config(config)
    activations_cfg = resolve_activation_config(config)
    quantization_mode = config.get(
        "quantization_mode",
        "static" if method == "awq" else ("dynamic" if weights_only else "static"),
    )

    weights_scheme = {
        "type": weights_cfg["type"],
        "n_bit": int(weights_cfg["n_bit"]),
        "symmetric": bool(weights_cfg["symmetric"]),
    }
    activations_scheme = {
        "type": activations_cfg["type"],
        "n_bit": int(activations_cfg["n_bit"]),
        "symmetric": bool(activations_cfg["symmetric"]),
    }

    except_layers = resolve_excluded_linear_layer_names(model, config)

    observer_kwargs: dict[str, Any] = config.get("observer_kwargs") or {}
    data_cfg = config.get("data") or {}
    calibration_iterations = int(data_cfg["n_samples"]) if data_cfg.get("n_samples") else 0

    qlip_meta: dict[str, Any] = {
        "backend": "qlip",
        "method": method,
        "quantization_mode": quantization_mode,
        "weights_only": weights_only,
        "weights": {**weights_scheme, "granularity": weights_cfg["granularity"]},
        "activations": (
            None
            if weights_only
            else {**activations_scheme, "granularity": activations_cfg["granularity"]}
        ),
        "except_layers": except_layers,
    }
    selection_guard = validate_protected_module_selection(
        model,
        filter_named_modules(
            iter_named_linear_modules(model),
            exclude=set(except_layers),
        ),
        config,
        action="quantize",
    )
    if selection_guard["protected_module_patterns"]:
        qlip_meta["selection_guard"] = selection_guard
    if observer_kwargs:
        qlip_meta["observer_kwargs"] = observer_kwargs
    if config.get("awq"):
        qlip_meta["awq"] = dict(config["awq"])
    if calibration_iterations > 0:
        qlip_meta["calibration_iterations"] = calibration_iterations

    shared_kwargs: dict[str, Any] = dict(
        model=model,
        weights_scheme=weights_scheme,
        weights_granularity=weights_cfg["granularity"],
        activations_scheme=activations_scheme,
        activations_granularity=activations_cfg["granularity"],
        placement=config.get("placement", "input"),
        quantization_mode=quantization_mode,
        calibration_iterations=calibration_iterations,
        inplace=True,
    )
    if observer_kwargs:
        shared_kwargs["observer_kwargs"] = observer_kwargs

    if method not in {"ptq", "awq"}:
        raise ValueError(f"Unsupported qlip method: {method}")

    preflight_meta = prepare_model_for_quantization(model)
    materialize_parameters_for_qlip(model)
    module_groups = build_qlip_module_groups(
        model=model,
        config=config,
        except_layers=except_layers,
        shared_kwargs=shared_kwargs,
    )
    resolved_schedule = config.pop("_resolved_bitwidth_schedule", None)
    if resolved_schedule is not None:
        qlip_meta["bitwidth_schedule"] = resolved_schedule
    if module_groups:
        if method == "awq":
            quantization_manager, param_groups = _setup_awq_module_groups(
                module_groups=module_groups,
                awq_cls=AWQ,
                config=config,
            )
        else:
            quantization_manager = PostTrainingQuantization.setup_modules_groups(module_groups)
            param_groups = quantization_manager.make_param_groups(model)
        if method == "ptq":
            PostTrainingQuantization.configure_model(model)
        activation_adapter_manager, activation_adapters_meta = _attach_rotate_aware_activation_adapters(
            module_groups
        )
        if activation_adapter_manager is not None:
            quantization_manager = CompositeQuantizationManager(
                quantization_manager,
                persistent_aux_managers=[activation_adapter_manager],
            )
        param_groups = quantization_manager.make_param_groups(model)
        qlip_meta["module_groups"] = [
            {
                "name": group["name"],
                "count": len(group["modules"]),
                "weights_n_bit": int(group["config"]["weights_scheme"]["n_bit"]),
                "activations_granularity": group["config"]["activations_granularity"],
                "runtime_activation_adapter": group.get("runtime_activation_adapter"),
            }
            for group in module_groups
        ]
        if activation_adapters_meta:
            qlip_meta["activation_adapters"] = activation_adapters_meta
    else:
        if method == "awq":
            modules = [
                module
                for _name, module in filter_named_modules(
                    iter_named_linear_modules(model),
                    exclude=set(except_layers),
                )
            ]
            quantization_manager, param_groups = _setup_awq_module_groups(
                module_groups=[
                    {
                        "name": "default",
                        "modules": modules,
                        "config": _make_ptq_group_config(shared_kwargs),
                    }
                ],
                awq_cls=AWQ,
                config=config,
            )
        else:
            setup_result = PostTrainingQuantization.setup_model(
                **shared_kwargs,
                modules_types=(torch.nn.Linear,),
                except_layers=except_layers,
            )
            model, quantization_manager, param_groups = _unpack_ptq_setup_result(model, setup_result)
            PostTrainingQuantization.configure_model(model)

    if calibration_batches and quantization_mode != "dynamic":
        with torch.no_grad():
            for batch in log.progress(calibration_batches, "calibration", total=len(calibration_batches)):
                batch = {k: v.to(device) for k, v in batch.items()}
                model(**batch)

    qlip_meta["model_preflight"] = preflight_meta
    return model, quantization_manager, param_groups, qlip_meta


def _unpack_ptq_setup_result(
    original_model: Any,
    setup_result: Any,
) -> tuple[Any, Any, Any]:
    if not isinstance(setup_result, tuple):
        return setup_result, None, None

    if len(setup_result) >= 3:
        first, second, third = setup_result[0], setup_result[1], setup_result[2]
        if _looks_like_quantization_manager(first):
            return second, first, third
        if second is not None and _looks_like_quantization_manager(second):
            return first, second, third

    if len(setup_result) >= 2:
        first, second = setup_result[0], setup_result[1]
        if _looks_like_quantization_manager(first):
            return second, first, None
        if second is not None and _looks_like_quantization_manager(second):
            return first, second, None

    if len(setup_result) >= 1 and _looks_like_quantization_manager(setup_result[0]):
        param_groups = setup_result[1] if len(setup_result) >= 2 else None
        return original_model, setup_result[0], param_groups

    param_groups = setup_result[2] if len(setup_result) >= 3 else None
    return setup_result[0], None, param_groups


def _setup_awq_module_groups(
    *,
    module_groups: list[dict[str, Any]],
    awq_cls: Any,
    config: dict[str, Any],
) -> tuple[Any, Any]:
    quant_managers: list[Any] = []
    adapter_managers: list[Any] = []
    param_groups: list[Any] = []
    awq_cfg = dict(config.get("awq") or {})
    for group in module_groups:
        group_config = dict(group["config"])
        setup_result = awq_cls.setup_modules(
            modules=group["modules"],
            weights_scheme=_coerce_awq_quant_scheme(group_config["weights_scheme"]),
            weights_granularity=_coerce_awq_quant_granularity(group_config["weights_granularity"]),
            activations_scheme=_coerce_awq_quant_scheme(group_config.get("activations_scheme")),
            activations_granularity=_coerce_awq_quant_granularity(
                group_config["activations_granularity"]
            ),
            quantization_mode=group_config["quantization_mode"],
            calibration_iterations=int(group_config["calibration_iterations"]),
            n_grid=int(awq_cfg.get("n_grid", config.get("n_grid", 20))),
            max_cached_batches=int(
                awq_cfg.get("max_cached_batches", config.get("max_cached_batches", 16))
            ),
            need_sync=bool(awq_cfg.get("need_sync", config.get("need_sync", False))),
        )
        managers, _model, group_param_groups = setup_result
        if not isinstance(managers, dict):
            raise TypeError("AWQ.setup_modules must return a managers dict.")
        quant_manager = managers.get("quantization")
        adapter_manager = managers.get("adapter")
        if quant_manager is None or adapter_manager is None:
            raise RuntimeError("AWQ.setup_modules did not return quantization and adapter managers.")
        quant_managers.append(quant_manager)
        adapter_managers.append(adapter_manager)
        if group_param_groups is not None:
            param_groups.append(group_param_groups)

    if not quant_managers:
        return None, []

    primary_manager = quant_managers[0]
    composite_manager = CompositeQuantizationManager(
        primary_manager,
        removable_aux_managers=[*quant_managers[1:], *adapter_managers],
    )
    return composite_manager, param_groups


def _coerce_awq_quant_scheme(scheme: Any) -> Any:
    if scheme is None or not isinstance(scheme, dict):
        return scheme
    from qlip.quantization.qconfigs import QuantScheme

    return QuantScheme(
        str(scheme["type"]),
        int(scheme["n_bit"]),
        bool(scheme["symmetric"]),
    )


def _coerce_awq_quant_granularity(granularity: Any) -> Any:
    if not isinstance(granularity, dict):
        return granularity
    from qlip.quantization.qconfigs import QuantGranularity

    return QuantGranularity(
        str(granularity["type"]),
        int(granularity.get("axis", 0)),
        int(granularity.get("block_size", 64)),
    )


def _looks_like_quantization_manager(candidate: Any) -> bool:
    return candidate is not None and candidate.__class__.__name__ == "QuantizationManager"


def resolve_activation_config(config: dict[str, Any]) -> dict[str, Any]:
    if not is_weights_only_config(config):
        return dict(config["activations"])
    return {
        "type": "int",
        "n_bit": 32,
        "symmetric": True,
        "granularity": "per-batch",
    }


def is_weights_only_config(config: dict[str, Any]) -> bool:
    return config.get("activations") is None


_resolve_activation_config = resolve_activation_config


def save_qlip_config(
    model: Any,
    path: Any,
    *,
    use_full_state_dict: bool = False,
) -> None:
    try:
        from qlip.base import QlipConfig
    except ImportError as exc:
        raise RuntimeError("QLIP is required for saving quantization state.") from exc

    qlip_config = QlipConfig.from_model(model, use_full_state_dict=use_full_state_dict)
    qlip_config.save(path)


def materialize_parameters_for_qlip(model: Any) -> None:
    """Replace inference-mode Parameters with normal cloned Parameters."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("torch is required for QLIP parameter materialization.") from exc

    for module in model.modules():
        for name, param in list(module._parameters.items()):
            if param is None:
                continue
            module._parameters[name] = torch.nn.Parameter(
                param.detach().clone(),
                requires_grad=param.requires_grad,
            )


def prepare_model_for_quantization(model: Any) -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("torch is required for QLIP quantization preflight.") from exc

    preflight = {"detached_lm_head": False}
    if not getattr(model.config, "tie_word_embeddings", False):
        return preflight
    if not hasattr(model, "lm_head"):
        return preflight

    input_embeddings = model.get_input_embeddings()
    if input_embeddings is None or getattr(input_embeddings, "weight", None) is None:
        return preflight

    model.lm_head.weight = torch.nn.Parameter(input_embeddings.weight.detach().clone())
    model.config.tie_word_embeddings = False
    preflight["detached_lm_head"] = True
    return preflight


def resolve_excluded_linear_layer_names(model: Any, config: dict[str, Any]) -> list[str]:
    exclude = resolve_excluded_module_names(config, exclude_lm_head_default=False)
    if not exclude:
        return []
    return [
        name
        for name, _module in iter_named_linear_modules(model)
        if is_excluded_module_name(name, exclude)
    ]


def build_rotate_aware_ptq_groups(
    *,
    model: Any,
    config: dict[str, Any],
    except_layers: list[str],
    shared_kwargs: dict[str, Any],
) -> list[dict[str, Any]]:
    if is_weights_only_config(config):
        return []

    rotate_meta = getattr(model, "_rotate_meta", None) or {}
    if not rotate_meta or rotate_meta.get("baseline_only"):
        return []

    named_linears = filter_named_modules(
        iter_named_linear_modules(model),
        exclude=set(except_layers),
    )
    if not named_linears:
        return []

    head_dim = int(model.config.hidden_size) // int(model.config.num_attention_heads)
    base_cfg = _make_ptq_group_config(shared_kwargs)

    o_proj_modules = [module for name, module in named_linears if name.endswith("self_attn.o_proj")]
    down_proj_modules = [module for name, module in named_linears if name.endswith("mlp.down_proj")]
    generic_modules = [
        module
        for name, module in named_linears
        if not name.endswith("self_attn.o_proj") and not name.endswith("mlp.down_proj")
    ]

    groups: list[dict[str, Any]] = []
    if generic_modules:
        groups.append(
            {
                "name": "default",
                "modules": generic_modules,
                "config": dict(base_cfg),
            }
        )

    if o_proj_modules:
        o_proj_group_config, o_proj_runtime_adapter = _make_o_proj_group_config(
            base_cfg,
            head_dim=head_dim,
        )
        groups.append(
            {
                "name": "o_proj",
                "modules": o_proj_modules,
                "config": o_proj_group_config,
                "runtime_activation_adapter": o_proj_runtime_adapter,
            }
        )

    down_proj_granularity = _resolve_down_proj_activations_granularity(
        model,
        base_cfg["activations_granularity"],
    )
    if down_proj_modules:
        groups.append(
            {
                "name": "down_proj",
                "modules": down_proj_modules,
                "config": {
                    **base_cfg,
                    "activations_granularity": down_proj_granularity,
                },
            }
        )

    if len(groups) <= 1:
        return []
    return groups


def build_qlip_module_groups(
    *,
    model: Any,
    config: dict[str, Any],
    except_layers: list[str],
    shared_kwargs: dict[str, Any],
) -> list[dict[str, Any]]:
    schedule_cfg = config.get("bitwidth_schedule")
    if schedule_cfg:
        return build_bitwidth_scheduled_module_groups(
            model=model,
            config=config,
            except_layers=except_layers,
            shared_kwargs=shared_kwargs,
        )
    return build_rotate_aware_ptq_groups(
        model=model,
        config=config,
        except_layers=except_layers,
        shared_kwargs=shared_kwargs,
    )


def build_bitwidth_scheduled_module_groups(
    *,
    model: Any,
    config: dict[str, Any],
    except_layers: list[str],
    shared_kwargs: dict[str, Any],
) -> list[dict[str, Any]]:
    schedule_cfg = dict(config.get("bitwidth_schedule") or {})
    default_n_bit = int(
        schedule_cfg.get("default_n_bit")
        or schedule_cfg.get("default_bits")
        or config["weights"]["n_bit"]
    )
    base_cfg = _make_ptq_group_config(shared_kwargs)
    named_linears = filter_named_modules(
        iter_named_linear_modules(model),
        exclude=set(except_layers),
    )
    modules_by_name = {name: module for name, module in named_linears}
    if not modules_by_name:
        return []

    bit_by_name = {name: default_n_bit for name in modules_by_name}
    assigned_by_name: dict[str, str] = {}
    groups_meta: list[dict[str, Any]] = []
    for index, group_cfg in enumerate(schedule_cfg.get("groups") or []):
        group = dict(group_cfg)
        group_name = str(group.get("name") or f"group_{index}")
        group_n_bit = int(group.get("n_bit") or group.get("bits"))
        matched_names = _resolve_schedule_group_names(group, modules_by_name)
        if not matched_names and not bool(group.get("allow_empty", False)):
            raise ValueError(f"bitwidth_schedule group {group_name!r} matched no modules.")
        for module_name in matched_names:
            previous_group = assigned_by_name.get(module_name)
            if previous_group is not None and bit_by_name[module_name] != group_n_bit:
                raise ValueError(
                    "bitwidth_schedule assigns conflicting bits to "
                    f"{module_name}: {bit_by_name[module_name]} via {previous_group}, "
                    f"{group_n_bit} via {group_name}"
                )
            bit_by_name[module_name] = group_n_bit
            assigned_by_name[module_name] = group_name
        groups_meta.append(
            {
                "name": group_name,
                "n_bit": group_n_bit,
                "matched_count": len(matched_names),
            }
        )

    modules_by_bit: dict[int, list[tuple[str, Any]]] = {}
    for module_name, n_bit in bit_by_name.items():
        modules_by_bit.setdefault(n_bit, []).append((module_name, modules_by_name[module_name]))

    module_groups: list[dict[str, Any]] = []
    for n_bit in sorted(modules_by_bit):
        bit_modules = modules_by_bit[n_bit]
        group_config = dict(base_cfg)
        group_config["weights_scheme"] = {
            **dict(base_cfg["weights_scheme"]),
            "n_bit": int(n_bit),
        }
        module_groups.append(
            {
                "name": f"w{n_bit}",
                "modules": [module for _name, module in bit_modules],
                "config": group_config,
                "schedule": {
                    "n_bit": int(n_bit),
                    "module_names": [name for name, _module in bit_modules],
                },
            }
        )

    config["_resolved_bitwidth_schedule"] = {
        "default_n_bit": default_n_bit,
        "groups": groups_meta,
        "counts": {
            f"w{n_bit}": len(bit_modules)
            for n_bit, bit_modules in sorted(modules_by_bit.items())
        },
    }
    return module_groups


def _resolve_schedule_group_names(
    group: dict[str, Any],
    modules_by_name: dict[str, Any],
) -> list[str]:
    names: set[str] = set()
    for module_name in group.get("modules") or []:
        module_name = str(module_name)
        if module_name not in modules_by_name:
            raise ValueError(
                f"bitwidth_schedule group {group.get('name')!r} references missing module: "
                f"{module_name}"
            )
        names.add(module_name)

    for pattern in group.get("patterns") or []:
        pattern = str(pattern)
        names.update(
            name
            for name in modules_by_name
            if fnmatch.fnmatchcase(name.lower(), pattern.lower())
        )

    suffixes = [str(suffix) for suffix in group.get("suffixes") or []]
    if suffixes:
        for layer_index in _resolve_schedule_layers(group):
            for suffix in suffixes:
                module_name = f"{_schedule_layer_prefix(group)}.{layer_index}.{suffix}"
                if module_name not in modules_by_name:
                    if bool(group.get("allow_missing", False)):
                        continue
                    raise ValueError(
                        f"bitwidth_schedule group {group.get('name')!r} references "
                        f"missing module: {module_name}"
                    )
                names.add(module_name)

    return sorted(names)


def _resolve_schedule_layers(group: dict[str, Any]) -> list[int]:
    layers = [int(layer) for layer in group.get("layers") or []]
    if "layer_range" in group:
        raw_range = list(group["layer_range"])
        if len(raw_range) != 2:
            raise ValueError("bitwidth_schedule.layer_range must have [start, end].")
        start, end = int(raw_range[0]), int(raw_range[1])
        layers.extend(range(start, end + 1))
    return sorted(set(layers))


def _schedule_layer_prefix(group: dict[str, Any]) -> str:
    return str(group.get("layer_prefix") or "model.language_model.layers")


def _make_ptq_group_config(shared_kwargs: dict[str, Any]) -> dict[str, Any]:
    group_keys = (
        "weights_scheme",
        "weights_granularity",
        "activations_scheme",
        "activations_granularity",
        "placement",
        "quantization_mode",
        "observer_kwargs",
        "calibration_iterations",
    )
    return {
        key: value
        for key, value in shared_kwargs.items()
        if key in group_keys
    }


def _make_o_proj_group_config(
    base_cfg: dict[str, Any],
    *,
    head_dim: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if base_cfg.get("quantization_mode") == "dynamic":
        activations_scheme = dict(base_cfg["activations_scheme"])
        return (
            {
                **base_cfg,
                "activations_scheme": {
                    **activations_scheme,
                    "n_bit": 32,
                },
            },
            {
                "kind": "spinquant_dynamic",
                "placement": "input",
                "bits": int(activations_scheme["n_bit"]),
                "groupsize": int(head_dim),
                "symmetric": bool(activations_scheme["symmetric"]),
            },
        )

    return (
        {
            **base_cfg,
            "activations_granularity": {"type": "block", "block_size": head_dim},
        },
        None,
    )


def _resolve_down_proj_activations_granularity(
    model: Any,
    granularity: Any,
) -> Any:
    if not isinstance(granularity, dict) or granularity.get("type") != "block":
        return granularity

    block_size = int(granularity["block_size"])
    if block_size <= 0:
        return granularity

    hidden_size = int(model.config.hidden_size)
    intermediate_size = int(model.config.intermediate_size)
    if intermediate_size % block_size == 0:
        return granularity

    group_num = hidden_size // block_size
    if group_num * block_size != hidden_size:
        raise ValueError(f"Invalid activation block size for model hidden size: {block_size}")

    derived_block_size = intermediate_size // group_num
    if derived_block_size * group_num != intermediate_size:
        raise ValueError(
            f"Invalid derived down_proj activation block size for model: {block_size}"
        )
    return {"type": "block", "block_size": derived_block_size}


def _attach_rotate_aware_activation_adapters(
    module_groups: list[dict[str, Any]],
) -> tuple[Any | None, list[dict[str, Any]]]:
    runtime_groups = [
        group
        for group in module_groups
        if isinstance(group.get("runtime_activation_adapter"), dict)
    ]
    if not runtime_groups:
        return None, []

    try:
        from qlip.adapters import AdapterManager
    except ImportError as exc:
        raise RuntimeError(
            "QLIP adapters are required for rotate-aware dynamic activation quantization."
        ) from exc

    adapter_manager = AdapterManager()
    meta: list[dict[str, Any]] = []
    for group in runtime_groups:
        adapter_cfg = dict(group["runtime_activation_adapter"])
        if adapter_cfg.get("kind") != "spinquant_dynamic":
            continue
        adapter_manager.setup_modules(
            modules=group["modules"],
            activations_adapter=SpinQuantActivationAdapter,
            activations_adapter_kwargs={
                "bits": int(adapter_cfg["bits"]),
                "groupsize": int(adapter_cfg["groupsize"]),
                "sym": bool(adapter_cfg["symmetric"]),
            },
            placement=adapter_cfg.get("placement", "input"),
        )
        meta.append(
            {
                "name": group["name"],
                "count": len(group["modules"]),
                **adapter_cfg,
            }
        )
    return adapter_manager, meta
