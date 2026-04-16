from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pipeline.logging as log

if TYPE_CHECKING:
    import torch

    from pipeline.context import RunContext


@dataclass(frozen=True)
class TrainableParametersSpec:
    names: list[str]
    stiefel_names: list[str] = field(default_factory=list)


@dataclass
class SpinQuantTrainRuntime:
    r2_rotations: list["torch.Tensor"]
    r2_names: list[str]
    apply_r2: bool
    apply_r4: bool
    activated: bool = False
    activate_before_quantize: bool = True
    requires_quantized_training: bool = False

    def activate(self, context: "RunContext") -> None:
        if self.activated:
            return

        model = context.state.get("model")
        if model is None:
            raise RuntimeError("SpinQuant train runtime requires model in runtime state.")

        from pipeline.transforms.rotations import register_trainable_r1

        log.info("activating train-time SpinQuant rotations ...")
        register_trainable_r1(
            model,
            model._sq_R1.detach(),
            r2_rotations=self.r2_rotations,
            r2_names=self.r2_names,
            apply_r2=self.apply_r2,
            apply_r4=self.apply_r4,
        )
        self.activated = True
        rotate_state = context.runtime_namespace("transforms").get("rotate")
        if isinstance(rotate_state, dict):
            rotate_state["hooks_active"] = True
            rotate_state["down_proj_hadamard_hooks"] = getattr(
                model,
                "_spinquant_down_proj_hadamard_hooks",
                None,
            )


def get_optimization_runtime(context: "RunContext") -> Any:
    return context.get_runtime_value(
        "optimization",
        "runtime",
    )


def activate_optimization_runtime(context: "RunContext") -> None:
    runtime = get_optimization_runtime(context)
    if runtime is None:
        return
    activate = getattr(runtime, "activate", None)
    if activate is None:
        raise TypeError("optimization.runtime must define an activate(context) method.")
    activate(context)


def get_trainable_parameters_spec(
    context: "RunContext",
    fallback_names: list[str],
    fallback_stiefel_names: list[str],
) -> TrainableParametersSpec:
    state_entry = context.get_runtime_value(
        "optimization",
        "trainable_parameters",
    )
    if isinstance(state_entry, TrainableParametersSpec):
        return state_entry
    if isinstance(state_entry, dict):
        return TrainableParametersSpec(
            names=[str(item) for item in state_entry.get("names", fallback_names)],
            stiefel_names=[str(item) for item in state_entry.get("stiefel_names", fallback_stiefel_names)],
        )
    return TrainableParametersSpec(
        names=[str(item) for item in fallback_names],
        stiefel_names=[str(item) for item in fallback_stiefel_names],
    )
