from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.context import RunContext, StepArtifacts
from pipeline.quantization.packed_checkpoint import (
    compact_packed_weight_payload,
    dequantize_packed_weight,
    make_hybrid_checkpoint_payload,
)
from pipeline.steps.materialize import (
    _apply_quantized_module_runtime_overrides,
    _collect_runtime_excluded_dense_state_keys,
)
from pipeline.steps.packed_scale_training import packed_scale_training_step


class _TinyGemmaLike(torch.nn.Module):
    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.embed_tokens = torch.nn.Embedding(
            weight.shape[0],
            weight.shape[1],
        )
        self.lm_head = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        self.model.language_model.embed_tokens.weight.data.copy_(weight)
        self.lm_head.weight = self.model.language_model.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.model.language_model.embed_tokens(input_ids)
        return self.lm_head(hidden)


def _make_payload() -> dict[str, object]:
    codes = torch.tensor(
        [
            [[-4, -2, -1, 0], [1, 2, 3, -3]],
            [[-1, 1, -2, 2], [3, -3, 0, 1]],
            [[2, -2, 1, -1], [0, 3, -4, 2]],
            [[1, 0, -1, 2], [-2, 3, -3, 1]],
        ],
        dtype=torch.int8,
    )
    scale_q = torch.tensor(
        [
            [[16, 32]],
            [[24, 16]],
            [[32, 24]],
            [[16, 16]],
        ],
        dtype=torch.int8,
    )
    scale_d = torch.tensor([[0.01], [0.02], [0.015], [0.025]], dtype=torch.bfloat16)
    payload = {
        "format": "torsionquant_groupwise_weight_v1",
        "shape": (4, 8),
        "n_bit": 3,
        "block_size": 4,
        "symmetric": True,
        "scale_quantization": True,
        "superblock_size": 8,
        "codes": codes,
        "scale_q": scale_q,
        "scale_d": scale_d,
    }
    return compact_packed_weight_payload(payload)


def validate_packed_scale_training_step() -> None:
    payload = _make_payload()
    weight = dequantize_packed_weight(payload, dtype=torch.float32, device="cpu")
    model = _TinyGemmaLike(weight)

    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        packed_path = root / "packed.pt"
        torch.save({"modules": {"model.language_model.embed_tokens": payload}}, packed_path)
        context = RunContext(run_name="unit", seed=0, root_dir=root / "run")
        context.state.update({"model": model, "device": "cpu"})
        artifacts = StepArtifacts("packed_scale_training", root / "step")
        artifacts.step_dir.mkdir(parents=True, exist_ok=True)
        packed_scale_training_step(
            context,
            {
                "packed_checkpoint_path": str(packed_path),
                "input_module": "model.language_model.embed_tokens",
                "lm_head_module": "lm_head",
                "train_scale_d": True,
                "storage_dtype": "bfloat16",
            },
            artifacts,
        )

        namespace = context.runtime_namespace("packed_scale_training")
        param_groups = namespace["param_groups"]
        params = list(param_groups[0]["params"])
        if len(params) != 1 or not params[0].requires_grad:
            raise AssertionError("packed_scale_training did not expose trainable scale_d")

        logits = model(torch.tensor([[0, 1, 2]], dtype=torch.long))
        loss = logits.square().mean()
        loss.backward()
        if params[0].grad is None or not torch.isfinite(params[0].grad).all():
            raise AssertionError("scale_d did not receive finite gradients")

        with torch.no_grad():
            params[0].add_(0.001)
        quantized_modules = {"model.language_model.embed_tokens": payload}
        _apply_quantized_module_runtime_overrides(context, quantized_modules)
        updated = dequantize_packed_weight(
            quantized_modules["model.language_model.embed_tokens"],
            dtype=torch.float32,
            device="cpu",
        )
        if torch.allclose(updated, weight):
            raise AssertionError("packed payload override did not reflect trained scale_d")

        exclude = {
            "model.language_model.embed_tokens.weight",
            "lm_head.weight",
            *_collect_runtime_excluded_dense_state_keys(context),
        }
        hybrid = make_hybrid_checkpoint_payload(
            model=model,
            model_id="unit",
            quantized_modules=quantized_modules,
            ple_payloads={},
            exclude_state_keys=exclude,
        )
        dense_keys = set(hybrid["dense_state_dict"])
        forbidden = {
            "model.language_model.embed_tokens.core.scale_d",
            "lm_head.core.scale_d",
        }
        if dense_keys & forbidden:
            raise AssertionError(f"wrapper scale side-channels leaked into dense state: {dense_keys & forbidden}")


def main() -> None:
    validate_packed_scale_training_step()
    print("packed scale training validation passed")


if __name__ == "__main__":
    main()
