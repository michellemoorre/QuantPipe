"""Checkpoint save/load helpers for standalone OBR qmodels."""

from __future__ import annotations

import json
from pathlib import Path

import torch


def load_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    checkpoint_path = Path(path)
    if checkpoint_path.is_file():
        if checkpoint_path.suffix == ".safetensors":
            from safetensors.torch import load_file

            return load_file(str(checkpoint_path), device="cpu")
        return torch.load(checkpoint_path, map_location="cpu")

    if checkpoint_path.is_dir():
        bin_file = checkpoint_path / "pytorch_model.bin"
        safetensors_file = checkpoint_path / "model.safetensors"
        bin_index = checkpoint_path / "pytorch_model.bin.index.json"
        safetensors_index = checkpoint_path / "model.safetensors.index.json"

        if bin_file.exists():
            return torch.load(bin_file, map_location="cpu")
        if safetensors_file.exists():
            from safetensors.torch import load_file

            return load_file(str(safetensors_file), device="cpu")
        if bin_index.exists():
            return _load_sharded_bin(checkpoint_path, bin_index)
        if safetensors_index.exists():
            return _load_sharded_safetensors(checkpoint_path, safetensors_index)

    raise FileNotFoundError(f"No qmodel state_dict found at {checkpoint_path}")


def save_state_dict(state_dict: dict[str, torch.Tensor], path: str | Path) -> Path:
    output_path = Path(path)
    if output_path.suffix:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.suffix == ".safetensors":
            from safetensors.torch import save_file

            save_file(state_dict, str(output_path))
        else:
            torch.save(state_dict, output_path)
        return output_path

    output_path.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, output_path / "pytorch_model.bin")
    return output_path


def _load_sharded_bin(root: Path, index_path: Path) -> dict[str, torch.Tensor]:
    with index_path.open("r", encoding="utf-8") as handle:
        index = json.load(handle)
    state = {}
    for shard in sorted(set(index["weight_map"].values())):
        state.update(torch.load(root / shard, map_location="cpu"))
    return state


def _load_sharded_safetensors(root: Path, index_path: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    with index_path.open("r", encoding="utf-8") as handle:
        index = json.load(handle)
    state = {}
    for shard in sorted(set(index["weight_map"].values())):
        state.update(load_file(str(root / shard), device="cpu"))
    return state
