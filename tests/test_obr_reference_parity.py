from __future__ import annotations

import importlib.util

import torch

from pipeline.steps import obr as obr_step_module


def test_old_pipeline_obr_transform_module_is_removed() -> None:
    assert importlib.util.find_spec("pipeline.transforms.obr") is None


def test_retained_split_comes_from_obr_standalone_math() -> None:
    obr_step_module._install_obr_standalone_path()

    from obr_standalone.obr_math import resolve_obr_row_split

    retained = torch.tensor([1, 7, 8, 15], dtype=torch.long)

    split_half, left_half, right_half = resolve_obr_row_split(
        retained,
        columns=16,
        obr_alpha=0.5,
        split_mode="retained",
    )
    split_quarter, left_quarter, right_quarter = resolve_obr_row_split(
        retained,
        columns=16,
        obr_alpha=0.25,
        split_mode="retained",
    )

    assert split_half == 2
    assert torch.equal(left_half, torch.tensor([0, 1]))
    assert torch.equal(right_half, torch.tensor([2, 3]))
    assert split_quarter == 1
    assert torch.equal(left_quarter, torch.tensor([0]))
    assert torch.equal(right_quarter, torch.tensor([1, 2, 3]))


def test_obr_wrapper_is_loaded_from_standalone_package() -> None:
    obr_step_module._install_obr_standalone_path()

    from obr_standalone.obr import OBRWrapper

    layer = torch.nn.Linear(8, 3, bias=False)
    wrapper = OBRWrapper(layer)

    assert wrapper.__class__.__module__ == "obr_standalone.obr"
    assert wrapper.H.shape == (8, 8)
    assert wrapper.scaler_row.shape == (8,)
