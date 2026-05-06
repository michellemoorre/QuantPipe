from __future__ import annotations

import torch

from pipeline.selectors import (
    filter_named_modules,
    is_excluded_module_name,
    iter_named_linear_modules,
    resolve_excluded_module_names,
    resolve_included_module_names,
)


def test_is_excluded_module_name_matches_suffix_and_subtree_segments() -> None:
    exclude = {"lm_head", "vision_tower"}

    assert is_excluded_module_name("lm_head", exclude) is True
    assert is_excluded_module_name("model.lm_head", exclude) is True
    assert is_excluded_module_name("model.vision_tower.vision_model.encoder.layers.0.mlp.fc2", exclude) is True
    assert is_excluded_module_name("model.layers.0.mlp.fc2", exclude) is False


def test_filter_named_modules_applies_include_scope_before_exclusions() -> None:
    model = torch.nn.Module()
    model.language_model = torch.nn.Module()
    model.language_model.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
    model.language_model.per_layer_projection = torch.nn.Linear(4, 4)
    model.vision_tower = torch.nn.Module()
    model.vision_tower.proj = torch.nn.Linear(4, 4)

    config = {
        "include_module_patterns": ["language_model.*"],
        "exclude_module_patterns": ["*per_layer*"],
    }
    selected = filter_named_modules(
        iter_named_linear_modules(model),
        include=resolve_included_module_names(config),
        exclude=resolve_excluded_module_names(config, exclude_lm_head_default=False),
    )

    assert [name for name, _module in selected] == ["language_model.layers.0"]
