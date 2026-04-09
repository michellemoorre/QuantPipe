from __future__ import annotations

from pipeline.selectors import is_excluded_module_name


def test_is_excluded_module_name_matches_suffix_and_subtree_segments() -> None:
    exclude = {"lm_head", "vision_tower"}

    assert is_excluded_module_name("lm_head", exclude) is True
    assert is_excluded_module_name("model.lm_head", exclude) is True
    assert is_excluded_module_name("model.vision_tower.vision_model.encoder.layers.0.mlp.fc2", exclude) is True
    assert is_excluded_module_name("model.layers.0.mlp.fc2", exclude) is False
