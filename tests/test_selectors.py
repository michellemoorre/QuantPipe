from __future__ import annotations

from pipeline.selectors import filter_named_modules


def test_filter_named_modules_excludes_suffix_matches() -> None:
    named_modules = [
        ("lm_head", object()),
        ("language_model.lm_head", object()),
        ("model.layers.0.mlp.down_proj", object()),
    ]

    filtered = filter_named_modules(named_modules, exclude={"lm_head"})

    assert [name for name, _module in filtered] == ["model.layers.0.mlp.down_proj"]
