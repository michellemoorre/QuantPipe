from __future__ import annotations

from collections.abc import Sequence


LANGUAGE_MODEL_PREFIX = "model.language_model"
LAYER_PREFIX = f"{LANGUAGE_MODEL_PREFIX}.layers"

DECODER_PROJECTION_SUFFIXES: tuple[str, ...] = (
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.q_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

ALL_LAYER_PROJECTION_PATTERNS: tuple[str, ...] = tuple(
    f"{LAYER_PREFIX}.*.{suffix}" for suffix in DECODER_PROJECTION_SUFFIXES
)

ALL_LAYER_PROJECTION_PATTERNS_EXCEPT_DOWN: tuple[str, ...] = tuple(
    pattern
    for pattern in ALL_LAYER_PROJECTION_PATTERNS
    if not pattern.endswith(".mlp.down_proj")
)

PLE_PROTECTED_PATTERNS: tuple[str, ...] = (
    f"{LANGUAGE_MODEL_PREFIX}.per_layer_model_projection",
    f"{LANGUAGE_MODEL_PREFIX}.per_layer_projection_norm",
    f"{LAYER_PREFIX}.*.per_layer_input_gate",
    f"{LAYER_PREFIX}.*.per_layer_projection",
    f"{LAYER_PREFIX}.*.post_per_layer_input_norm",
)

EMBED_PATTERNS: tuple[str, ...] = (
    f"{LANGUAGE_MODEL_PREFIX}.embed_tokens",
    f"{LANGUAGE_MODEL_PREFIX}.embed_tokens_per_layer",
)

OBR_TARGET_PROFILES: dict[str, tuple[str, ...]] = {
    "all_layer_proj_except_embed_ple": ALL_LAYER_PROJECTION_PATTERNS,
    "all_layer_proj_except_down_embed_ple": ALL_LAYER_PROJECTION_PATTERNS_EXCEPT_DOWN,
}


def projection_patterns_for_obr_profile(profile: str) -> Sequence[str]:
    try:
        return OBR_TARGET_PROFILES[profile]
    except KeyError as exc:
        choices = ", ".join(sorted(OBR_TARGET_PROFILES))
        raise ValueError(f"Unsupported OBR target profile {profile!r}. Choices: {choices}") from exc
