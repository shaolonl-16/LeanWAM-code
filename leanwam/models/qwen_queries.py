"""Append learned queries while preserving native Qwen3.5 multimodal/linear attention."""

import warnings
from torch import nn


def keep_first_qwen_layers(interface, keep_n=16):
    """Prune after loading the complete pretrained Qwen; saved state has only retained blocks."""
    language = interface.model.model.language_model
    original_depth = len(language.layers)
    keep_n = original_depth if keep_n is None else int(keep_n)
    if not 1 <= keep_n <= original_depth:
        raise ValueError(f"keep_first_n_layers must be between 1 and {original_depth}, or null")
    if keep_n % 4:
        warnings.warn(
            "Prefer keep_first_n_layers divisible by 4 to retain complete Qwen3.5 hybrid groups", stacklevel=2
        )
    language.layers = nn.ModuleList(language.layers[:keep_n])
    for config in (
        language.config,
        interface.model.config.text_config,
        interface.model.model.config.text_config,
    ):
        config.num_hidden_layers = keep_n
        config.layer_types = config.layer_types[:keep_n]
    return keep_n
