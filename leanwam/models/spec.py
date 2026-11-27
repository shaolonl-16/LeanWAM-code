"""Feature contracts shared by online teachers, checkpoints, and cache identities."""

import math
from numbers import Integral

EXTRACTOR_VERSION = 6  # Affine final LayerNorm before the FE Q-Former's output projection.
FE_DINO_LAYER = -2  # Hugging Face hidden_states: raw penultimate block, before final norm.
FE_DINO_NORM_EPS = 1e-5  # Extra per-token LayerNorm, with no learned weight or bias.
VGGT_LAYER = 13  # Zero-based alternating block group; keep only its global patch features.
COSMOS_TARGET_NORM_EPS = 1e-5  # Stage 2: per-token FP32 LayerNorm, no learned weight/bias.
DISTILL_TARGET_NORM_EPS = 1e-5  # Optional loss/cache normalization of z and compressed video queries.
VIDEO_ACTION_LAYER = 17  # Default zero-based Cosmos layer for action/video distillation.


def mot_variant(framework):
    return "use_mot" if framework.get("use_mot", False) else None


def active_losses(framework, stage):
    names = (
        ("action", "video", "semantic", "geometric")
        if stage == 1
        else ("action", "distill_fe", "distill_video")
    )
    for name in names:
        value = float(framework.future_extractor.loss_weights[name])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"LeanWAM loss {name} must have a finite positive weight")
    return dict.fromkeys(names, True)


def teacher_temporal_mode(cfg):
    return "linear_future_only"


def normalize_distillation_target(cfg, name):
    """Whether to normalize a teacher output for Stage 2 distillation only."""
    if name == "future_z":
        return bool(cfg.get("FE_teacher_LN", True))
    if name == "cosmos_future":
        return bool(cfg.get("video_h_as_action_cond", False) and cfg.get("video_teacher_LN", True))
    return False


def image_size_wh(value):
    """Image configuration uses (width, height); integers still mean square images."""
    width, height = (int(value), int(value)) if isinstance(value, Integral) else tuple(map(int, value))
    if min(width, height) <= 0 or width % 16 or height % 16:
        raise ValueError(
            "FE image_size must be a positive multiple of 16, or [width, height] multiples of 16"
        )
    return width, height
