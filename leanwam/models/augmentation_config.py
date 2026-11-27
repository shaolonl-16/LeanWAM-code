"""LIBERO image augmentation and stable physical camera identities."""

import math
from dataclasses import dataclass, fields

LIBERO_CAMERA_TOKENS = ("<camera_overhead>", "<camera_wrist_left>")
LIBERO_CAMERA_KEYS = {"video.primary_image": 0, "video.wrist_image": 1}


@dataclass(frozen=True)
class AugmentationConfig:
    aug_color_jitter: float | None = 0.2
    aug_random_crop: float | None = 0.95
    aug_random_scale: bool = True
    camera_dropout_prob: float = 0.2

    @classmethod
    def from_data_config(cls, data):
        if not data.get("use_aug_reki", False):
            return None
        if data.get("use_aug", False) or "libero" not in str(data.data_mix).lower():
            raise ValueError("LeanWAM requires its LIBERO observation augmentation")
        values = data.get("reki_aug", {})
        # Old defaults enabled shuffle/state dropout. Reject them unless the saved
        # configuration explicitly disables them, as the LeanWAM checkpoints do.
        retired = {"pin_overhead_camera": False, "shuffle_cameras": True, "state_dropout_prob": 0.2}
        for name, old_default in retired.items():
            if values.get(name, old_default):
                raise ValueError(f"Unsupported experimental augmentation: {name}")
        names = {field.name for field in fields(cls)}
        unknown = set(values.keys()) - names - retired.keys()
        if unknown:
            raise ValueError(f"Unknown augmentation settings: {sorted(unknown)}")
        options = cls(**{field.name: values.get(field.name, field.default) for field in fields(cls)})
        if not math.isfinite(options.camera_dropout_prob) or not 0 <= options.camera_dropout_prob <= 1:
            raise ValueError("camera_dropout_prob must be in [0, 1]")
        if options.aug_color_jitter is not None and (
            not math.isfinite(options.aug_color_jitter) or options.aug_color_jitter < 0
        ):
            raise ValueError("aug_color_jitter must be nonnegative or null")
        if options.aug_random_crop is not None and (
            not math.isfinite(options.aug_random_crop) or not 0 < options.aug_random_crop <= 1
        ):
            raise ValueError("aug_random_crop must be in (0, 1] or null")
        return options

    def validate_framework(self, framework):
        if not framework.get("use_mot", False):
            raise ValueError("Camera dropout requires the LeanWAM world/action experts")
