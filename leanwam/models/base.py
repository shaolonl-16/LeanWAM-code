"""Shared model construction; legacy state-dict names are retained deliberately."""

from transformers import PreTrainedModel, PretrainedConfig


class baseframework(PreTrainedModel):
    def __init__(self):
        super().__init__(PretrainedConfig())


def build_framework(cfg):
    from .stages import LeanWAMStage1, LeanWAMStage2

    models = {
        "LeanWAMStage1": LeanWAMStage1,
        "LeanWAMStage2": LeanWAMStage2,
        "FutureExtractorStage1": LeanWAMStage1,
        "FutureExtractorStage2": LeanWAMStage2,
    }
    if cfg.framework.name not in models:
        raise ValueError("Only the two LeanWAM training stages are supported")
    from leanwam.config import validate_legacy_architecture

    validate_legacy_architecture(cfg)
    return models[cfg.framework.name](cfg)
