"""Frozen semantic/geometric encoders and current/future alignment targets."""

from pathlib import Path

import torch
from torch import nn

from .core import compress_teacher_time
from .vision import DinoV3Features
from .spec import VGGT_LAYER, teacher_temporal_mode


def semantic_target(features, temporal_avg=False, temporal_sample=False):
    """Compress normalized DINO features in time only, retaining the unpooled spatial grid."""
    b, c, t, h, w = features.shape
    frames = features.permute(0, 2, 3, 4, 1).reshape(b, t, h * w, c)
    return compress_teacher_time(frames, temporal_avg=temporal_avg, temporal_sample=temporal_sample).reshape(
        b, 2, h, w, c
    )


class VGGTFeatures(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from leanwam.vendor.vggt_omega.models.aggregator import Aggregator

        path = Path(cfg.vggt_checkpoint)
        raw = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        state = raw.get("model", raw)
        prefix = "aggregator."
        state = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        with torch.device("meta"):
            self.aggregator = Aggregator(cached_layer_indices=(VGGT_LAYER,))
        self.aggregator.load_state_dict(state, strict=True, assign=True)
        # Later groups cannot affect the selected global block's output.
        self.aggregator.depth = VGGT_LAYER + 1
        self.aggregator.frame_blocks = self.aggregator.frame_blocks[: VGGT_LAYER + 1]
        self.aggregator.inter_frame_blocks = self.aggregator.inter_frame_blocks[: VGGT_LAYER + 1]
        # Nonpersistent normalization buffers were created on meta.
        self.aggregator._resnet_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
        self.aggregator._resnet_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
        # Some rotary buffers are nonpersistent too: materialize them via the native constructor.
        from leanwam.vendor.vggt_omega.models.layers import RopePositionEmbedding

        self.aggregator.rope_embed = RopePositionEmbedding(
            embed_dim=1024, num_heads=16, base=100, normalize_coords="max", dtype=torch.float32
        )
        self.requires_grad_(False).eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, video):
        outputs, patch_start = self.aggregator(video.permute(0, 2, 1, 3, 4).contiguous())
        patches = outputs[VGGT_LAYER][:, :, patch_start:, 1024:]
        grid = (video.shape[-2] // 16) * (video.shape[-1] // 16)
        if patches.shape[1:] != (5, grid, 1024):
            raise ValueError(f"Unexpected VGGT global patch output: {patches.shape}")
        return patches


class AlignmentTeachers(nn.Module):
    def __init__(self, cfg, names=("semantic", "geometric")):
        super().__init__()
        teacher_temporal_mode(cfg)
        self.temporal_avg = bool(cfg.get("temporal_avg", False))
        self.temporal_sample = bool(cfg.get("temporal_sample", False))
        self.semantic = DinoV3Features(cfg.dino_checkpoint) if "semantic" in names else None
        self.geometric = VGGTFeatures(cfg) if "geometric" in names else None

    @torch.no_grad()
    def forward(self, video):
        result = {}
        if self.semantic is not None:
            result["semantic"] = semantic_target(
                self.semantic(video), temporal_avg=self.temporal_avg, temporal_sample=self.temporal_sample
            )
        if self.geometric is not None:
            h, w = video.shape[-2] // 16, video.shape[-1] // 16
            result["geometric"] = compress_teacher_time(
                self.geometric(video), temporal_avg=self.temporal_avg, temporal_sample=self.temporal_sample
            ).reshape(-1, 2, h, w, 1024)
        return result
