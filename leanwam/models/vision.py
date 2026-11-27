"""Frozen per-frame DINOv3 features shared by FE and the semantic teacher."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .spec import FE_DINO_LAYER, FE_DINO_NORM_EPS


def dino_hidden_indices(feat_layers, num_blocks):
    """Resolve HF hidden_states indices; index 0 is embeddings, 1 is block 1."""
    indices = [int(index) if int(index) >= 0 else num_blocks + 1 + int(index) for index in feat_layers]
    if not indices or any(index < 1 or index > num_blocks for index in indices):
        raise ValueError(
            f"DINO feat_layers={list(feat_layers)} must select blocks from a {num_blocks}-block encoder"
        )
    return indices


class DinoFeatureFusion(nn.Module):
    """Trainable action-branch fusion; preserve CLS, registers, and every patch."""

    def __init__(self, feature_dim, num_layers):
        super().__init__()
        self.layer_norms = nn.ModuleList([nn.LayerNorm(feature_dim) for _ in range(num_layers)])
        self.proj = nn.Linear(num_layers * feature_dim, feature_dim)

    def forward(self, features):
        if len(features) != len(self.layer_norms):
            raise ValueError("DINO feature count does not match the fusion layers")
        normalized = [norm(value.to(norm.weight.dtype)) for norm, value in zip(self.layer_norms, features)]
        return self.proj(torch.cat(normalized, dim=-1))


class DinoViewMerger(nn.Module):
    """Keep the head grid; fold wrist 2x2 patches into channels with a shared projection."""

    def __init__(self, feature_dim, num_views, num_special_tokens=5):
        super().__init__()
        self.num_views = num_views
        self.num_special_tokens = num_special_tokens
        if num_views > 1:
            self.wrist_projection = nn.Linear(4 * feature_dim, feature_dim)
            self.view_embeddings = nn.Parameter(torch.randn(num_views, feature_dim) * 0.02)
        else:
            self.wrist_projection = None
            self.register_parameter("view_embeddings", None)

    def forward(self, tokens, grid_hw):
        b, views, length, dim = tokens.shape
        h, w = grid_hw
        if views != self.num_views or length != h * w + self.num_special_tokens:
            raise ValueError("DINO camera count or patch grid does not match its tokens")
        if views == 1:
            return tokens[:, 0]
        if h % 2 or w % 2:
            raise ValueError("Wrist 2x2 patch merging requires an even DINO grid in both dimensions")
        special = tokens[:, 1:, : self.num_special_tokens]
        patches = tokens[:, 1:, self.num_special_tokens :]
        patches = patches.reshape(b * (views - 1), h, w, dim).permute(0, 3, 1, 2)
        # Same channel ordering as flex-pi's pixel-unshuffle: (D, subrow, subcol).
        patches = F.pixel_unshuffle(patches, 2).permute(0, 2, 3, 1)
        patches = patches.reshape(b, views - 1, (h // 2) * (w // 2), 4 * dim)
        patches = self.wrist_projection(patches.to(self.wrist_projection.weight.dtype))
        wrists = torch.cat((special.to(patches.dtype), patches), dim=2)
        head = tokens[:, 0].to(patches.dtype) + self.view_embeddings[0].to(patches.dtype)
        wrists = wrists + self.view_embeddings[None, 1:, None].to(wrists.dtype)
        return torch.cat((head, wrists.flatten(1, 2)), dim=1)

    def variable_views(self, tokens, grid_hw, camera_indices, padding_mask=None):
        """Merge real views with canonical camera IDs, then pad only for batched cross-attention."""
        from torch.nn.utils.rnn import pad_sequence

        h, w = grid_hw
        if tokens.shape[0] != sum(map(len, camera_indices)):
            raise ValueError("Flattened DINO views do not match camera_indices")
        if tokens.shape[1] != h * w + self.num_special_tokens:
            raise ValueError("DINO patch grid does not match its tokens")
        samples, offset = [], 0
        for ids in camera_indices:
            views = []
            if not ids:
                raise ValueError("At least one camera must remain")
            for camera_id in ids:
                value = tokens[offset]
                offset += 1
                if not 0 <= camera_id < self.num_views:
                    raise ValueError("Camera ID outside the configured views")
                if camera_id != 0:
                    if h % 2 or w % 2:
                        raise ValueError("Wrist 2x2 patch merging requires an even DINO grid")
                    patches = value[self.num_special_tokens :].reshape(h, w, -1).permute(2, 0, 1)
                    patches = F.pixel_unshuffle(patches[None], 2).flatten(2).transpose(1, 2)[0]
                    patches = self.wrist_projection(patches.to(self.wrist_projection.weight.dtype))
                    value = torch.cat((value[: self.num_special_tokens].to(patches.dtype), patches))
                if self.view_embeddings is not None:
                    value = value + self.view_embeddings[camera_id].to(value.dtype)
                views.append(value)
            samples.append(torch.cat(views))
        padded = pad_sequence(samples, batch_first=True)
        if padding_mask is None:
            lengths = torch.tensor([len(sample) for sample in samples], device=padded.device)
            padding_mask = torch.arange(padded.shape[1], device=padded.device)[None] >= lengths[:, None]
        return padded, padding_mask


class DinoV3Features(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        from transformers import AutoModel

        root = Path(checkpoint)
        self.model = AutoModel.from_pretrained(
            root,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
        )
        cfg = self.model.config
        if cfg.hidden_size != 1024 or cfg.patch_size != 16:
            raise ValueError("Future Extractor needs DINOv3-L/16: patch_size=16, hidden_size=1024")
        self.skip = 1 + int(cfg.num_register_tokens)
        self.feature_norm = nn.LayerNorm(1024, eps=FE_DINO_NORM_EPS, elementwise_affine=False)
        preprocessing = json.loads((root / "preprocessor_config.json").read_text())
        self.register_buffer(
            "mean", torch.tensor(preprocessing["image_mean"]).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(preprocessing["image_std"]).view(1, 3, 1, 1), persistent=False
        )
        self.requires_grad_(False).eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, video):
        """[B,3,5,H,W] RGB [0,1] -> [B,1024,5,H/16,W/16], without special tokens."""
        if video.ndim != 5 or video.shape[1:3] != (3, 5):
            raise ValueError(f"DINO expects [B,3,5,H,W], got {tuple(video.shape)}")
        b, c, t, h, w = video.shape
        if h % 16 or w % 16:
            raise ValueError("DINO video dimensions must be divisible by 16")
        frames = video.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        # No resize/crop here: use exactly the same pixels as the VAE and VGGT.
        pixels = ((frames.float() - self.mean.float()) / self.std.float()).to(
            next(self.model.parameters()).dtype
        )
        outputs = self.model(pixel_values=pixels, output_hidden_states=True, return_dict=True)
        # Use our own non-affine LN on penultimate patches, not the model's final norm.
        patches = outputs.hidden_states[FE_DINO_LAYER][:, self.skip :]
        expected = (b * t, (h // 16) * (w // 16), 1024)
        if tuple(patches.shape) != expected:
            raise ValueError(f"Unexpected DINO patch shape {tuple(patches.shape)} != {expected}")
        patches = self.feature_norm(patches)
        return patches.reshape(b, t, h // 16, w // 16, 1024).permute(0, 4, 1, 2, 3)
