"""Small trainable components; no pretrained-model dependencies."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .spec import DISTILL_TARGET_NORM_EPS


def teacher_target_layer_norm(features):
    """FP32, per-token, non-affine LN shared by distillation and offline caches."""
    return F.layer_norm(features.float(), (features.shape[-1],), eps=DISTILL_TARGET_NORM_EPS)


def fixed_3d_position(time_ids, h, w, dim, device, dtype):
    """Sinusoidal t/h/w coordinates in disjoint channel subspaces."""
    if dim < 4:
        raise ValueError("3D position encoding requires at least four channels")
    time_ids = torch.as_tensor(time_ids, device=device, dtype=torch.float32)

    def axis(positions, width):
        pos = positions[:, None]
        freq = torch.exp(torch.arange(0, width, 2, device=device).float() * (-math.log(10000) / width))
        angles = pos * freq
        return torch.stack((angles.sin(), angles.cos()), -1).flatten(1)[:, :width]

    td, hd = (dim // 2, dim // 4)
    t = len(time_ids)
    pe = torch.cat(
        (
            axis(time_ids, td)[:, None, None].expand(t, h, w, -1),
            axis(torch.arange(h, device=device).float(), hd)[None, :, None].expand(t, h, w, -1),
            axis(torch.arange(w, device=device).float(), dim - td - hd)[None, None, :].expand(t, h, w, -1),
        ),
        dim=-1,
    )
    return pe.reshape(1, t * h * w, dim).to(dtype)


def pool_video_features(features, grid_size=8):
    """[B,C,T,H,W] -> [B,T*grid_h*grid_w,C], preserving time/row/column order."""
    gh, gw = (grid_size, grid_size) if isinstance(grid_size, int) else tuple(grid_size)
    b, c, t, h, w = features.shape
    frames = features.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    pooled = frames if (h, w) == (gh, gw) else F.adaptive_avg_pool2d(frames, (gh, gw))
    return pooled.reshape(b, t, c, gh, gw).permute(0, 1, 3, 4, 2).reshape(b, -1, c).contiguous()


class ExtractorBlock(nn.Module):

    def __init__(self, dim, heads, ffn_dim, *, normalize_memory=False):
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.cross_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim) if normalize_memory else nn.Identity()
        self.ffn_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=0, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=0, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, dim))

    def forward(self, queries, memory, position):
        q = self.self_norm(queries)
        queries = queries + self.self_attn(q, q, q, need_weights=False)[0]
        memory = self.memory_norm(memory)
        queries = (
            queries
            + self.cross_attn(self.cross_norm(queries), memory + position, memory, need_weights=False)[0]
        )
        return queries + self.ffn(self.ffn_norm(queries))


class PredictiveCodeEncoder(nn.Module):

    def __init__(
        self,
        latent_channels=384,
        hidden_size=1024,
        num_layers=18,
        num_heads=16,
        ffn_dim=4096,
        num_queries=32,
        code_dim=32,
        gradient_checkpointing=True,
        memory_grid_size=8,
        latent_z_final_LN=False,
    ):
        super().__init__()
        self.input_proj = nn.Linear(latent_channels, hidden_size)
        self.queries = nn.Parameter(torch.randn(1, num_queries, hidden_size) * 0.02)
        self.blocks = nn.ModuleList(
            [ExtractorBlock(hidden_size, num_heads, ffn_dim) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(hidden_size)
        self.output_proj = nn.Linear(hidden_size, code_dim)
        self.z_final_norm = nn.LayerNorm(code_dim) if latent_z_final_LN else nn.Identity()
        self.gradient_checkpointing = gradient_checkpointing
        self.memory_grid_size = (
            (memory_grid_size, memory_grid_size)
            if isinstance(memory_grid_size, int)
            else tuple(map(int, memory_grid_size))
        )
        if len(self.memory_grid_size) != 2 or min(self.memory_grid_size) <= 0:
            raise ValueError("memory_grid_size must be a positive int or [height, width]")

    def build_memory(self, features, dino_features):
        if features.ndim != 5 or features.shape[1] != self.input_proj.in_features:
            raise ValueError(
                f"Q-Former expects [B,{self.input_proj.in_features},T,H,W], got {tuple(features.shape)}"
            )
        if features.shape[2] != 2 or dino_features.ndim != 5 or dino_features.shape[2] != 5:
            raise ValueError("Expected two VAE slots and five DINO frames")
        if dino_features.shape[:2] != (features.shape[0], self.input_proj.out_features):
            raise ValueError("DINO channel width must equal Q-Former hidden_size (1024 for L/16)")
        wan = self.input_proj(
            pool_video_features(features, self.memory_grid_size).to(self.input_proj.weight.dtype)
        )
        dino = pool_video_features(dino_features, self.memory_grid_size).to(wan.dtype)
        memory = torch.cat((dino, wan), dim=1)
        position = fixed_3d_position(
            [0, 1, 2, 3, 4, 0, 5], *self.memory_grid_size, memory.shape[-1], memory.device, memory.dtype
        )
        return (memory, position)

    def forward(self, features, dino_features):
        memory, position = self.build_memory(features, dino_features)
        b = memory.shape[0]
        queries = self.queries.expand(b, -1, -1).to(memory.dtype)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                queries = checkpoint(block, queries, memory, position, use_reentrant=False)
            else:
                queries = block(queries, memory, position)
        return self.z_final_norm(self.output_proj(self.final_norm(queries)))


class WorldTokenPooler(nn.Module):
    """Compress Cosmos future tokens into action-supervised video queries."""

    def __init__(
        self, input_size=2048, hidden_size=1024, num_heads=16, ffn_dim=4096, num_layers=3, num_queries=32
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_size, hidden_size)
        self.queries = nn.Parameter(torch.randn(1, num_queries, hidden_size) * 0.02)
        self.blocks = nn.ModuleList(
            [
                ExtractorBlock(hidden_size, num_heads, ffn_dim, normalize_memory=True)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_size)

    def forward(self, hidden):
        context = self.input_proj(hidden.to(self.input_proj.weight.dtype))
        queries = self.queries.expand(hidden.shape[0], -1, -1).to(context.dtype)
        for block in self.blocks:
            queries = block(queries, context, 0)
        return self.final_norm(queries)


class VideoDistillationBlock(nn.Module):

    def __init__(self, dim, heads):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=0, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)
        )

    def forward(self, queries, context):
        context = self.context_norm(context)
        queries = queries + self.cross_attn(self.query_norm(queries), context, context, need_weights=False)[0]
        return queries + self.ffn(queries)


def seeded_noise_like(reference, seeds):
    """Generate one CPU float32 Gaussian per sample, independent of batch/device layout."""
    if len(seeds) != len(reference):
        raise ValueError("Expected one noise seed per sample")
    noise = [
        torch.randn(
            reference.shape[1:],
            generator=torch.Generator(device="cpu").manual_seed(int(seed)),
            dtype=torch.float32,
            device="cpu",
        )
        for seed in seeds
    ]
    return torch.stack(noise).to(device=reference.device, dtype=reference.dtype)


def noisy_future_latents(clean, sigma, noise=None):
    """Cosmos FM uses native sigma in [0,1]; the current slot stays clean."""
    if noise is None:
        noise = torch.randn_like(clean)
    amount = torch.as_tensor(sigma, device=clean.device, dtype=clean.dtype).reshape(-1, 1, 1, 1, 1)
    noisy = (1 - amount) * clean + amount * noise
    return (torch.cat((clean[:, :, :1], noisy[:, :, 1:]), dim=2), noise - clean)


class StudentProjector(nn.Module):

    def __init__(self, input_dim=2048, output_dim=1024):
        super().__init__()
        self.conv = nn.Conv3d(input_dim, output_dim, (1, 3, 3), padding=(0, 1, 1))
        self.mlp = nn.Sequential(
            nn.GELU(), nn.Linear(output_dim, output_dim), nn.GELU(), nn.Linear(output_dim, output_dim)
        )

    def forward(self, hidden):
        hidden = hidden.to(self.conv.weight.dtype)
        return self.mlp(self.conv(hidden.permute(0, 4, 1, 2, 3)).permute(0, 2, 3, 4, 1))


def compress_teacher_time(features, future_slots=1, temporal_avg=False, temporal_sample=False):
    """Keep frame zero; reduce the future by interpolation, averaging, or last-frame selection."""
    b, t, n, d = features.shape
    if t < 2:
        raise ValueError("Teacher features must include current and future frames")
    future = features[:, 1:].permute(0, 2, 3, 1).reshape(b, n * d, t - 1)
    future = F.interpolate(future.float(), size=future_slots, mode="linear", align_corners=False)
    future = future.reshape(b, n, d, future_slots).permute(0, 3, 1, 2)
    return torch.cat((features[:, :1], future.to(features.dtype)), dim=1)


def alignment_loss(student, teacher, eps=1e-08):
    if student.shape != teacher.shape:
        raise ValueError(f"Alignment requires identical grids: {student.shape} != {teacher.shape}")
    x, y = (student.float(), teacher.float())
    cosine = (x * y).sum(-1) / (x.norm(dim=-1) * y.norm(dim=-1) + eps)
    return (1 - cosine).mean()


def video_flow_loss(prediction, target):
    error = (prediction.float() - target.float()).square()
    mask = torch.ones_like(error[:, :1])
    mask[:, :, :1] = 0
    return (error * mask).mean()


def sample_video_sigma(batch_size, device, shift=5.0, steps=1000):
    """InternVLA-A1.5: uniform index into its shifted 1000-step sigma schedule."""
    schedule = torch.linspace(1.0, 0.003 / 1.002, steps, device=device)
    sigma = schedule[torch.randint(steps, (batch_size,), device=device)]
    return shift * sigma / (1 + (shift - 1) * sigma)
