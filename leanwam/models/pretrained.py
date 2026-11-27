"""Load only the pretrained components used by Future Extractor."""

from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .core import (
    PredictiveCodeEncoder,
    WorldTokenPooler,
    noisy_future_latents,
    seeded_noise_like,
    pool_video_features,
)
from .cache import COSMOS_WEIGHTS
from .vision import DinoV3Features
from .spec import EXTRACTOR_VERSION, COSMOS_TARGET_NORM_EPS, VIDEO_ACTION_LAYER, image_size_wh


def stage1_weights(path):
    """Reject incompatible teacher feature definitions even when parameter shapes match."""
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    version = state.get("extractor_version", state.get("future_extractor.architecture_version", 0))
    if int(version) != EXTRACTOR_VERSION:
        raise ValueError(
            f"Stage 1 checkpoint version {int(version)} is incompatible with extractor v{EXTRACTOR_VERSION} (Q-Former final LayerNorm before output_proj); retrain Stage 1"
        )
    return state


def component_weights(state, compact_name, prefix):
    if compact_name in state:
        return state[compact_name]
    weights = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    if not weights:
        raise ValueError(f"Stage 1 checkpoint has no {compact_name} weights")
    return weights


def validate_video_teacher_mode(state, cfg):
    """Reject a cache/teacher recipe that does not match its Stage 1 checkpoint."""
    enabled = True
    saved = "video_action_qformer" in state or any((k.startswith("video_action_qformer.") for k in state))
    if enabled != saved:
        raise ValueError(
            f"video_h_as_action_cond must match the Stage 1 checkpoint: config={enabled}, checkpoint={saved}"
        )
    if enabled:
        saved_recipe = tuple(map(int, state.get("video_action_recipe", (VIDEO_ACTION_LAYER, 0))))
        recipe = (int(cfg.get("cosmos_layer_id", VIDEO_ACTION_LAYER)), 0)
        if recipe != saved_recipe:
            raise ValueError(
                f"Cosmos layer/all-features recipe must match the Stage 1 checkpoint: config={recipe}, checkpoint={saved_recipe}"
            )


def future_cosmos_tokens(tap, *, normalize=True, all_features=False):
    """Flatten future patches, or both current/future slots, in temporal/row-major order."""
    if tap.ndim != 5 or tap.shape[1] != 2:
        raise ValueError(f"Expected Cosmos tap [B,2,H,W,C], got {tuple(tap.shape)}")
    future = tap if all_features else tap[:, 1]
    if normalize:
        future = F.layer_norm(future.float(), (future.shape[-1],), eps=COSMOS_TARGET_NORM_EPS)
    return future.flatten(1, -2)


def load_vae(cfg):
    _, vae_module = cosmos_modules()
    return (
        vae_module.CosmosVideoVAE.from_pretrained(
            Path(cfg.cosmos_checkpoint) / "tokenizer.pth", torch_dtype=torch.bfloat16
        )
        .requires_grad_(False)
        .eval()
    )


@torch.no_grad()
def encode_vae_video(vae, video, image_size):
    """Shared online/cache path: scaled clean latents and raw pre-head features."""
    width, height = image_size_wh(image_size)
    if video.shape[1:] != (3, 5, height, width):
        raise ValueError(f"Expected [B,3,5,{height},{width}], got {tuple(video.shape)}")
    video = (video * 2 - 1).to(next(vae.parameters()).dtype)
    latents, features, captured = ([], [], [])

    def capture_pre_head(_module, inputs):
        captured.append(inputs[0])

    handle = vae.model.encoder.head[0].register_forward_pre_hook(capture_pre_head)
    try:
        for item in video:
            captured.clear()
            latent = vae.model.encode(item[None], vae._scale)[0]
            if not captured:
                raise RuntimeError("Cosmos encoder head hook captured no middle features")
            latents.append(latent)
            features.append(torch.cat(captured, dim=2)[0])
    finally:
        handle.remove()
    latents, features = (torch.stack(latents), torch.stack(features))
    if latents.shape[1:] != (16, 2, height // 8, width // 8):
        raise ValueError(f"Unexpected Cosmos latent shape: {tuple(latents.shape)}")
    if features.shape[1:] != (384, 2, height // 8, width // 8):
        raise ValueError(f"Unexpected Cosmos pre-head feature shape: {tuple(features.shape)}")
    return (latents, features)


class FrozenVAEFeatures(nn.Module):
    """Cache both VAE outputs together, without loading DINO, Q-Former, or Cosmos DiT."""

    def __init__(self, cfg):
        super().__init__()
        self.vae = load_vae(cfg)
        self.image_size = image_size_wh(cfg.get("image_size", 224))
        grid = cfg.qformer.get("memory_grid_size", 8)
        self.memory_grid_size = (grid, grid) if isinstance(grid, int) else tuple(map(int, grid))
        self.requires_grad_(False).eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, video):
        clean, hidden = encode_vae_video(self.vae, video, self.image_size)
        pooled = pool_video_features(hidden, self.memory_grid_size)
        pooled = pooled.reshape(len(video), 2, *self.memory_grid_size, 384).permute(0, 4, 1, 2, 3)
        return {"cosmos_latent": clean, "wan_features": pooled}


class FutureExtractor(nn.Module):

    def __init__(self, cfg, *, load_vae_encoder=True):
        super().__init__()
        self.register_buffer("architecture_version", torch.tensor(EXTRACTOR_VERSION))
        self.image_size = image_size_wh(cfg.get("image_size", 224))
        self.vae = load_vae(cfg) if load_vae_encoder else None
        self.dino = DinoV3Features(cfg.dino_checkpoint)
        self.qformer = PredictiveCodeEncoder(
            **dict(cfg.qformer), latent_z_final_LN=bool(cfg.get("latent_z_final_LN", False))
        )

    def train(self, mode=True):
        super().train(mode)
        if self.vae is not None:
            self.vae.eval()
        self.dino.eval()
        return self

    @torch.no_grad()
    def encode_video(self, video):
        """Return final Cosmos latents and encoder features immediately before head."""
        if self.vae is None or video is None:
            raise ValueError("Video and a loaded VAE are required when VAE features are not cached")
        return encode_vae_video(self.vae, video, self.image_size)

    def forward(self, video=None, *, hidden_features=None, dino_features=None):
        if hidden_features is None:
            _, hidden_features = self.encode_video(video)
        if dino_features is None:
            dino_features = self.dino(video)
        return self.qformer(hidden_features, dino_features)

    def load_stage1(self, path, state=None):
        state = stage1_weights(path) if state is None else state
        weights = component_weights(state, "qformer", "future_extractor.qformer.")
        if "z_final_norm.weight" in weights:
            self.qformer.z_final_norm = nn.LayerNorm(self.qformer.output_proj.out_features).to(
                self.qformer.output_proj.weight
            )
        else:
            self.qformer.z_final_norm = nn.Identity()
        self.qformer.load_state_dict(weights, strict=True)
        return self.requires_grad_(False).eval()


class FrozenCosmos(nn.Module):
    """Native Cosmos with differentiable taps; frozen unless Stage 1 opts in."""

    def __init__(self, cfg):
        super().__init__()
        module, _ = cosmos_modules()
        native_cfg = module.Cosmos25DiTConfig(attention_backend="sdpa")
        path = Path(cfg.cosmos_checkpoint) / COSMOS_WEIGHTS
        raw = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        state = {
            k.removeprefix("net."): v
            for k, v in raw.items()
            if isinstance(v, torch.Tensor)
            and (not k.removeprefix("net.").startswith("accum_"))
            and (not k.endswith("._extra_state"))
        }
        with torch.device("meta"):
            self.dit = module.Cosmos25VideoDiT(native_cfg)
        self.dit.load_state_dict(state, strict=True, assign=True)
        if self.dit.blocks[0].cross_attn.k_proj.in_features != 1024:
            raise ValueError("Expected native Cosmos cross-attention context width 1024")
        self.dit.crossattn_proj = nn.Identity()
        self.dit.to(dtype=torch.bfloat16)
        self.gradient_checkpointing = bool(cfg.get("cosmos_gradient_checkpointing", True))
        self.trainable = False
        self.requires_grad_(False).eval()

    def set_trainable(self, enabled=True):
        self.trainable = bool(enabled)
        self.requires_grad_(self.trainable)
        return self.train(self.trainable)

    def train(self, mode=True):
        return super().train(mode if getattr(self, "trainable", False) else False)

    def forward(
        self, noisy, sigma, context, *, tap_layers=(8, 14), return_prediction=True, output_heads=None
    ):
        if context.shape[1:] != (32, 1024):
            raise ValueError(f"Cosmos expects 32 projected z tokens, got {context.shape}")
        tap_layers = set((int(layer) for layer in tap_layers))
        if output_heads is not None and (not return_prediction):
            raise ValueError("Auxiliary heads require the full Cosmos forward")
        if (
            not tap_layers
            and (not return_prediction)
            or any((layer < 0 or layer >= len(self.dit.blocks) for layer in tap_layers))
        ):
            raise ValueError(f"Invalid zero-based Cosmos tap layers: {sorted(tap_layers)}")
        dtype = next(self.dit.parameters()).dtype
        noisy, context = (noisy.to(dtype), context.to(dtype))
        timestep = sigma[:, None].expand(-1, noisy.shape[2]).clone()
        pre = self.dit.pre_dit(noisy, timestep, context, fuse_vae_embedding_in_latents=True)
        tokens = pre["tokens"]
        taps = {}
        for index in range(len(self.dit.blocks)):

            def forward_block(value, condition, layer=index):
                state = dict(pre, context=condition)
                return self.dit.forward_block(layer, value, state)

            if self.gradient_checkpointing and torch.is_grad_enabled():
                tokens = checkpoint(forward_block, tokens, pre["context"], use_reentrant=False)
            else:
                tokens = forward_block(tokens, pre["context"])
            if index in tap_layers:
                taps[index] = tokens.reshape(tokens.shape[0], *pre["meta"]["grid_size"], -1)
            if not return_prediction and index == max(tap_layers):
                break
        prediction = self.dit.post_dit(tokens, pre) if return_prediction else None
        if output_heads is not None:
            return (prediction, taps, {name: head(tokens, pre) for name, head in output_heads.items()})
        return (prediction, taps)


class FrozenStage1Teacher(nn.Module):
    """Stage 2 runtime-only teachers, including the learned z-to-Cosmos projection."""

    def __init__(self, cfg, *, cached_only=False, need_video=True):
        super().__init__()
        if not cfg.get("stage1_checkpoint"):
            raise ValueError("Online Stage 2 distillation requires stage1_checkpoint")
        state = stage1_weights(cfg.stage1_checkpoint)
        self.need_video = need_video
        if need_video:
            validate_video_teacher_mode(state, cfg)
        self.extractor = (
            None if cached_only else FutureExtractor(cfg).load_stage1(cfg.stage1_checkpoint, state=state)
        )
        if not need_video:
            self.requires_grad_(False).eval()
            return
        self.cosmos_projection = nn.Linear(32, 1024)
        self.cosmos_projection.load_state_dict(
            component_weights(state, "cosmos_projection", "cosmos_projection."), strict=True
        )
        self.video_action_qformer = WorldTokenPooler()
        self.video_action_qformer.load_state_dict(
            component_weights(state, "video_action_qformer", "video_action_qformer."), strict=True
        )
        self.cosmos = FrozenCosmos(cfg)
        if bool(state.get("cosmos_finetuned", False)):
            self.cosmos.load_state_dict(component_weights(state, "cosmos", "cosmos."), strict=True)
        del state
        self.layer_id = int(cfg.get("cosmos_layer_id", 17))
        self.all_features = False
        if self.all_features and self.video_action_qformer is None:
            raise ValueError("video_h_layer_all_features requires video_h_as_action_cond=true")
        self.noise_level = float(cfg.get("noise_level", 0.75))
        if not 0 <= self.noise_level <= 1:
            raise ValueError("noise_level must be in [0,1]")
        self.requires_grad_(False).eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, video=None, cached_z=None, *, clean_latents=None, noise_seeds=None):
        if not self.need_video:
            if cached_z is None and (self.extractor is None or video is None):
                raise ValueError("FE distillation requires cached_z or the original five-frame video")
            return (self.extractor(video) if cached_z is None else cached_z, None)
        hidden = None
        if clean_latents is None:
            if self.extractor is None or video is None:
                raise ValueError("The cached-only Cosmos teacher requires clean_latents and cached_z")
            clean_latents, hidden = self.extractor.encode_video(video)
        if cached_z is None and (self.extractor is None or video is None):
            raise ValueError("Supply cached_z when running the cached-only Cosmos teacher")
        z = self.extractor(video, hidden_features=hidden) if cached_z is None else cached_z
        clean = clean_latents.to(torch.bfloat16)
        sigma = torch.full((len(clean),), self.noise_level, device=clean.device)
        noise = seeded_noise_like(clean, noise_seeds) if noise_seeds is not None else None
        noisy, _ = noisy_future_latents(clean, sigma, noise=noise)
        context = self.cosmos_projection(z.to(self.cosmos_projection.weight.dtype))
        _, taps = self.cosmos(noisy, sigma, context, tap_layers=(self.layer_id,), return_prediction=False)
        future = future_cosmos_tokens(
            taps[self.layer_id], normalize=self.video_action_qformer is None, all_features=self.all_features
        )
        if self.video_action_qformer is not None:
            future = self.video_action_qformer(future)
        return (z, future)


def cosmos_modules():
    from leanwam.vendor.cosmos import cosmos_video_dit, cosmos_video_vae

    return cosmos_video_dit, cosmos_video_vae
