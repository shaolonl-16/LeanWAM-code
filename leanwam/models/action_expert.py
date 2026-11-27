# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modified by [Jinhui YE/ HKUST] in [2026].
# Modification: [rm and add some connect adapter to match with starVLA, e.g., "rm "].

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
from leanwam.models.action_encoding import SinusoidalPositionalEncoding, swish
from leanwam.models.dit import DiT
from leanwam.models.spec import mot_variant


class MLP(nn.Module):

    def __init__(self, input_dim, hidden_dim=1024, output_dim=2048):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(F.relu(self.layer1(x)))


class ActionEncoder(nn.Module):

    def __init__(self, action_dim, hidden_size=1024):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.layer1 = nn.Linear(action_dim, hidden_size)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError("Expected `timesteps` to have shape (B,) so we can replicate across T.")
        a_emb = self.layer1(actions)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.layer2(x))
        x = self.layer3(x)
        return x


class VisualFeatureAdapter(nn.Module):
    """Q-Former-style adapter from frozen vision patch tokens to DiT tokens."""

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        num_queries: int = 64,
        num_heads: int = 8,
        num_layers: int = 6,
        dropout: float = 0.0,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"DINO Q-Former hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}"
            )
        self.input_norm = nn.LayerNorm(feature_dim)
        self.feature_proj = nn.Linear(feature_dim, hidden_dim)
        self.query_embed = nn.Parameter(torch.empty(1, num_queries, hidden_dim))
        nn.init.trunc_normal_(self.query_embed, std=0.02)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

    def forward(self, patch_tokens: torch.Tensor, memory_key_padding_mask=None) -> torch.Tensor:
        memory = self.feature_proj(self.input_norm(patch_tokens))
        queries = self.query_embed.expand(patch_tokens.shape[0], -1, -1)
        return self.transformer_decoder(
            tgt=queries, memory=memory, memory_key_padding_mask=memory_key_padding_mask
        )


DiTConfig = {
    "num_layers": 36,
    "input_embedding_dim": 2048,
    "attention_head_dim": 64,
    "num_attention_heads": 32,
}


class LayerwiseFlowmatchingActionHead(nn.Module):

    def __init__(self, global_config, **kwargs):
        super().__init__()
        action_config = global_config.framework.action_model
        diffusion_model_cfg = action_config.diffusion_model_cfg
        for k, v in DiTConfig.items():
            if diffusion_model_cfg.get(k, None) is None:
                diffusion_model_cfg[k] = v
        _DIT_NON_KWARGS = {"action_dit_hidden_dim"}
        diffusion_model_cfg_kwargs = {
            k: v for k, v in diffusion_model_cfg.items() if k not in _DIT_NON_KWARGS
        }
        self.input_embedding_dim = diffusion_model_cfg_kwargs["input_embedding_dim"]
        self.model = DiT(**diffusion_model_cfg_kwargs)
        self.dit_out_hidden_size = self.input_embedding_dim
        self.action_dim = action_config.action_dim
        self.action_horizon = int(action_config.action_horizon)
        self.num_inference_timesteps = action_config.num_inference_timesteps
        self.state_encoder = (
            MLP(input_dim=action_config.state_dim, output_dim=self.input_embedding_dim)
            if action_config.state_dim
            else None
        )
        self.adaln_state = bool(action_config.get("adaln_state", False))
        if self.adaln_state and (
            self.state_encoder is None
            or diffusion_model_cfg_kwargs.get("norm_type") not in {"ada_norm", "ada_norm_zero"}
        ):
            raise ValueError("adaln_state requires positive state_dim and ada_norm/ada_norm_zero")
        self.action_encoder = ActionEncoder(
            action_dim=action_config.action_dim, hidden_size=self.input_embedding_dim
        )
        self.action_decoder = MLP(
            input_dim=self.input_embedding_dim, hidden_dim=1024, output_dim=self.action_dim
        )
        self.use_dino = bool(action_config.get("use_dino", False))
        if (
            self.use_dino
            and (not bool(diffusion_model_cfg_kwargs.get("interleave_self_attention", False)))
            and (mot_variant(global_config.framework) is None)
        ):
            raise ValueError(
                "use_dino=true requires diffusion_model_cfg.interleave_self_attention=true so DINO, state, learnable, and action tokens can exchange information"
            )
        if self.use_dino:
            dino_feature_dim = int(action_config.get("dino_feature_dim", 0))
            if dino_feature_dim <= 0:
                raise ValueError("use_dino=true requires a positive action_model.dino_feature_dim")
            self.dino_visual_adapter = VisualFeatureAdapter(
                feature_dim=dino_feature_dim,
                hidden_dim=self.input_embedding_dim,
                num_queries=int(action_config.get("dino_num_queries", 32)),
                num_heads=int(action_config.get("dino_qformer_num_heads", 8)),
                num_layers=int(action_config.get("dino_qformer_num_layers", 3)),
                dropout=float(action_config.get("dino_qformer_dropout", 0.0)),
            )
            num_future_tokens = int(action_config.get("dino_num_learnable_tokens", 2))
        else:
            self.dino_visual_adapter = None
            num_future_tokens = int(action_config.num_target_vision_tokens)
        if num_future_tokens < 0:
            raise ValueError("The number of action-model learnable tokens cannot be negative")
        self.future_tokens = (
            nn.Embedding(num_future_tokens, self.input_embedding_dim) if num_future_tokens > 0 else None
        )
        if self.future_tokens is not None:
            nn.init.trunc_normal_(self.future_tokens.weight, mean=0.0, std=0.02, a=-0.04, b=0.04)
        if action_config.add_pos_embed:
            self.position_embedding = nn.Embedding(action_config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        self.beta_dist = Beta(action_config.noise_beta_alpha, action_config.noise_beta_beta)
        self.num_timestep_buckets = action_config.num_timestep_buckets
        self.config = action_config

    def _adapt_dino_tokens(self, dino_patch_tokens: torch.Tensor = None, memory_key_padding_mask=None):
        if not self.use_dino:
            return None
        if dino_patch_tokens is None:
            raise ValueError("use_dino=true but no DINOv3 patch tokens were provided to the action model")
        adapter_parameter = next(self.dino_visual_adapter.parameters())
        tokens = dino_patch_tokens.to(device=adapter_parameter.device, dtype=adapter_parameter.dtype)
        if memory_key_padding_mask is None:
            return self.dino_visual_adapter(tokens)
        return self.dino_visual_adapter(
            tokens, memory_key_padding_mask=memory_key_padding_mask.to(tokens.device)
        )

    def _compose_dit_input(
        self,
        action_features: torch.Tensor,
        state_features: torch.Tensor = None,
        dino_visual_tokens: torch.Tensor = None,
    ) -> torch.Tensor:
        """Build the token sequence, with state tokens first when present."""
        batch_size = action_features.shape[0]
        tokens = []
        if state_features is not None and (not self.adaln_state):
            tokens.append(state_features)
        if dino_visual_tokens is not None:
            tokens.append(dino_visual_tokens)
        if self.future_tokens is not None:
            tokens.append(self.future_tokens.weight.unsqueeze(0).expand(batch_size, -1, -1))
        tokens.append(action_features)
        return torch.cat(tokens, dim=1)

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return (self.config.noise_s - sample) / self.config.noise_s

    def encode_state(self, state, dropout_mask=None):
        return self.state_encoder(state) if state is not None else None

    def state_adaln_condition(self, state_features):
        return None

    def state_key_mask(self, tokens, state_features, dropout_mask=None):
        return None

    def forward(
        self,
        vl_embs_list: list,
        actions: torch.Tensor,
        state: torch.Tensor = None,
        encoder_attention_mask=None,
        dino_patch_tokens: torch.Tensor = None,
        state_dropout_mask: torch.Tensor = None,
        state_attention_dropout_mask: torch.Tensor = None,
    ):
        """
        vl_embs: list of torch.Tensor, each shape (B, seq_length, feature_dim)
        actions: shape (B, action_horizon, D_action)
        encoder_attention_mask: optional (B, seq_length) bool/int
        """
        device = actions.device
        num_layers = len(vl_embs_list)
        B, L, D = vl_embs_list[0].shape
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        t = t[:, None, None]
        noisy_trajectory = (1 - t) * noise + t * actions
        velocity = actions - noise
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized)
        state_features = self.encode_state(state, state_dropout_mask)
        dino_visual_tokens = self._adapt_dino_tokens(dino_patch_tokens)
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs
        sa_embs = self._compose_dit_input(action_features, state_features, dino_visual_tokens)
        state_mask = self.state_key_mask(sa_embs, state_features, state_attention_dropout_mask)
        attention_kwargs = {} if state_mask is None else {"attention_mask": state_mask[:, None, :]}
        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs_list,
            timestep=t_discretized,
            encoder_attention_mask=encoder_attention_mask,
            return_pre_output=True,
            timestep_condition=self.state_adaln_condition(state_features),
            **attention_kwargs,
        )
        pred = self.action_decoder(model_output)
        pred_actions = pred[:, -actions.shape[1] :]
        loss = (pred_actions.float() - velocity.float()).square().mean()
        return loss

    @torch.no_grad()
    def predict_action(
        self,
        vl_embs_list: list,
        state: torch.Tensor = None,
        encoder_attention_mask=None,
        dino_patch_tokens: torch.Tensor = None,
    ) -> torch.Tensor:
        batch_size = vl_embs_list[0].shape[0]
        device = vl_embs_list[0].device
        actions = torch.randn(
            size=(batch_size, self.action_horizon, self.action_dim),
            dtype=vl_embs_list[0].dtype,
            device=device,
        )
        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps
        state_features = self.state_encoder(state) if state is not None else None
        dino_visual_tokens = self._adapt_dino_tokens(dino_patch_tokens)
        for t in range(num_steps):
            t_cont = t / float(num_steps)
            t_discretized_int = int(t_cont * self.num_timestep_buckets)
            timesteps_tensor = torch.full(
                size=(batch_size,), fill_value=t_discretized_int, device=device, dtype=torch.long
            )
            action_features = self.action_encoder(actions, timesteps_tensor)
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs
            sa_embs = self._compose_dit_input(action_features, state_features, dino_visual_tokens)
            model_output = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embs_list,
                timestep=timesteps_tensor,
                encoder_attention_mask=encoder_attention_mask,
                return_pre_output=True,
                timestep_condition=self.state_adaln_condition(state_features),
            )
            pred = self.action_decoder(model_output)
            pred_velocity = pred[:, -self.action_horizon :]
            actions = actions + dt * pred_velocity
        return actions

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype


def get_action_model(config=None):
    """
    Factory: build FlowmatchingActionHead from global framework config.

    Args:
        config: Global config (expects config.framework.action_model namespace).

    Returns:
        FlowmatchingActionHead: Initialized FlowMatchingActionHead.
    """
    return LayerwiseFlowmatchingActionHead(global_config=config)
