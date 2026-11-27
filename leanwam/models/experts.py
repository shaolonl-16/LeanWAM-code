"""World/action experts with separate weights and one masked joint attention.

Q is the Qwen context (final layer, or corresponding layers in v3); C/F are
current/future world tokens; A contains state, action-register and noisy-action
tokens. Q supplies keys/values either
to the joint attention or to separate WE cross-attention on even blocks.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from leanwam.models.dit import BasicTransformerBlock


def validate_query_count(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def configure_mot(config, stage):
    """The paper uses 12 paired experts; Stage 1 overrides AE depth to 16."""
    from leanwam.config import validate_legacy_architecture

    validate_legacy_architecture(config)
    config.framework.action_model.diffusion_model_cfg.num_layers = 12
    if stage == 2:
        config.framework.qwenvl.keep_first_n_layers = 12
        action = config.framework.action_model
        if (
            int(action.get("dino_num_queries", 64)) != 64
            or int(action.get("dino_qformer_num_layers", 6)) != 6
        ):
            raise ValueError("LeanWAM requires a 6-layer, 64-query visual resampler")
        if any(config.framework.get(k, 32) != 32 for k in ("mot_num_fe_queries", "mot_num_video_queries")):
            raise ValueError("LeanWAM requires 32 predictive-code and 32 world-token queries")
        if not config.framework.future_extractor.get(
            "FE_teacher_LN", True
        ) or not config.framework.future_extractor.get("video_teacher_LN", True):
            raise ValueError("LeanWAM requires normalized distillation targets")
    return True


def attention_groups(value, name, required=None):
    groups = tuple(value)
    if not groups or len(set(groups)) != len(groups) or set(groups) - {"Q", "C", "F", "A"}:
        raise ValueError(f"{name} must list unique groups from Q, C, F, A")
    if required is not None and required not in groups:
        raise ValueError(f"{name} must include {required} for within-group self-attention")
    return groups


def joint_attention_mask(
    context_mask,
    num_current,
    num_future,
    num_action,
    current_groups=("Q", "C", "F", "A"),
    action_groups=("C", "A"),
    current_mask=None,
):
    """SDPA boolean mask: rows [C,F,A], columns [Q,C,F,A], True = visible.

    These are per-layer edges. Across layers F can still receive information
    from A indirectly via C when C is allowed to attend A.
    """
    batch, num_context = context_mask.shape
    lengths = dict(Q=num_context, C=num_current, F=num_future, A=num_action)
    columns, offset = ({}, 0)
    for group, length in lengths.items():
        columns[group] = slice(offset, offset + length)
        offset += length
    mask = torch.zeros(
        num_current + num_future + num_action, offset, device=context_mask.device, dtype=torch.bool
    )
    start = 0
    for length, allowed in (
        (num_current, current_groups),
        (num_future, ("Q", "C", "F")),
        (num_action, action_groups),
    ):
        for group in allowed:
            mask[start : start + length, columns[group]] = True
        start += length
    mask = mask[None, None].expand(batch, 1, -1, -1).clone()
    mask[:, :, :, :num_context] &= context_mask[:, None, None, :].bool()
    if current_mask is not None:
        if current_mask.shape != (batch, num_current):
            raise ValueError("Current-camera mask does not match MoT current tokens")
        mask[:, :, :, columns["C"]] &= current_mask[:, None, None, :].bool()
    return mask


class ContextKeyValue(nn.Module):
    """One layer's private Qwen normalization and K/V projections."""

    def __init__(self, dim, eps, bias):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps)
        self.to_k = nn.Linear(dim, dim, bias=bias)
        self.to_v = nn.Linear(dim, dim, bias=bias)

    def forward(self, context):
        context = self.norm(context)
        return (self.to_k(context), self.to_v(context))


def scaled_attention(queries, keys, values, heads, mask):
    batch, _, dim = queries.shape
    split_heads = lambda x: x.reshape(batch, -1, heads, dim // heads).transpose(1, 2)
    return (
        F.scaled_dot_product_attention(
            split_heads(queries), split_heads(keys), split_heads(values), attn_mask=mask, dropout_p=0.0
        )
        .transpose(1, 2)
        .reshape(batch, -1, dim)
    )


class WorldActionExperts(nn.Module):
    """Trainable WE and distillation heads; AE remains owned by the action head."""

    def __init__(
        self,
        action_head,
        vlm_dim,
        current_groups=("Q", "C", "F", "A"),
        action_groups=("C", "A"),
        gradient_checkpointing=False,
        context_cross=False,
        num_fe_queries=32,
        num_video_queries=32,
        num_current_tokens=64,
        distill_fe=True,
        distill_video=True,
        layerwise_context=False,
        learnable_current=False,
    ):
        super().__init__()
        self.num_current_tokens = validate_query_count(num_current_tokens, "num_current_tokens")
        self.num_fe_queries = validate_query_count(num_fe_queries, "mot_num_fe_queries")
        self.num_video_queries = validate_query_count(num_video_queries, "mot_num_video_queries")
        self.num_future_queries = 32 + 32
        self.distill_fe, self.distill_video = (True, True)
        self.layerwise_context = bool(False)
        cfg = action_head.model.config
        dim = int(action_head.input_embedding_dim)
        self.current_groups = attention_groups(current_groups, "WE_cur_attn_mask")
        self.action_groups = attention_groups(action_groups, "AE_attn_mask", "A")
        self.context_cross = False
        self.gradient_checkpointing = gradient_checkpointing
        self.context_projection = nn.Identity() if vlm_dim == dim else nn.Linear(vlm_dim, dim)
        self.future_queries = nn.Parameter(torch.empty(1, self.num_future_queries, dim))
        nn.init.trunc_normal_(self.future_queries, std=0.02)
        self.world_blocks = nn.ModuleList(
            [
                BasicTransformerBlock(
                    dim,
                    cfg.num_attention_heads,
                    cfg.attention_head_dim,
                    dropout=cfg.dropout,
                    activation_fn=cfg.activation_fn,
                    attention_bias=cfg.attention_bias,
                    upcast_attention=cfg.upcast_attention,
                    norm_type="layer_norm",
                    norm_elementwise_affine=True,
                    norm_eps=cfg.norm_eps,
                    positional_embeddings=cfg.positional_embeddings,
                    num_positional_embeddings=cfg.max_num_positional_embeddings,
                    final_dropout=cfg.final_dropout,
                )
                for _ in action_head.model.transformer_blocks
            ]
        )
        self.context_layers = nn.ModuleList(
            [ContextKeyValue(dim, cfg.norm_eps, cfg.attention_bias) for _ in self.world_blocks]
        )
        self.context_cross_layers = nn.ModuleDict({})
        self.fe_norm = nn.LayerNorm(dim)
        self.fe_projection = nn.Linear(dim, 32)
        self.video_norm = nn.LayerNorm(dim)
        self.video_projection = nn.Linear(dim, 1024)
        self.apply(self._init_weights)
        with torch.no_grad():
            for index, block in enumerate(self.world_blocks, start=1):
                scale = math.sqrt(3.0 * index)
                block.attn1.to_out[0].weight.div_(scale)
                block.ff.net[2].weight.div_(scale)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm) and module.elementwise_affine:
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def distillation_predictions(self, future):
        fe_hidden, video_hidden = future.split((32, 32), dim=1)
        z = video = None
        z = self.fe_projection(self.fe_norm(fe_hidden))
        video = self.video_projection(self.video_norm(video_hidden))
        return (z, video)

    @staticmethod
    def _world_attention_inputs(world_block, context_layer, world, context):
        world_norm = world_block.norm1(world)
        if world_block.pos_embed is not None:
            world_norm = world_block.pos_embed(world_norm)
        attn = world_block.attn1
        if context_layer is None:
            return (attn.to_q(world_norm), attn.to_k(world_norm), attn.to_v(world_norm))
        context_k, context_v = context_layer(context)
        return (
            attn.to_q(world_norm),
            torch.cat((context_k, attn.to_k(world_norm)), dim=1),
            torch.cat((context_v, attn.to_v(world_norm)), dim=1),
        )

    @staticmethod
    def _action_attention_inputs(action_block, action, temb):
        if action_block.norm_type == "ada_norm":
            action_norm = action_block.norm1(action, temb)
            modulation = None
        else:
            modulation = action_block.adaLN_modulation(temb).chunk(6, dim=-1)
            shift_attn, scale_attn = modulation[:2]
            action_norm = action_block.norm1(action) * (1 + scale_attn[:, None]) + shift_attn[:, None]
        if action_block.pos_embed is not None:
            action_norm = action_block.pos_embed(action_norm)
        attn = action_block.attn1
        return (attn.to_q(action_norm), attn.to_k(action_norm), attn.to_v(action_norm), modulation)

    _attend = staticmethod(scaled_attention)

    @staticmethod
    def _finish_block(
        block, hidden, attended, modulation=None, cross_layer=None, context=None, context_mask=None
    ):
        attended = block.attn1.to_out[1](block.attn1.to_out[0](attended))
        if block.final_dropout is not None:
            attended = block.final_dropout(attended)
        hidden = hidden + (attended if modulation is None else modulation[2][:, None] * attended)
        if cross_layer is not None:
            hidden = cross_layer(hidden, context, context_mask)
        ff_input = block.norm3(hidden)
        if modulation is not None:
            ff_input = ff_input * (1 + modulation[4][:, None]) + modulation[3][:, None]
        ff_output = block.ff(ff_input)
        return hidden + (ff_output if modulation is None else modulation[5][:, None] * ff_output)

    def _joint_block(
        self,
        world_block,
        action_block,
        context_layer,
        world,
        action,
        context,
        temb,
        mask,
        cross_layer=None,
        context_mask=None,
    ):
        world_q, prefix_k, prefix_v = self._world_attention_inputs(world_block, context_layer, world, context)
        action_q, action_k, action_v, modulation = self._action_attention_inputs(action_block, action, temb)
        attended = self._attend(
            torch.cat((world_q, action_q), dim=1),
            torch.cat((prefix_k, action_k), dim=1),
            torch.cat((prefix_v, action_v), dim=1),
            world_block.attn1.heads,
            mask,
        )
        world_attn, action_attn = attended.split((world.shape[1], action.shape[1]), dim=1)
        return (
            self._finish_block(
                world_block,
                world,
                world_attn,
                cross_layer=cross_layer,
                context=context,
                context_mask=context_mask,
            ),
            self._finish_block(action_block, action, action_attn, modulation),
        )

    def _initial_world(self, current):
        if current.shape[1:] != (self.num_current_tokens, self.future_queries.shape[-1]):
            raise ValueError(f"MoT expects {self.num_current_tokens} C tokens at the expert hidden width")
        return torch.cat((current, self.future_queries.expand(len(current), -1, -1).to(current.dtype)), dim=1)

    def _project_context(self, context):
        return self.context_projection(context)

    def _layer_context(self, context, index):
        return context

    @staticmethod
    def _context_mask(context, context_mask):
        if context_mask is None:
            return torch.ones(context.shape[:2], dtype=torch.bool, device=context.device)
        if context_mask.shape != context.shape[:2]:
            raise ValueError("Qwen context mask does not match its token sequence")
        return context_mask

    def _expert_attention_mask(self, context_mask, num_action, current_mask=None, action_mask=None):
        prefix_mask = context_mask
        mask = joint_attention_mask(
            prefix_mask,
            self.num_current_tokens,
            self.num_future_queries,
            num_action,
            self.current_groups,
            self.action_groups,
            current_mask,
        )
        if action_mask is not None:
            if action_mask.shape != (context_mask.shape[0], num_action):
                raise ValueError("Action key mask must match the AE token sequence")
            mask[:, :, :, -num_action:] &= action_mask[:, None, None, :].bool()
        return mask

    def _context_modules(self, index):
        private_kv = self.context_layers[index]
        cross = None
        return (private_kv, cross)

    def run_experts(
        self,
        action_head,
        context,
        current,
        action_tokens,
        timesteps,
        context_mask,
        current_mask=None,
        state_condition=None,
        action_mask=None,
    ):
        """One synchronous pass through all paired layers, returning A and F."""
        if len(self.world_blocks) != len(action_head.model.transformer_blocks):
            raise ValueError("WE and AE must have the same depth")
        context_mask = self._context_mask(self._layer_context(context, 0), context_mask)
        world = self._initial_world(current)
        mask = self._expert_attention_mask(context_mask, action_tokens.shape[1], current_mask, action_mask)
        temb = action_head.model.timestep_encoder(timesteps)
        if state_condition is not None:
            temb = temb + state_condition.to(temb.dtype)
        for index, (world_block, action_block) in enumerate(
            zip(self.world_blocks, action_head.model.transformer_blocks)
        ):
            context_layer, cross_layer = self._context_modules(index)
            layer_context = self._layer_context(context, index)
            args = (world_block, action_block, context_layer, world, action_tokens, layer_context, temb, mask)
            if self.training and self.gradient_checkpointing and torch.is_grad_enabled():
                world, action_tokens = checkpoint(self._joint_block, *args, use_reentrant=False)
            else:
                world, action_tokens = self._joint_block(*args)
        return (action_tokens, world[:, self.num_current_tokens :])

    @torch.no_grad()
    def prepare_world_cache(self, context, current, context_mask=None, current_mask=None):
        """Run WE once and cache layer-input K/V: [Q,C,F], or [C,F] in cross mode.

        This cache is local to one predict_action call. It cannot be reused when
        observations change or when WE can read actions. Context is already
        mapped to the expert width by context_projection.
        """
        if "A" in self.current_groups:
            raise ValueError("Cannot cache WE when WE_cur_attn_mask contains A")
        world = self._initial_world(current)
        context_mask = self._context_mask(self._layer_context(context, 0), context_mask)
        mask = self._expert_attention_mask(context_mask, 0, current_mask)
        cache = []
        for index, block in enumerate(self.world_blocks):
            context_layer, cross_layer = self._context_modules(index)
            layer_context = self._layer_context(context, index)
            queries, keys, values = self._world_attention_inputs(block, context_layer, world, layer_context)
            cache.append((keys, values))
            attended = self._attend(queries, keys, values, block.attn1.heads, mask)
            world = self._finish_block(
                block,
                world,
                attended,
                cross_layer=cross_layer,
                context=layer_context,
                context_mask=context_mask,
            )
        return cache

    def run_action_with_cache(
        self,
        action_head,
        action_tokens,
        timesteps,
        context_mask,
        world_cache,
        current_mask=None,
        state_condition=None,
    ):
        if len(world_cache) != len(action_head.model.transformer_blocks):
            raise ValueError("Cached WE and AE must have the same depth")
        num_world = self.num_current_tokens + self.num_future_queries
        mask = self._expert_attention_mask(context_mask, action_tokens.shape[1], current_mask)[
            :, :, num_world:
        ]
        temb = action_head.model.timestep_encoder(timesteps)
        if state_condition is not None:
            temb = temb + state_condition.to(temb.dtype)
        for block, (prefix_k, prefix_v) in zip(action_head.model.transformer_blocks, world_cache):
            queries, keys, values, modulation = self._action_attention_inputs(block, action_tokens, temb)
            attended = self._attend(
                queries,
                torch.cat((prefix_k, keys), dim=1),
                torch.cat((prefix_v, values), dim=1),
                block.attn1.heads,
                mask,
            )
            action_tokens = self._finish_block(block, action_tokens, attended, modulation)
        return action_tokens

    def velocity(
        self,
        action_head,
        context,
        current,
        noisy_actions,
        state_features,
        timesteps,
        context_mask,
        world_cache=None,
        current_mask=None,
        state_attention_dropout_mask=None,
    ):
        action_features = action_head.action_encoder(noisy_actions, timesteps)
        if action_head.config.add_pos_embed:
            positions = torch.arange(noisy_actions.shape[1], device=noisy_actions.device)
            action_features = action_features + action_head.position_embedding(positions)[None]
        action_tokens = action_head._compose_dit_input(action_features, state_features)
        action_mask = action_head.state_key_mask(action_tokens, state_features, state_attention_dropout_mask)
        state_condition = action_head.state_adaln_condition(state_features)
        if world_cache is None:
            action_tokens, future = self.run_experts(
                action_head,
                context,
                current,
                action_tokens,
                timesteps,
                context_mask,
                current_mask,
                state_condition,
                action_mask=action_mask,
            )
        else:
            if action_mask is not None:
                raise ValueError(
                    "State attention dropout is training-only; do not apply it to cached inference"
                )
            action_tokens = self.run_action_with_cache(
                action_head,
                action_tokens,
                timesteps,
                context_mask,
                world_cache,
                current_mask,
                state_condition,
            )
            future = None
        velocity = action_head.action_decoder(action_tokens[:, -noisy_actions.shape[1] :])
        return (velocity, future)

    def forward(
        self,
        action_head,
        context,
        current,
        actions,
        state=None,
        context_mask=None,
        current_mask=None,
        state_dropout_mask=None,
        state_attention_dropout_mask=None,
    ):
        context = self._project_context(context)
        noise = torch.randn_like(actions)
        t = action_head.sample_time(len(actions), actions.device, actions.dtype)
        noisy_actions = (1 - t[:, None, None]) * noise + t[:, None, None] * actions
        timesteps = (t * action_head.num_timestep_buckets).long()
        state_features = action_head.encode_state(state, state_dropout_mask)
        velocity, future = self.velocity(
            action_head,
            context,
            current,
            noisy_actions,
            state_features,
            timesteps,
            context_mask,
            current_mask=current_mask,
            state_attention_dropout_mask=state_attention_dropout_mask,
        )
        action_loss = (velocity.float() - (actions - noise).float()).square().mean()
        student_z, student_video = self.distillation_predictions(future)
        return (action_loss, student_z, student_video)

    @torch.no_grad()
    def predict_action(
        self, action_head, context, current, state=None, context_mask=None, current_mask=None, noise=None
    ):
        context = self._project_context(context)
        reference = self._layer_context(context, 0)
        actions = (
            torch.randn(
                len(reference),
                action_head.action_horizon,
                action_head.action_dim,
                device=reference.device,
                dtype=reference.dtype,
            )
            if noise is None
            else noise
        )
        state_features = action_head.state_encoder(state) if state is not None else None
        num_steps = int(action_head.num_inference_timesteps)
        if num_steps < 1:
            raise ValueError("num_inference_timesteps must be positive")
        context_mask = self._context_mask(reference, context_mask)
        world_cache = (
            self.prepare_world_cache(context, current, context_mask, current_mask)
            if "A" not in self.current_groups
            else None
        )
        for step in range(num_steps):
            timesteps = torch.full(
                (len(reference),),
                int(step / num_steps * action_head.num_timestep_buckets),
                dtype=torch.long,
                device=reference.device,
            )
            velocity, _ = self.velocity(
                action_head,
                context,
                current,
                actions,
                state_features,
                timesteps,
                context_mask,
                world_cache,
                current_mask,
            )
            actions = actions + velocity / num_steps
        return actions
