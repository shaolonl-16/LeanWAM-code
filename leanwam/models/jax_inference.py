"""Inference-only JAX/XLA backend for the LIBERO Stage-2 MoT checkpoint.

Torch modules describe the graph; torchax lowers their operators to JAX. No
Torch/CUDA callback is permitted in a compiled prediction. Training is untouched.
"""

import torch
from torch import nn
import torch.nn.functional as F
import jax
import jax.numpy as jnp
import torchax
from torchax import amp


def install_amp_compatibility():
    # torchax 0.0.14 PROMOTE assumes flat positional arguments; cat/stack use
    # tensor lists. Apply PyTorch's dtype promotion to floating tensor leaves.
    # CUDA AMP evaluates LayerNorm in FP32; torchax's initial table omits it.
    for op in (torch.ops.aten.layer_norm.default, torch.ops.aten.native_layer_norm.default):
        amp.autocast_policy[op] = amp.CastPolicy.FP32
    # torchax also handles Python functions directly, before ATen dispatch.
    # Those aliases must have the same autocast rule as their ATen operators.
    for op in (
        F.linear,
        F.conv1d,
        F.conv2d,
        F.conv3d,
        F.scaled_dot_product_attention,
        torch.mm,
        torch.bmm,
        torch.matmul,
        torch.ops.aten.convolution.default,
    ):
        amp.autocast_policy[op] = amp.CastPolicy.LOWER_PRECISION_FP
    if getattr(amp.execute_policy, "_leanwam_nested_promote", False):
        return
    original = amp.execute_policy
    from torch.utils import _pytree

    def execute(policy, args, kwargs, dtype):
        if policy != amp.CastPolicy.PROMOTE:
            return original(policy, args, kwargs, dtype)
        leaves = _pytree.tree_leaves((args, kwargs))
        tensors = [x for x in leaves if isinstance(x, torch.Tensor) and x.is_floating_point()]
        if not tensors:
            return args, kwargs
        dtypes = {x.dtype for x in tensors}
        target = (
            torch.float64
            if torch.float64 in dtypes
            else (
                torch.float32
                if torch.float32 in dtypes or {torch.float16, torch.bfloat16} <= dtypes
                else tensors[0].dtype
            )
        )
        return _pytree.tree_map(
            lambda x: x.to(target) if isinstance(x, torch.Tensor) and x.is_floating_point() else x,
            (args, kwargs),
        )

    execute._leanwam_nested_promote = True
    amp.execute_policy = execute


def gated_delta(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    """FP32 chunkwise gated-delta recurrence, using a triangular solve and scan."""
    env = torchax.default_env()
    q, k, v, g, b = env.t2j_iso((query, key, value, g, beta))
    dtype = q.dtype
    if use_qk_l2norm_in_kernel:
        # FLA normalizes BF16 inputs with FP32 reduction and rounds back to BF16.
        q = (
            q.astype(jnp.float32)
            * jax.lax.rsqrt(jnp.sum(q.astype(jnp.float32) ** 2, -1, keepdims=True) + 1e-6)
        ).astype(dtype)
        k = (
            k.astype(jnp.float32)
            * jax.lax.rsqrt(jnp.sum(k.astype(jnp.float32) ** 2, -1, keepdims=True) + 1e-6)
        ).astype(dtype)
    q, k, v = [x.transpose(0, 2, 1, 3).astype(jnp.float32) for x in (q, k, v)]
    b, g = [x.transpose(0, 2, 1).astype(jnp.float32) for x in (b, g)]
    B, H, L, K = q.shape
    V = v.shape[-1]
    C = chunk_size
    pad = (-L) % C
    q, k, v = [
        jnp.pad(x, ((0, 0), (0, 0), (0, pad), (0, 0))).reshape(B, H, -1, C, x.shape[-1]) for x in (q, k, v)
    ]
    b, g = [jnp.pad(x, ((0, 0), (0, 0), (0, pad))).reshape(B, H, -1, C) for x in (b, g)]
    q = q / (K**0.5)
    g = jnp.cumsum(g, -1)
    decay = jnp.exp(jnp.tril(g[..., None] - g[..., None, :])) * jnp.tril(jnp.ones((C, C)))
    kb = k * b[..., None]
    vb = v * b[..., None]
    lower = jnp.tril(jnp.matmul(kb, k.swapaxes(-1, -2)) * decay, -1)
    eye = jnp.broadcast_to(jnp.eye(C, dtype=jnp.float32), lower.shape)
    transform = jax.lax.linalg.triangular_solve(
        eye + lower, eye, left_side=True, lower=True, unit_diagonal=True
    )
    v = jnp.matmul(transform, vb)
    kc = jnp.matmul(transform, kb * jnp.exp(g)[..., None])
    init = (
        jnp.zeros((B, H, K, V), jnp.float32)
        if initial_state is None
        else env.t2j_iso(initial_state).astype(jnp.float32)
    )

    def step(state, inputs):
        qi, ki, vi, kci, gi, di = inputs
        vn = vi - jnp.matmul(kci, state)
        att = jnp.tril(jnp.matmul(qi, ki.swapaxes(-1, -2)) * di)
        out = jnp.matmul(qi * jnp.exp(gi)[..., None], state) + jnp.matmul(att, vn)
        state = state * jnp.exp(gi[..., -1, None, None]) + jnp.matmul(
            (ki * jnp.exp(gi[..., -1, None] - gi)[..., None]).swapaxes(-1, -2), vn
        )
        return state, out

    state, out = jax.lax.scan(step, init, tuple(jnp.moveaxis(x, 2, 0) for x in (q, k, v, kc, g, decay)))
    out = jnp.moveaxis(out, 0, 2).reshape(B, H, -1, V)[:, :, :L].transpose(0, 2, 1, 3).astype(dtype)
    return env.j2t_iso(out), env.j2t_iso(state) if output_final_state else None


def install_attention(env):
    def sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        assert dropout_p == 0, "Inference-only attention"
        q, k, v, mask = env.t2j_iso((q, k, v, attn_mask))
        mask_arg = mask if mask is not None and mask.dtype == jnp.bool_ else None
        bias = mask if mask is not None and mask.dtype != jnp.bool_ else None
        impl = "cudnn" if q.shape[-1] <= 128 and q.dtype in (jnp.bfloat16, jnp.float16) else "xla"
        out = jax.nn.dot_product_attention(
            q.transpose(0, 2, 1, 3),
            k.transpose(0, 2, 1, 3),
            v.transpose(0, 2, 1, 3),
            mask=mask_arg,
            bias=bias,
            is_causal=is_causal,
            scale=scale,
            implementation=impl,
        )
        return env.j2t_iso(out.transpose(0, 2, 1, 3))

    for op in (
        F.scaled_dot_product_attention,
        torch.ops.aten.scaled_dot_product_attention,
        torch.ops.aten.scaled_dot_product_attention.default,
    ):
        env.override_op_definition(op, sdpa)


class Vision(nn.Module):
    def __init__(self, core, grid):
        super().__init__()
        self.visual = core.visual
        self.grid = tuple(tuple(map(int, row)) for row in grid)
        self.lengths = tuple(t * h * w for t, h, w in self.grid)
        idx = [[] for _ in range(4)]
        weights = [[] for _ in range(4)]
        order = []
        offset = 0
        merge = core.visual.spatial_merge_size
        n = core.visual.num_grid_per_side
        for t, h, w in self.grid:
            assert t == 1, "Only two still-camera images are supported"
            hi = torch.linspace(0, n - 1, h)
            wi = torch.linspace(0, n - 1, w)
            hf = hi.int()
            wf = wi.int()
            hc = (hf + 1).clamp(max=n - 1)
            wc = (wf + 1).clamp(max=n - 1)
            dh = hi - hf
            dw = wi - wf
            ii = [hf[:, None] * n + wf, hf[:, None] * n + wc, hc[:, None] * n + wf, hc[:, None] * n + wc]
            ww = [
                (1 - dh[:, None]) * (1 - dw),
                (1 - dh[:, None]) * dw,
                dh[:, None] * (1 - dw),
                dh[:, None] * dw,
            ]
            for i in range(4):
                idx[i].extend(ii[i].flatten().tolist())
                weights[i].extend(ww[i].flatten().tolist())
            order.extend(
                (
                    torch.arange(h * w)
                    .reshape(h // merge, merge, w // merge, merge)
                    .permute(0, 2, 1, 3)
                    .flatten()
                    + offset
                ).tolist()
            )
            offset += h * w
        self.register_buffer("pos_indices", torch.tensor(idx, device=core.visual.pos_embed.weight.device))
        self.register_buffer(
            "pos_coefficients",
            torch.tensor(
                weights, device=core.visual.pos_embed.weight.device, dtype=core.visual.pos_embed.weight.dtype
            ),
        )
        self.register_buffer("pos_order", torch.tensor(order, device=core.visual.pos_embed.weight.device))
        with torch.no_grad():
            rot = core.visual.rot_pos_emb(torch.tensor(grid, device=core.visual.pos_embed.weight.device))
            emb = torch.cat((rot, rot), -1)
        self.register_buffer("rot_cos", emb.cos())
        self.register_buffer("rot_sin", emb.sin())

    def forward(self, pixels):
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb_vision

        x = self.visual.patch_embed(pixels)
        pos = self.visual.pos_embed(self.pos_indices) * self.pos_coefficients[:, :, None]
        x = x + (pos[0] + pos[1] + pos[2] + pos[3])[self.pos_order]
        for block in self.visual.blocks:
            a = block.attn
            y = block.norm1(x)
            L = y.shape[0]
            q, k, v = a.qkv(y).reshape(L, 3, a.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
            q, k = apply_rotary_pos_emb_vision(q, k, self.rot_cos, self.rot_sin)
            out = []
            start = 0
            for length in self.lengths:
                qq, kk, vv = [z[start : start + length].transpose(0, 1)[None] for z in (q, k, v)]
                out.append(
                    F.scaled_dot_product_attention(qq, kk, vv, scale=a.scaling)[0]
                    .transpose(0, 1)
                    .reshape(length, -1)
                )
                start += length
            x = x + a.proj(torch.cat(out, 0))
            x = x + block.mlp(block.norm2(x))
        return self.visual.merger(x)


class Text(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.text = core.language_model
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNormGated

        for block in self.text.layers:
            if block.layer_type == "linear_attention":
                a = block.linear_attn
                a.causal_conv1d_fn = None
                a.chunk_gated_delta_rule = gated_delta
                # Native fallback norm, with the exact same learned scale.
                norm = Qwen3_5RMSNormGated(
                    a.head_v_dim, eps=a.norm.eps if hasattr(a.norm, "eps") else a.norm.variance_epsilon
                )
                norm.weight = a.norm.weight
                a.norm = norm

    def forward(self, ids, position_ids, image_indices, image_features, mask):
        x = self.text.embed_tokens(ids)
        x = x.reshape(-1, x.shape[-1]).index_copy(0, image_indices, image_features).reshape(*ids.shape, -1)
        pos = self.text.rotary_emb(x, position_ids)
        length = ids.shape[1]
        causal = (
            torch.tril(torch.ones(length, length, device=x.device, dtype=torch.bool))[None, None]
            & mask[:, None, None, :]
        )
        for block in self.text.layers:
            x = block(
                x,
                position_embeddings=pos,
                attention_mask=None if block.layer_type == "linear_attention" else causal,
                past_key_values=None,
                use_cache=False,
                position_ids=position_ids,
            )
        return self.text.norm(x).float()


class Dino(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.dino_vision_encoder
        h = model.action_model
        self.fusion = h.dino_feature_fusion
        self.merger = h.dino_view_merger
        self.adapter = h.dino_visual_adapter
        self.indices = tuple(model.dino_feat_indices)
        assert not model.per_view_dino_adapter and model.num_camera_views == 2
        # Geometry-only RoPE is fixed at 224x224. HF caches coordinates using
        # lru_cache, which must never retain a JAX tracer between compilations.
        parameter = next(self.encoder.parameters())
        with torch.no_grad():
            cos, sin = self.encoder.rope_embeddings(
                torch.empty(2, 3, 224, 224, device=parameter.device, dtype=parameter.dtype)
            )
        self.register_buffer("rot_cos", cos)
        self.register_buffer("rot_sin", sin)

    def forward(self, pixels):
        x = self.encoder.embeddings(pixels)
        pos = (self.rot_cos, self.rot_sin)
        features = []
        for i, layer in enumerate(self.encoder.layer, 1):
            x = layer(x, position_embeddings=pos)
            if i in self.indices:
                features.append(x)
        x = self.fusion(features)
        x = self.merger(x.reshape(1, 2, *x.shape[1:]), (14, 14))
        return self.adapter(x.to(next(self.adapter.parameters()).dtype))


class Head(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head
        from .inference import CompiledActionLoop

        self.loop = CompiledActionLoop(head, compile_step=False, compact_action_kv=True)

    def forward(self, context, current, state, mask, noise):
        return self.loop(
            dict(
                context=context,
                current=current,
                state=state,
                context_mask=mask,
                current_mask=None,
                noise=noise,
            )
        )


class JaxLeanWAMRuntime:
    """Fixed B=1, two-camera LIBERO inference; all learned computations stay timed."""

    def __init__(self, model, grid):
        if model.training:
            raise ValueError("Call eval() before JAX conversion")
        assert model.use_mot and not model.use_mot_v3 and not model.use_context_query
        assert model.action_model.action_horizon == 16 and model.action_model.num_inference_timesteps == 10
        torch.backends.mha.set_fastpath_enabled(False)
        install_amp_compatibility()
        self.env = torchax.default_env()
        self.env.config.use_dlpack_for_data_conversion = True
        install_attention(self.env)
        core = model.qwen_vl_interface.model.model
        modules = {
            "vision": Vision(core, grid),
            "text": Text(core),
            "dino": Dino(model),
            "head": Head(model.action_model),
        }
        self.weights = {}
        self.functions = {}
        self.compiles = {}
        for name, module in modules.items():
            module.eval()
            weights, fn = torchax.extract_jax(module, self.env)

            def wrapped(w, *args, _fn=fn):
                with amp.autocast("jax", dtype=torch.bfloat16, env=self.env):
                    return _fn(w, args)

            self.weights[name] = weights
            self.functions[name] = jax.jit(wrapped)
        self.grid = tuple(tuple(map(int, row)) for row in grid)
        self.image_token_id = core.config.image_token_id

    def prepare(self, prepared, noise):
        p = prepared["qwen"]
        assert tuple(tuple(map(int, row)) for row in p["image_grid_thw"].cpu().tolist()) == self.grid
        assert (
            bool(p["attention_mask"].all()) and p["input_ids"].shape[0] == 1
        ), "No padding supported in this first B=1 backend"
        indices = torch.nonzero(p["input_ids"].flatten() == self.image_token_id).flatten()
        values = dict(
            pixels=p["pixel_values"],
            ids=p["input_ids"],
            positions=p["position_ids"],
            image_indices=indices,
            mask=p["attention_mask"].bool(),
            dino=prepared["dino"]["pixels"],
            state=prepared["state"],
            noise=noise,
        )
        return jax.device_put(self.env.t2j_copy(values), jax.devices("gpu")[0])

    def predict(self, inputs, return_components=False):
        visual = self.functions["vision"](self.weights["vision"], inputs["pixels"])
        current = self.functions["dino"](self.weights["dino"], inputs["dino"])
        context = self.functions["text"](
            self.weights["text"],
            inputs["ids"],
            inputs["positions"],
            inputs["image_indices"],
            visual,
            inputs["mask"],
        )
        actions = self.functions["head"](
            self.weights["head"], context, current, inputs["state"], inputs["mask"], inputs["noise"]
        )
        return (actions, context, current, visual) if return_components else actions

    def synchronize(self, result):
        jax.block_until_ready(result)
