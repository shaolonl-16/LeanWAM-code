"""LeanWAM: train predictive codes and world tokens, then distill them into paired experts."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from leanwam.serving.image_tools import to_pil_preserve
from leanwam.models.base import baseframework
from leanwam.compat import populate_layerwise_dit_cfg
from leanwam.models.policy_base import PolicyBase
from leanwam.models.action_expert import get_action_model
from leanwam.models.core import (
    WorldTokenPooler,
    StudentProjector,
    alignment_loss,
    sample_video_sigma,
    video_flow_loss,
    noisy_future_latents,
    teacher_target_layer_norm,
)
from leanwam.models.pretrained import FutureExtractor, FrozenCosmos, FrozenStage1Teacher, future_cosmos_tokens
from leanwam.models.qwen_queries import keep_first_qwen_layers
from leanwam.models.vision import DinoFeatureFusion, DinoViewMerger, dino_hidden_indices
from leanwam.models.spec import (
    VIDEO_ACTION_LAYER,
    image_size_wh,
    normalize_distillation_target,
    teacher_temporal_mode,
    active_losses,
)
from leanwam.models.experts import configure_mot, WorldActionExperts
from leanwam.models.augmentation_config import AugmentationConfig, LIBERO_CAMERA_TOKENS


def batch_tensor(examples, key, device, dtype=torch.float32):
    return torch.as_tensor(np.stack([sample[key] for sample in examples]), device=device, dtype=dtype)


def video_tensor(examples, device):
    return batch_tensor(examples, "future_video", device) / 255.0


class LeanWAMStage1(baseframework):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.enabled_losses = active_losses(config.framework, stage=1)
        configure_mot(config, stage=1)
        cfg = config.framework.future_extractor
        self.cosmos_output_feature = False
        teacher_temporal_mode(cfg)
        self.use_video_action = True
        if int(cfg.qformer.num_queries) != 32 or int(cfg.qformer.code_dim) != 32:
            raise ValueError("Future Extractor uses exactly 32 tokens of width 32")
        if config.datasets.vla_data.get("camera_mode", "head") != "head":
            raise ValueError("Stage 1 uses only the head/primary camera; set camera_mode=head")
        action = config.framework.action_model
        stage1_depth = action.get("stage1_num_layers", None)
        if stage1_depth is not None:
            if isinstance(stage1_depth, bool) or not isinstance(stage1_depth, int) or stage1_depth < 1:
                raise ValueError("framework.action_model.stage1_num_layers must be a positive integer")
            action.diffusion_model_cfg.num_layers = stage1_depth
        if action.get("use_dino", False) or int(action.num_target_vision_tokens) != 0:
            raise ValueError(
                "Stage 1 action head uses proprio + noisy actions, with zero register/DINO tokens"
            )
        if int(action.repeated_diffusion_steps) != 1:
            raise ValueError("Stage 1 requires repeated_diffusion_steps=1")
        populate_layerwise_dit_cfg(
            config,
            dit_hidden_dim=int(action.hidden_size),
            num_dit_layers=int(action.diffusion_model_cfg.num_layers),
        )
        self.future_extractor = FutureExtractor(cfg)
        self.action_model = get_action_model(config)
        self.cosmos = FrozenCosmos(cfg)
        self.action_projection = nn.Linear(32, int(action.hidden_size))
        self.cosmos_projection = nn.Linear(32, 1024)
        self.semantic_projector = StudentProjector()
        self.geometric_projector = StudentProjector()
        recipe = (int(cfg.get("cosmos_layer_id", VIDEO_ACTION_LAYER)), 0)
        if recipe != (VIDEO_ACTION_LAYER, 0):
            self.register_buffer("video_action_recipe", torch.tensor(recipe))
        self.video_action_qformer = WorldTokenPooler()
        self.video_action_projection = (
            nn.Identity() if int(action.hidden_size) == 1024 else nn.Linear(1024, int(action.hidden_size))
        )
        object.__setattr__(self, "_alignment_teachers", None)
        object.__setattr__(self, "_depth_teacher", None)

    @torch.no_grad()
    def _targets(self, examples, video, dino_features):
        from leanwam.models.teachers import AlignmentTeachers, semantic_target

        targets = {}
        for name in ("semantic", "geometric"):
            if self.enabled_losses[name] and all((name in sample for sample in examples)):
                targets[name] = batch_tensor(examples, name, video.device)
        if "semantic" not in targets:
            cfg = self.config.framework.future_extractor
            targets["semantic"] = semantic_target(dino_features, temporal_avg=False, temporal_sample=False)
        if "geometric" not in targets:
            if self._alignment_teachers is None:
                teachers = (
                    AlignmentTeachers(self.config.framework.future_extractor, names=("geometric",))
                    .to(video.device)
                    .eval()
                )
                object.__setattr__(self, "_alignment_teachers", teachers)
            targets.update(self._alignment_teachers(video))
        return targets

    def _action_loss(self, examples, z, condition):
        action_rows = [i for i, sample in enumerate(examples) if "action" in sample]
        if not action_rows:
            return z.sum() * 0
        action_examples = [examples[i] for i in action_rows]
        actions = batch_tensor(action_examples, "action", condition.device, condition.dtype)
        state = batch_tensor(action_examples, "state", condition.device, condition.dtype)
        if state.ndim == 2:
            state = state[:, None]
        context = condition[action_rows]
        return self.action_model([context] * len(self.action_model.model.transformer_blocks), actions, state)

    def forward(self, examples, **kwargs):
        device = next(self.future_extractor.qformer.parameters()).device
        video = video_tensor(examples, device)
        cached_vae = ["cosmos_latent" in sample or "wan_features" in sample for sample in examples]
        if any(cached_vae):
            if not all(("wan_features" in s and "cosmos_latent" in s for s in examples)):
                raise ValueError(
                    "Stage 1 requires both VAE cache components for every sample; use --kind vae"
                )
            dtype = next(self.future_extractor.vae.parameters()).dtype
            clean = batch_tensor(examples, "cosmos_latent", device, dtype)
            hidden = batch_tensor(examples, "wan_features", device, dtype)
            height, width = video.shape[-2:]
            grid = self.future_extractor.qformer.memory_grid_size
            if (
                clean is not None
                and clean.shape[1:] != (16, 2, height // 8, width // 8)
                or hidden.shape[1:] != (384, 2, *grid)
            ):
                raise ValueError("VAE cache shapes do not match the video resolution or Q-Former memory grid")
        else:
            clean, hidden = self.future_extractor.encode_video(video)
        dino_features = self.future_extractor.dino(video)
        targets = self._targets(examples, video, dino_features)
        z = self.future_extractor(hidden_features=hidden, dino_features=dino_features)
        condition = self.action_projection(z)
        cfg = self.config.framework.future_extractor
        action_loss = video_loss = semantic_loss = geometric_loss = z.new_zeros(())
        sigma = sample_video_sigma(len(examples), device, float(cfg.get("video_noise_shift", 5)))
        noise = None
        noisy, flow_target = noisy_future_latents(clean, sigma, noise=noise)
        semantic_layer = int(cfg.get("semantic_layer_id", 8))
        geometric_layer = int(cfg.get("geometric_layer_id", 13))
        video_layer = int(cfg.get("cosmos_layer_id", VIDEO_ACTION_LAYER))
        tap_layers = tuple(
            (
                layer
                for layer, enabled in ((semantic_layer, True), (geometric_layer, True), (video_layer, True))
                if enabled
            )
        )
        prediction, taps = self.cosmos(noisy, sigma, self.cosmos_projection(z), tap_layers=tap_layers)
        video_queries = self.video_action_qformer(
            future_cosmos_tokens(taps[video_layer], normalize=False, all_features=False)
        )
        condition = torch.cat((condition, self.video_action_projection(video_queries)), dim=1)
        action_loss = self._action_loss(examples, z, condition)
        video_loss = video_flow_loss(prediction, flow_target)
        aligned_slots = slice(None)
        semantic_loss = alignment_loss(
            self.semantic_projector(taps[semantic_layer])[:, aligned_slots],
            targets["semantic"][:, aligned_slots],
        )
        geometric_loss = alignment_loss(
            self.geometric_projector(taps[geometric_layer])[:, aligned_slots],
            targets["geometric"][:, aligned_slots],
        )
        weights = cfg.loss_weights
        total = (
            weights.action * action_loss
            + weights.video * video_loss
            + weights.semantic * semantic_loss
            + weights.geometric * geometric_loss
        )
        return {
            "total_loss": total,
            "action_loss": action_loss,
            "video_loss": video_loss,
            "semantic_loss": semantic_loss,
            "geometric_loss": geometric_loss,
        }


class LeanWAMStage2(PolicyBase):
    use_mot = False
    use_mot_v3 = False
    use_context_query = False
    per_view_dino_adapter = False
    use_aug_reki = False
    state_drop = 0.0
    num_future_queries = 64
    num_fe_queries = 16

    def __init__(self, config):
        self.enabled_losses = active_losses(config.framework, stage=2)
        augmentation_options = AugmentationConfig.from_data_config(config.datasets.vla_data)
        if augmentation_options is not None:
            augmentation_options.validate_framework(config.framework)
        use_mot = configure_mot(config, stage=2)
        action = config.framework.action_model
        self.state_drop = float(action.get("state_drop", 0.0))
        for key, default in (("dino_num_queries", 64), ("dino_qformer_num_layers", 6)):
            if key not in action:
                action[key] = default
        super().__init__(config, action_dit_num_layers=action.diffusion_model_cfg.get("num_layers"))
        self.use_mot = use_mot
        self.use_mot_v3 = False
        self.augmentation_options = augmentation_options
        self.use_aug_reki = augmentation_options is not None
        self.use_context_query = False
        self.per_view_dino_adapter = False
        camera_mode = self.config.datasets.vla_data.get("camera_mode", "head")
        if camera_mode not in {"head", "two", "three"}:
            raise ValueError("Future Extractor camera_mode must be head, two, or three")
        self.num_camera_views = {"head": 1, "two": 2, "three": 3}[camera_mode]
        kept = keep_first_qwen_layers(
            self.qwen_vl_interface, self.config.framework.qwenvl.get("keep_first_n_layers", 16)
        )
        self.config.framework.qwenvl.num_vl_layers = kept
        self.num_fe_queries = 32
        self.action_model.mot = WorldActionExperts(
            self.action_model,
            int(self.config.framework.qwenvl.vl_hidden_dim),
            current_groups=self.config.framework.get("WE_cur_attn_mask", ["Q", "C", "F", "A"]),
            action_groups=self.config.framework.get("AE_attn_mask", ["C", "A"]),
            gradient_checkpointing=bool(self.config.trainer.get("gradient_checkpointing", False)),
            context_cross=False,
            num_fe_queries=self.config.framework.get("mot_num_fe_queries", 32),
            num_video_queries=self.config.framework.get("mot_num_video_queries", 32),
            num_current_tokens=64 * 1,
            distill_fe=True,
            distill_video=True,
            layerwise_context=False,
            learnable_current=not self.use_dino,
        )
        self.num_fe_queries = self.action_model.mot.num_fe_queries
        self.num_future_queries = self.action_model.mot.num_future_queries
        self.project_layers = nn.ModuleList()
        if self.use_dino:
            action_cfg = self.config.framework.action_model
            layers = action_cfg.get("dino_feat_layers", [-12, -8, -4])
            self.dino_feat_indices = dino_hidden_indices(
                layers, self.dino_vision_encoder.config.num_hidden_layers
            )
            self.action_model.dino_feature_fusion = DinoFeatureFusion(
                int(action_cfg.dino_feature_dim), len(self.dino_feat_indices)
            )
        self.observation_size = image_size_wh(self.config.datasets.vla_data.obs_image_size)
        if self.use_dino:
            self.action_model.dino_view_merger = DinoViewMerger(
                int(self.config.framework.action_model.dino_feature_dim),
                self.num_camera_views,
                num_special_tokens=1 + self.dino_num_register_tokens,
            )
        if self.use_aug_reki:
            self.qwen_vl_interface.add_camera_role_tokens(LIBERO_CAMERA_TOKENS)
        processor = self.qwen_vl_interface.processor.image_processor
        processor.do_resize = True
        processor.size["shortest_edge"] = min(
            processor.size["shortest_edge"], int(np.prod(self.observation_size))
        )
        object.__setattr__(self, "_teacher", None)
        self._future_hidden = None
        if config.trainer.get("gradient_checkpointing", False):
            self.qwen_vl_interface.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.train()

    def _camera_indices(self, examples):
        """Missing metadata means a full, canonically ordered deployment observation."""
        result = []
        for sample in examples:
            images = sample["image"]
            count = len(images) if isinstance(images, (list, tuple)) else 1
            ids = sample.get("camera_indices")
            if ids is None:
                if self.num_camera_views == 1 and count > 1:
                    count = 1
                if count != self.num_camera_views:
                    raise ValueError("Partial camera observations require explicit camera_indices")
                ids = list(range(count))
            ids = [int(index) for index in ids]
            if (
                len(ids) != count
                or not ids
                or len(set(ids)) != len(ids)
                or any((index < 0 or index >= self.num_camera_views for index in ids))
            ):
                raise ValueError("Invalid canonical LIBERO camera_indices")
            result.append(ids)
        return result

    def _prepare_camera_views(self, batch_images, camera_indices=None):
        prepared = []
        for index, images in enumerate(batch_images):
            views = images if isinstance(images, (list, tuple)) else [images]
            if self.num_camera_views == 1:
                views = views[:1]
            expected = self.num_camera_views if camera_indices is None else len(camera_indices[index])
            if len(views) != expected:
                raise ValueError(f"Expected {self.num_camera_views} camera views, got {len(views)}")
            prepared.append(
                [
                    to_pil_preserve(img)
                    .convert("RGB")
                    .resize(self.observation_size, Image.Resampling.BICUBIC)
                    for img in views
                ]
            )
        return prepared

    def _encode_vl_hidden_states(self, batch_images, instructions, camera_indices=None):
        batch_images = self._prepare_camera_views(batch_images, camera_indices)
        camera_kwargs = {} if camera_indices is None else {"camera_indices": camera_indices}
        inputs = self.qwen_vl_interface.build_qwenvl_inputs(
            images=batch_images, instructions=instructions, **camera_kwargs
        )
        mask = inputs["attention_mask"]
        output = self.qwen_vl_interface.model.model(
            **inputs, output_hidden_states=False, return_dict=True, use_cache=False
        )
        context = output.last_hidden_state.to(next(self.action_model.parameters()).dtype)
        return (context, mask.bool())

    def _extract_dino_tokens(self, pixel_values):
        self.dino_vision_encoder.eval()
        with torch.no_grad():
            outputs = self.dino_vision_encoder(
                pixel_values=pixel_values, output_hidden_states=True, return_dict=True
            )
            features = [outputs.hidden_states[index] for index in self.dino_feat_indices]
        return self.action_model.dino_feature_fusion(features)

    def _encode_dino_patch_tokens(self, batch_images, camera_indices=None):
        if not self.use_dino:
            return None
        views = self._prepare_camera_views(batch_images, camera_indices)
        images = [image for sample in views for image in sample]
        pixels = self.dino_image_processor(images=images, return_tensors="pt", do_resize=False)[
            "pixel_values"
        ]
        parameter = next(self.dino_vision_encoder.parameters())
        tokens = self._extract_dino_tokens(pixels.to(device=parameter.device, dtype=parameter.dtype))
        if self.use_aug_reki:
            grid = (self.observation_size[1] // 16, self.observation_size[0] // 16)
            ids = (
                camera_indices
                if camera_indices is not None
                else [list(range(self.num_camera_views)) for _ in views]
            )
            return self.action_model.dino_view_merger.variable_views(tokens, grid, ids)
        tokens = tokens.reshape(len(views), self.num_camera_views, tokens.shape[1], tokens.shape[2])
        grid = (self.observation_size[1] // 16, self.observation_size[0] // 16)
        return self.action_model.dino_view_merger(tokens, grid)

    def _mot_current_tokens(self, dino_tokens, batch_size, camera_indices=None):
        """C is adapted DINO observations or 64 shared learned tokens without DINO."""
        if not self.use_dino:
            return self.action_model.mot.current_queries.expand(batch_size, -1, -1)
        return self._adapt_current_dino_tokens(dino_tokens, camera_indices)

    def _adapt_current_dino_tokens(self, tokens, camera_indices=None):
        """MoT current tokens: one shared adapter, optionally batched over views."""
        if isinstance(tokens, tuple):
            memory, padding_mask = tokens
            return self.action_model._adapt_dino_tokens(memory, memory_key_padding_mask=padding_mask)
        return self.action_model._adapt_dino_tokens(tokens)

    @torch.no_grad()
    def _teacher_targets(self, examples, device):
        have_z = all(("future_z" in sample for sample in examples))
        have_video = all(("cosmos_future" in sample for sample in examples))
        if have_z and have_video:
            return (
                batch_tensor(examples, "future_z", device),
                batch_tensor(examples, "cosmos_future", device),
            )
        cfg = self.config.framework.future_extractor
        if self._teacher is None:
            teacher = FrozenStage1Teacher(cfg, need_video=not have_video).to(device).eval()
            object.__setattr__(self, "_teacher", teacher)
        cached_z = batch_tensor(examples, "future_z", device) if have_z else None
        z, video = self._teacher(video_tensor(examples, device), cached_z=cached_z)
        if have_video:
            video = batch_tensor(examples, "cosmos_future", device)
        return (z, video)

    def _distillation_target(self, features, name, examples):
        target = features.float()
        if not normalize_distillation_target(self.config.framework.future_extractor, name):
            return target
        if name == "future_z":
            return teacher_target_layer_norm(target)
        complete_cache = all(("cosmos_future" in s for s in examples))
        normalized = [complete_cache and bool(s.get(f"{name}_normalized", False)) for s in examples]
        if all(normalized):
            return target
        if not any(normalized):
            return teacher_target_layer_norm(target)
        target = target.clone()
        rows = [i for i, done in enumerate(normalized) if not done]
        target[rows] = teacher_target_layer_norm(target[rows])
        return target

    def forward(self, examples, **kwargs):
        return self._forward_mot(examples)

    def _forward_mot(self, examples):
        images = [sample["image"] for sample in examples]
        instructions = [sample["lang"] for sample in examples]
        state = [sample["state"] for sample in examples] if "state" in examples[0] else None
        instructions, state = self._route_state(instructions, state)
        camera_kwargs = {"camera_indices": self._camera_indices(examples)} if self.use_aug_reki else {}
        dino = self._encode_dino_patch_tokens(images, **camera_kwargs)
        current = self._mot_current_tokens(dino, len(images), **camera_kwargs)
        context, mask = self._encode_vl_hidden_states(images, instructions, **camera_kwargs)
        reference = context
        state = self._state_to_action_tensor(state, reference)
        actions = batch_tensor(examples, "action", reference.device, reference.dtype)
        if actions.shape[1] != self.action_horizon:
            raise ValueError(
                f"FE action labels must contain {self.action_horizon} steps starting at t; got {actions.shape[1]}. Check the dataloader action_horizon."
            )
        teacher_z, teacher_video = self._teacher_targets(examples, reference.device)
        target_z = self._distillation_target(teacher_z, "future_z", examples)
        target_video = self._distillation_target(teacher_video, "cosmos_future", examples)
        repeats = int(self.config.framework.action_model.get("repeated_diffusion_steps", 2))
        if repeats < 1:
            raise ValueError("repeated_diffusion_steps must be positive")
        repeat = lambda x: x.repeat(repeats, 1, 1) if x is not None else None
        repeated_context = repeat(context)
        action_loss, student_z, student_video = self.action_model.mot(
            self.action_model,
            repeated_context,
            repeat(current),
            repeat(actions),
            state=repeat(state),
            context_mask=mask.repeat(repeats, 1),
        )
        target_z, target_video = (repeat(target_z), repeat(target_video))

        def distillation_loss(student, target):
            if target is None:
                return action_loss.new_zeros(())
            if student.shape != target.shape:
                raise ValueError(f"MoT distillation shape mismatch: {student.shape} != {target.shape}")
            return F.smooth_l1_loss(student.float(), target)

        distill_fe = distillation_loss(student_z, target_z)
        distill_video = distillation_loss(student_video, target_video)
        weights = self.config.framework.future_extractor.loss_weights
        return dict(
            action_loss=action_loss,
            distill_fe_loss=distill_fe,
            distill_video_loss=distill_video,
            total_loss=weights.action * action_loss
            + weights.distill_fe * distill_fe
            + weights.distill_video * distill_video,
        )

    def clear_inference_runtime(self):
        runtime = getattr(self, "_inference_runtime", None)
        if runtime is not None:
            runtime.close()
            self._inference_runtime = None

    def train(self, mode=True):
        if mode:
            self.clear_inference_runtime()
        return super().train(mode)

    def _apply(self, *args, **kwargs):
        self.clear_inference_runtime()
        return super()._apply(*args, **kwargs)

    def load_state_dict(self, *args, **kwargs):
        self.clear_inference_runtime()
        return super().load_state_dict(*args, **kwargs)

    def get_inference_runtime(self):
        from leanwam.models.inference import TorchLeanWAMRuntime, inference_options

        options = inference_options(self.config)
        runtime = getattr(self, "_inference_runtime", None)
        if runtime is None or runtime.options != options:
            self.clear_inference_runtime()
            runtime = TorchLeanWAMRuntime(self, options)
            self._inference_runtime = runtime
        return runtime

    def prepare_for_inference(self, use_bf16=False):
        """Use FP32 for the action branch; optionally use BF16 for its encoders.

        Called before the policy server moves the model to its device, avoiding
        a lossy FP32 -> BF16 -> FP32 round trip for action checkpoint weights.
        Training does not call this method.
        """
        if use_bf16:
            self.qwen_vl_interface.bfloat16()
            if self.dino_vision_encoder is not None:
                self.dino_vision_encoder.bfloat16()
        for module in (self.action_model, self.project_layers):
            if any((p.dtype != torch.float32 for p in module.parameters())):
                module.float()

    @torch.inference_mode()
    def predict_action(self, examples=None, **kwargs):
        try:
            with torch.autocast(device_type=self.action_model.device.type, enabled=False):
                if not self.training and any(
                    (
                        self.config.framework.get(name, False)
                        for name in (
                            "qwen_dino_parallel",
                            "cuda_graph",
                            "compile_action",
                            "compact_action_kv",
                        )
                    )
                ):
                    return self.get_inference_runtime().predict(examples)
                return self._predict_action(examples)
        finally:
            self._future_hidden = None

    def _predict_action(self, examples):
        images = [to_pil_preserve(sample["image"]) for sample in examples]
        instructions = [sample["lang"] for sample in examples]
        state = [sample["state"] for sample in examples] if "state" in examples[0] else None
        instructions, state = self._route_state(instructions, state)
        camera_kwargs = {"camera_indices": self._camera_indices(examples)} if self.use_aug_reki else {}
        dino = self._encode_dino_patch_tokens(images, **camera_kwargs)
        hidden, mask = self._encode_vl_hidden_states(images, instructions, **camera_kwargs)
        reference = hidden
        state = self._state_to_action_tensor(state, reference)
        current = self._mot_current_tokens(dino, len(images), **camera_kwargs)
        mask_kwargs = {}
        actions = self.action_model.mot.predict_action(
            self.action_model, hidden, current, state=state, context_mask=mask, **mask_kwargs
        )
        return {"normalized_actions": actions.float().cpu().numpy()}
