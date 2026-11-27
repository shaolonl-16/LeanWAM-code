"""Public paper terminology translated to the original serialization contract."""

import os
from pathlib import Path
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent


def load_config(stage=2, path=None, local=None, overrides=()):
    cfg = OmegaConf.load(path or ROOT / "configs" / f"stage{stage}.yaml")
    OmegaConf.set_struct(cfg, True)
    local = local or os.environ.get("LEANWAM_LOCAL_CONFIG")
    if local:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(local))
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    if int(cfg.stage) not in (1, 2):
        raise ValueError("stage must be 1 or 2")
    return cfg


def require(cfg, *fields):
    missing = [key for key in fields if OmegaConf.select(cfg, key) in (None, "")]
    if missing:
        raise ValueError("Fill these fields in your local YAML (pass --local): " + ", ".join(missing))


def policy_seed(public):
    """Preserve each backend's original RNG default unless explicitly overridden."""
    value = public.inference.seed
    if value is None:
        return 20261113 if public.inference.backend == "jax" else None
    return int(value)


def execution_horizon(public, benchmark=None):
    """An explicit horizon overrides benchmark defaults; standalone serving uses 10."""
    value = public.inference.execution_horizon
    if value is None:
        value = OmegaConf.select(
            public, f"evaluation.{benchmark}.execution_horizon",
            default=12 if benchmark == "libero" else 10,
        )
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 16:
        raise ValueError("inference.execution_horizon must be an integer in [1, 16], or null")
    return value


def legacy_config(public):
    """Keep checkpoint/cache names inside this boundary; expose only LeanWAM settings."""
    p = OmegaConf.to_container(public, resolve=True)
    stage, assets, data = int(p["stage"]), p["assets"], p["data"]
    q = dict(p["future_extractor"])
    q["num_queries"] = q.pop("predictive_tokens")
    video = p["video_model"]
    losses = p["losses"]
    fe = dict(
        qformer=q,
        image_size=video["image_size"],
        dino_checkpoint=assets["dino"],
        cosmos_checkpoint=assets["cosmos"],
        vggt_checkpoint=assets["vggt"],
        stage1_checkpoint=assets["stage1_checkpoint"],
        video_h_as_action_cond=True,
        semantic_layer_id=video["semantic_layer"],
        geometric_layer_id=video["geometric_layer"],
        cosmos_layer_id=video["world_layer"],
        noise_level=video["teacher_noise"],
        cache_noise_seed=video["cache_noise_seed"],
        video_noise_shift=video["noise_shift"],
        cosmos_gradient_checkpointing=video["gradient_checkpointing"],
        FE_teacher_LN=True,
        video_teacher_LN=True,
        loss_weights=(
            losses
            if stage == 1
            else dict(action=losses["action"], distill_fe=losses["code"], distill_video=losses["world"])
        ),
    )
    action = dict(p["action_expert"])
    diffusion = action.pop("diffusion")
    depth = action.pop("num_layers")
    action.update(
        action_model_type="LayerwiseFM",
        use_dino=stage == 2,
        dino_model_path=assets["dino"],
        num_target_vision_tokens=0 if stage == 1 else 32,
        action_execution_horizon=execution_horizon(public),
        diffusion_model_cfg=dict(
            diffusion,
            action_dit_hidden_dim=action["hidden_size"],
            num_layers=depth,
            norm_type="ada_norm_zero",
            interleave_self_attention=True,
            positional_embeddings=None,
        ),
    )
    framework = dict(
        name=f"LeanWAMStage{stage}",
        action_model=action,
        future_extractor=fe,
        use_mot=True,
        qwenvl=dict(
            base_vlm=assets["qwen"],
            vl_hidden_dim=1024,
            attn_implementation=p.get("backbone", {}).get("attention", "sdpa"),
        ),
    )
    framework.update(
        {
            k: p["inference"][k]
            for k in ("qwen_dino_parallel", "cuda_graph", "compile_action", "compact_action_kv")
        }
    )
    d = dict(
        dataset_py="future_extractor",
        include_state=True,
        state_input="action",
        data_root_dir=data["root"],
        data_mix=data["mixture"],
        action_type="delta_qpos",
        action_mode="abs",
        sequential_step_sampling=False,
        per_device_batch_size=data["batch_size"],
        balance_dataset_weights=True,
        balance_trajectory_weights=True,
        iterate_all_data=True,
        num_workers=data["workers"],
        persistent_workers=True,
        prefetch_factor=2,
        obs_image_size=data["image_size"],
        future_image_size=video["image_size"],
        video_backend="pyav",
        camera_mode="head" if stage == 1 else "two",
        action_horizon=action["action_horizon"],
        future_action_horizon=data["teacher_horizon"],
        feature_cache_dir=data["cache"][f"stage{stage}"],
        feature_cache_kind=f"stage{stage}",
        future_camera_key=None,
    )
    if stage == 2:
        v, w = p["vision"], p["world_expert"]
        action.update(
            dino_feat_layers=v["feature_layers"],
            dino_num_queries=v["resampler_queries"],
            dino_qformer_num_layers=v["resampler_layers"],
            dino_qformer_num_heads=v["resampler_heads"],
            dino_qformer_dropout=v["resampler_dropout"],
            dino_num_learnable_tokens=v["action_registers"],
        )
        framework["qwenvl"]["keep_first_n_layers"] = p["backbone"]["keep_first_n_layers"]
        framework.update(
            mot_num_fe_queries=w["predictive_queries"],
            mot_num_video_queries=w["world_queries"],
            WE_cur_attn_mask=["Q" if x == "L" else x for x in w["current_attention"]],
            AE_attn_mask=w["action_attention"],
        )
        d.update(
            use_aug_reki=True,
            reki_aug=dict(
                data["augmentation"], pin_overhead_camera=False, shuffle_cameras=False, state_dropout_prob=0.0
            ),
        )
    training = dict(p["training"])
    for group in (training["learning_rate"], training["scheduler_specific_kwargs"]["min_lr"]):
        for old, new in [("backbone", "qwen_vl_interface"), ("experts", "action_model")]:
            if old in group:
                group[new] = group.pop(old)
    training.update(
        max_train_steps=40000,
        num_warmup_steps=0,
        save_interval=2000,
        eval_interval=10**9,
        is_resume=False,
        freeze_modules="",
        loss_scale={"vla": 1.0},
    )
    run = p["run"]
    cfg = OmegaConf.create(
        dict(
            framework=framework,
            datasets={"vla_data": d},
            trainer=training,
            run_id=run["name"],
            run_root_dir=run["output_root"],
            seed=p["seed"],
            is_debug=False,
            version_id="0.21",
            wandb_project=run["wandb_project"],
            wandb_entity=run["wandb_entity"],
            output_dir=str(Path(run["output_root"]) / run["name"]),
        )
    )
    from .compat import apply_config_compat

    apply_config_compat(cfg)
    validate_legacy_architecture(cfg)
    return cfg


def validate_legacy_architecture(cfg):
    """Reject unsupported experiments before any weight is constructed or loaded."""
    f, a, fe = cfg.framework, cfg.framework.action_model, cfg.framework.future_extractor
    for key in (
        "use_mot_v2",
        "use_mot_v3",
        "qwen_lora",
        "cosine_distillation",
        "WE_context_cross",
        "use_context_query",
        "per_view_dino_adapter",
        "single_stage_baseline",
    ):
        if f.get(key, False):
            raise ValueError(f"Unsupported experimental checkpoint option: {key}")
    for key in (
        "cosmos_output_feature",
        "train_cosmos",
        "temporal_sample",
        "temporal_avg",
        "align_future_only",
        "video_h_layer_all_features",
    ):
        if fe.get(key, False):
            raise ValueError(f"Unsupported teacher recipe: {key}")
    if a.get("adaln_state", False) or a.get("state_drop", 0):
        raise ValueError("LeanWAM uses proprioceptive tokens without state attention dropout")
    if not fe.get("video_h_as_action_cond", False):
        raise ValueError("LeanWAM requires world tokens")
    stage = 1 if str(f.name).endswith("Stage1") else 2
    names = (
        ("action", "video", "semantic", "geometric")
        if stage == 1
        else ("action", "distill_fe", "distill_video")
    )
    if any(float(fe.loss_weights.get(k, 0)) <= 0 for k in names):
        raise ValueError("All LeanWAM losses must have positive weights")
    if stage == 2:
        if not f.get("use_mot", False) or not a.get("use_dino", False):
            raise ValueError("Stage 2 requires MoT and DINOv3")
        if list(f.WE_cur_attn_mask) != ["Q", "C", "F"] or list(f.AE_attn_mask) != ["C", "A"]:
            raise ValueError("Expected paper attention pattern L/C/F for WE and C/A for AE")
