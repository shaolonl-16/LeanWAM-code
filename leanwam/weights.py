"""Strict loading of the original Stage 1 and Stage 2 checkpoints."""

from pathlib import Path
import json
import torch
from omegaconf import OmegaConf
from .compat import read_mode_config
from .config import require, validate_legacy_architecture, policy_seed


def load_policy_model(public, checkpoint=None, device="cuda"):
    require(public, "assets.qwen", "assets.dino")
    checkpoint = Path(checkpoint or public.assets.stage2_checkpoint or "")
    if not checkpoint.is_file():
        raise ValueError("Set assets.stage2_checkpoint or pass --checkpoint to an existing .pt file")
    saved, statistics = read_mode_config(str(checkpoint))
    cfg = OmegaConf.create(saved)
    if not str(cfg.framework.name).endswith("Stage2"):
        raise ValueError("Inference requires a Stage 2 checkpoint")
    cfg.framework.name = "LeanWAMStage2"
    cfg.framework.qwenvl.base_vlm = str(public.assets.qwen)
    cfg.framework.action_model.dino_model_path = str(public.assets.dino)
    # Saved machine paths are never used to locate inference dependencies.
    for key in ("cosmos_source_root", "vggt_source_root"):
        cfg.framework.future_extractor.pop(key, None)
    for key in ("cosmos_checkpoint", "vggt_checkpoint", "stage1_checkpoint", "dino_checkpoint"):
        cfg.framework.future_extractor[key] = None
    cfg.datasets.vla_data.data_root_dir = None
    cfg.datasets.vla_data.feature_cache_dir = None
    cfg.framework.qwenvl.attn_implementation = "sdpa"
    cfg.trainer.pretrained_checkpoint = None
    for key in ("qwen_dino_parallel", "cuda_graph", "compile_action", "compact_action_kv"):
        cfg.framework[key] = bool(public.inference[key]) if public.inference.backend == "pytorch" else False
    validate_legacy_architecture(cfg)
    seed = policy_seed(public)
    if seed is not None:
        torch.manual_seed(seed)
    from .models.base import build_framework

    model = build_framework(cfg)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    expected = model.state_dict()
    missing, unexpected = sorted(expected.keys() - state.keys()), sorted(state.keys() - expected.keys())
    shapes = {
        key: [list(expected[key].shape), list(state[key].shape)]
        for key in expected.keys() & state.keys()
        if expected[key].shape != state[key].shape
    }
    report = dict(
        strict=True,
        tensor_keys=len(state),
        missing_keys=missing,
        unexpected_keys=unexpected,
        shape_mismatches=shapes,
    )
    if missing or unexpected or shapes:
        raise RuntimeError("Checkpoint validation failed: " + json.dumps(report))
    model.load_state_dict(state, strict=True)
    del state
    model.norm_stats = statistics
    model.prepare_for_inference(use_bf16=True)
    model.to(device).eval().requires_grad_(False)
    model.checkpoint_validation = report
    return model
