"""Teacher cache identity and conservative disk-space planning."""

import hashlib
import json
import shutil
from pathlib import Path

from .spec import (
    EXTRACTOR_VERSION,
    FE_DINO_LAYER,
    FE_DINO_NORM_EPS,
    VGGT_LAYER,
    COSMOS_TARGET_NORM_EPS,
    DISTILL_TARGET_NORM_EPS,
    image_size_wh,
    normalize_distillation_target,
    teacher_temporal_mode,
)

VAE_CACHE_NAMES = ("cosmos_latent", "wan_features")
CACHE_KINDS = (
    "alignment",
    "semantic",
    "geometric",
    "vae",
    *VAE_CACHE_NAMES,
    "stage1",
    "future_z",
    "cosmos_future",
    "stage2",
)
COSMOS_WEIGHTS = "base/post-trained/81edfebe-bd6a-4039-8c1d-737df1a790bf_ema_bf16.pt"


def sample_noise_seed(dataset_id, row, seed=42):
    """Stable across Python processes, batch sizes, rank counts, and cache resumes."""
    key = f"{int(seed)}:{dataset_id}:{int(row)}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2**63)


def cache_components(kind, cosmos_output_feature=False):
    if kind not in CACHE_KINDS:
        raise ValueError(f"Unknown cache kind: {kind}")
    if kind == "alignment":
        return ("semantic", "geometric")
    if kind == "vae":
        return VAE_CACHE_NAMES
    if kind == "stage1":
        return (*cache_components("alignment", cosmos_output_feature), *VAE_CACHE_NAMES)
    if kind == "stage2":
        return ("future_z", "cosmos_future")
    return (kind,)


def training_cache_components(framework, kind):
    return cache_components(kind)


def feature_shapes(
    kind, image_size=224, memory_grid_size=8, *, video_h_as_action_cond=False, cosmos_output_feature=False
):
    width, height = image_size_wh(image_size)
    gh, gw = (
        (memory_grid_size, memory_grid_size)
        if isinstance(memory_grid_size, int)
        else tuple(map(int, memory_grid_size))
    )
    if min(gh, gw) <= 0:
        raise ValueError("memory_grid_size must contain positive dimensions")
    shapes = {
        "future_z": (32, 32),
        "cosmos_future": ((height // 16) * (width // 16), 2048),
        "semantic": (2, height // 16, width // 16, 1024),
        "geometric": (2, height // 16, width // 16, 1024),
        "cosmos_latent": (16, 2, height // 8, width // 8),
        "wan_features": (384, 2, gh, gw),
    }
    if video_h_as_action_cond:
        shapes["cosmos_future"] = (32, 1024)
    return {name: shapes[name] for name in cache_components(kind, cosmos_output_feature)}


def checkpoint_files(root):
    root = Path(root)
    paths = [root / "config.json", root / "preprocessor_config.json"]
    weights = sorted(root.glob("*.safetensors")) or sorted(root.glob("pytorch_model*.bin"))
    if not weights:
        raise FileNotFoundError(f"No checkpoint weights in {root}")
    return paths + weights


def fingerprint(paths, settings):
    files = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    return hashlib.sha256(
        json.dumps({"files": files, "settings": settings}, sort_keys=True).encode()
    ).hexdigest()


def teacher_identity(cfg, kind):
    if kind == "semantic":
        paths = checkpoint_files(cfg.dino_checkpoint)
        settings = {
            "encoder": "dinov3_l16",
            "hidden_state_index": FE_DINO_LAYER,
            "norm": "layer_norm_no_affine",
            "norm_eps": FE_DINO_NORM_EPS,
            "tokens": "patch_only",
            "temporal": teacher_temporal_mode(cfg),
        }
    elif kind == "geometric":
        paths = [Path(cfg.vggt_checkpoint)]
        settings = {
            "encoder": "vggt_omega",
            "geometry_layer": VGGT_LAYER,
            "channels": "global",
            "temporal": teacher_temporal_mode(cfg),
        }
    elif kind in ("alignment", "vae", "stage1", "stage2"):
        return {
            name: teacher_identity(cfg, name)
            for name in cache_components(kind, cfg.get("cosmos_output_feature", False))
        }
    elif kind in VAE_CACHE_NAMES:
        paths = [Path(cfg.cosmos_checkpoint) / "tokenizer.pth"]
        settings = {
            "encoder": "wan21_cosmos_tokenizer",
            "feature_version": 1,
            "input": "rgb_minus_one_to_one",
            "dtype": "bfloat16",
            "temporal_slots": 2,
        }
        if kind == "cosmos_latent":
            settings.update(output="scaled_posterior_mean", noise="none")
        else:
            grid = cfg.qformer.get("memory_grid_size", 8)
            grid = [grid, grid] if isinstance(grid, int) else list(grid)
            settings.update(
                output="encoder_head_input",
                channels=384,
                pooling="adaptive_avg_pool2d_per_slot",
                memory_grid_size=grid,
                projection="none",
            )
    elif kind == "cosmos_future":
        paths = [Path(cfg.cosmos_checkpoint) / COSMOS_WEIGHTS]
        settings = {
            "future_z_teacher": teacher_identity(cfg, "future_z"),
            "conditioning": "cached_fp16_z_trained_projection",
            "layer": int(cfg.get("cosmos_layer_id", 17)),
            "noise_level": float(cfg.get("noise_level", 0.75)),
            "noise_seed": int(cfg.get("cache_noise_seed", 42)),
            "noise": "sha256_dataset_row_cpu_fp32_randn_v1",
            "tokens": "future_slot_only_row_major",
            "norm": "per_token_layer_norm_no_affine_fp32",
            "norm_eps": COSMOS_TARGET_NORM_EPS,
        }
        if cfg.get("video_h_as_action_cond", False):
            del settings["norm"], settings["norm_eps"]
            settings.update(
                output="stage1_video_action_qformer_v1",
                num_queries=32,
                hidden_size=1024,
                input_norm="none",
                cross_attention_memory_norm="per_block_learned_layer_norm",
                output_norm="learned_layer_norm",
            )
            if cfg.get("video_h_layer_all_features", False):
                settings["tokens"] = "current_and_future_slots_row_major"
            if normalize_distillation_target(cfg, kind):
                settings.update(
                    distillation_norm="per_token_layer_norm_no_affine_fp32",
                    distillation_norm_eps=DISTILL_TARGET_NORM_EPS,
                )
    elif kind == "future_z":
        if not cfg.get("stage1_checkpoint"):
            raise ValueError("future_z cache requires framework.future_extractor.stage1_checkpoint")
        paths = [
            Path(cfg.stage1_checkpoint),
            Path(cfg.cosmos_checkpoint) / "tokenizer.pth",
        ] + checkpoint_files(cfg.dino_checkpoint)
        qformer = dict(cfg.qformer)
        grid = qformer.get("memory_grid_size", 8)
        if not isinstance(grid, int):
            grid = list(grid)
        qformer["memory_grid_size"] = grid
        settings = {
            "qformer": qformer,
            "extractor_version": EXTRACTOR_VERSION,
            "dino_hidden_state_index": FE_DINO_LAYER,
            "dino_norm": "layer_norm_no_affine",
            "dino_norm_eps": FE_DINO_NORM_EPS,
            "memory_order": "dino_then_wan",
            "grid": grid,
            "image_size_wh": image_size_wh(cfg.get("image_size", 224)),
            "time_ids": [0, 1, 2, 3, 4, 0, 5],
        }
    else:
        raise ValueError(f"Unknown teacher: {kind}")
    return fingerprint(paths, settings)


def storage_plan(
    rows,
    kind,
    output,
    existing_bytes=0,
    image_size=224,
    reclaimed_bytes=0,
    memory_grid_size=8,
    video_h_as_action_cond=False,
    components=None,
    cosmos_output_feature=False,
):
    import math

    output = Path(output).resolve()
    parent = output
    while not parent.exists():
        parent = parent.parent
    usage = shutil.disk_usage(parent)
    # float16 arrays plus completion bitmap; add 1% for headers/metadata/filesystem.
    shapes = feature_shapes(
        kind,
        image_size,
        memory_grid_size,
        video_h_as_action_cond=video_h_as_action_cond,
        cosmos_output_feature=cosmos_output_feature,
    )
    if components is not None:
        shapes = {name: shapes[name] for name in components}
    per_row = sum(math.prod(shape) * 2 + 1 for shape in shapes.values())
    required = math.ceil(rows * per_row * 1.01)
    additional = max(0, required - existing_bytes)
    remaining = usage.free + reclaimed_bytes - additional
    return {
        "rows": rows,
        "bytes_per_row": per_row,
        "estimated_bytes": required,
        "existing_allocated_bytes": existing_bytes,
        "additional_bytes": additional,
        "rebuild_reclaimed_bytes": reclaimed_bytes,
        "disk_total_bytes": usage.total,
        "disk_free_bytes": usage.free,
        "remaining_bytes": remaining,
        "remaining_fraction": remaining / usage.total,
    }
