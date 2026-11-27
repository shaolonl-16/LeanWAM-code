"""Deterministic five-frame clips and optional teacher caches over LeRobot."""

import hashlib
import json
import logging
from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
from torch.utils.data import Dataset
from leanwam.models.spec import image_size_wh


def future_offsets(horizon):
    if horizon <= 0 or horizon % 4:
        raise ValueError("Future Extractor action_horizon must be a positive multiple of four")
    return np.arange(5, dtype=np.int64) * (horizon // 4)


def dataset_cache_id(dataset):
    return hashlib.sha256(str(dataset.dataset_path.resolve()).encode()).hexdigest()[:20]


def resolve_teacher_horizon(cfg, datasets, *, cache_roots=(), cache_names=()):
    """Resolve Stage 2's teacher clip span independently of the policy action chunk.

    An integer future_action_horizon is an explicit override. The legacy YAML
    interpolation (or null) selects automatically: selected cache manifests,
    then the Stage 1 checkpoint's saved config, then the policy horizon when
    no teacher source was supplied. Never load checkpoint tensors here.
    """
    data = cfg.datasets.vla_data
    raw = getattr(data, "_cfg", data)
    horizon = data.get("future_action_horizon")
    automatic = horizon is None or OmegaConf.is_interpolation(raw, "future_action_horizon")
    source = "explicit datasets.vla_data.future_action_horizon"
    if automatic:
        cached = {}
        for root in cache_roots:
            if not root:
                continue
            for dataset in datasets:
                for name in cache_names:
                    path = Path(root) / dataset_cache_id(dataset) / f"{name}.manifest.json"
                    if path.is_file():
                        value = int(json.loads(path.read_text())["data"]["horizon"])
                        cached[str(path)] = value
        if len(set(cached.values())) > 1:
            raise ValueError(f"Teacher caches have inconsistent future horizons: {cached}")
        if cached:
            horizon = next(iter(cached.values()))
            source = "teacher cache manifests"
        else:
            checkpoint = cfg.framework.future_extractor.get("stage1_checkpoint")
            if checkpoint:
                parent = Path(checkpoint).expanduser().parent
                folders = [parent]
                if parent.name in {"checkpoints", "final_model"}:
                    folders.append(parent.parent)
                horizon = None
                for folder in folders:
                    for name in ("config.yaml", "config.full.yaml"):
                        path = folder / name
                        if not path.is_file():
                            continue
                        saved = OmegaConf.load(path)
                        horizon = OmegaConf.select(saved, "datasets.vla_data.future_action_horizon")
                        if horizon is None:
                            horizon = OmegaConf.select(saved, "framework.action_model.action_horizon")
                        if horizon is not None:
                            source = str(path)
                            break
                    if horizon is not None:
                        break
                if horizon is None:
                    raise ValueError(
                        "Cannot infer the teacher future horizon from cache manifests or Stage 1 config; set datasets.vla_data.future_action_horizon explicitly (e.g. 32)."
                    )
            else:
                horizon = cfg.framework.action_model.action_horizon
                source = "policy horizon (no saved teacher metadata)"
    horizon = int(horizon)
    future_offsets(horizon)
    data.future_action_horizon = horizon
    logging.getLogger(__name__).info(
        "FE horizons: policy action=%s, teacher future=%s (%s)", data.get("action_horizon"), horizon, source
    )
    return horizon


def cache_signature(dataset, cfg):
    steps = np.asarray(dataset.all_steps, dtype=np.int64)
    width, height = image_size_wh(cfg.get("future_image_size", 224))
    return {
        "version": 2,
        "dataset": str(dataset.dataset_path.resolve()),
        "steps_sha256": hashlib.sha256(steps.tobytes()).hexdigest(),
        "rows": len(steps),
        "horizon": int(cfg.future_action_horizon),
        "camera": cfg.get("future_camera_key") or dataset.modality_keys["video"][0],
        "image_size": width if width == height else [width, height],
        "crop": "none",
        "resize": "rgb_pil_bicubic",
        "offsets": future_offsets(int(cfg.future_action_horizon)).tolist(),
        "tail": "clamp_last_frame",
        "temporal": "linear_align_corners_false",
    }


def future_video_sample(dataset, cfg, trajectory, step):
    """Decode only the deterministic head clip, shared by training and cache generation."""
    offsets = future_offsets(int(cfg.future_action_horizon))
    key = cfg.get("future_camera_key") or dataset.modality_keys["video"][0]
    if hasattr(dataset, "get_trajectory_data") and (
        getattr(dataset, "curr_traj_id", None) != trajectory
        or getattr(dataset, "curr_traj_data", None) is None
    ):
        dataset.curr_traj_data = dataset.get_trajectory_data(trajectory)
        dataset.curr_traj_id = trajectory
    frames = dataset.get_video(trajectory, key, step, delta_indices=offsets)
    size = image_size_wh(cfg.get("future_image_size", 224))
    frames = [
        np.asarray(Image.fromarray(frame).convert("RGB").resize(size, Image.Resampling.BICUBIC))
        for frame in frames
    ]
    fps = dataset.metadata.modalities.video[key.removeprefix("video.")].fps
    return {
        "future_video": np.stack(frames).transpose(3, 0, 1, 2).copy(),
        "future_fps": float(fps) / int(offsets[1]),
        "future_camera_key": key,
    }


class FutureDataset(Dataset):

    def __init__(
        self,
        mixture,
        cfg,
        *,
        stage2_training=False,
        cache_names=None,
        required_targets=None,
    ):
        self.mixture, self.cfg = (mixture, cfg)
        self.required_targets = (
            tuple(required_targets) if required_targets is not None else ("future_z", "cosmos_future")
        )
        self.observation_augmentation = None
        if stage2_training and cfg.get("use_aug_reki", False):
            from leanwam.data.augmentation import ObservationAugmentation
            from leanwam.models.augmentation_config import AugmentationConfig

            self.observation_augmentation = ObservationAugmentation(AugmentationConfig.from_data_config(cfg))
        self._arrays = {}
        if not mixture.iterate_all_data:
            raise ValueError("Future Extractor requires iterate_all_data=true")
        self.offsets = future_offsets(int(cfg.future_action_horizon))
        self.cache_root = Path(cfg.feature_cache_dir) if cfg.get("feature_cache_dir") else None
        self.cache_kind = str(cfg.get("feature_cache_kind", "alignment"))
        from leanwam.models.cache import cache_components, feature_shapes

        output_feature = bool(cfg.get("feature_cache_cosmos_output_feature", False))
        self.cache_names = (
            cache_components(self.cache_kind, output_feature) if cache_names is None else tuple(cache_names)
        )
        self.image_size = image_size_wh(cfg.get("future_image_size", 224))
        self.cache_shapes = feature_shapes(
            self.cache_kind,
            self.image_size,
            cfg.get("feature_cache_memory_grid_size", 8),
            video_h_as_action_cond=bool(cfg.get("feature_cache_video_h_as_action_cond", False)),
            cosmos_output_feature=output_feature,
        )
        if self.cache_root:
            for dataset in mixture.datasets:
                folder = self.cache_root / dataset_cache_id(dataset)
                for name in self.cache_names:
                    path = folder / f"{name}.manifest.json"
                    if not path.exists():
                        raise ValueError(
                            f"Missing per-teacher manifest {path}; run cache_features.py to create/migrate it"
                        )
                    metadata = json.loads(path.read_text())
                    if metadata["data"] != cache_signature(dataset, cfg) or metadata["kind"] != name:
                        raise ValueError(f"Teacher cache/data mismatch: {path}")
                    if not metadata.get("complete"):
                        raise ValueError(f"Incomplete teacher cache: {path}; resume generation first")
                    expected = cfg.get("feature_cache_teacher_ids", {}).get(name)
                    if expected and metadata["teacher_id"] != expected:
                        raise ValueError(f"Teacher checkpoint/config mismatch: {path}")

    def __len__(self):
        return len(self.mixture)

    def set_epoch(self, epoch):
        self.mixture.set_epoch(epoch)

    def save_dataset_statistics(self, *args, **kwargs):
        return self.mixture.save_dataset_statistics(*args, **kwargs)

    def __getitem__(self, index):
        ds_index = int(np.searchsorted(self.mixture._dataset_end_indices, index, side="right"))
        start = 0 if ds_index == 0 else int(self.mixture._dataset_end_indices[ds_index - 1])
        row = index - start
        dataset = self.mixture.datasets[ds_index]
        trajectory, step = dataset.all_steps[row]
        raw = dataset.get_step_data(trajectory, step)
        transformed = dataset.transforms(raw)
        sample = dataset._pack_sample(transformed)
        views = dataset.modality_keys["video"]
        if self.cfg.get("camera_mode", "head") == "head":
            views = views[:1]
        sample["image"] = [Image.fromarray(transformed[key][0]).convert("RGB") for key in views]
        if self.observation_augmentation is not None:
            sample["image"], sample["camera_indices"], sample["state_dropout"] = (
                self.observation_augmentation(sample["image"], views)
            )
        cache_id = dataset_cache_id(dataset)
        sample["cache_dataset_id"], sample["cache_row"] = (cache_id, row)
        if self.cache_root:
            for name in self.cache_names:
                key = (cache_id, name)
                if key not in self._arrays:
                    path = self.cache_root / cache_id / f"{name}.npy"
                    array = np.load(path, mmap_mode="r")
                    if (
                        array.shape != (len(dataset.all_steps), *self.cache_shapes[name])
                        or array.dtype != np.float16
                    ):
                        raise ValueError(f"Invalid teacher cache shape/dtype: {path}")
                    self._arrays[key] = array
                sample[name] = np.array(self._arrays[key][row], copy=True)
                if name == "cosmos_future":
                    sample[f"{name}_normalized"] = bool(
                        self.cfg.get("feature_cache_target_norms", {}).get(name, False)
                    )
        if all((name in sample for name in self.required_targets)):
            return sample
        sample.update(future_video_sample(dataset, self.cfg, trajectory, step))
        return sample
