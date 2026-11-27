"""LIBERO loaders with unchanged LeRobot packing and teacher-cache alignment."""

from pathlib import Path
import torch.distributed as dist
from torch.utils.data import DataLoader
from .mixture import get_vla_dataset, collate_fn
from .clips import FutureDataset, resolve_teacher_horizon


def build_dataloader(cfg, dataset_py="future_extractor"):
    from leanwam.models.cache import training_cache_components, teacher_identity
    from leanwam.models.spec import normalize_distillation_target

    data, fe = cfg.datasets.vla_data, cfg.framework.future_extractor
    data.action_horizon = int(cfg.framework.action_model.action_horizon)
    stage2 = str(cfg.framework.name).endswith("Stage2")
    mixture = get_vla_dataset(
        data, balance_dataset_weights=True, balance_trajectory_weights=True, iterate_all_data=True
    )
    names = training_cache_components(cfg.framework, data.feature_cache_kind)
    if stage2:
        resolve_teacher_horizon(
            cfg, mixture.datasets, cache_roots=(data.get("feature_cache_dir"),), cache_names=names
        )
    data.feature_cache_video_h_as_action_cond = True
    data.feature_cache_cosmos_output_feature = False
    data.feature_cache_target_norms = {"cosmos_future": normalize_distillation_target(fe, "cosmos_future")}
    grid = fe.qformer.memory_grid_size
    data.feature_cache_memory_grid_size = int(grid) if isinstance(grid, int) else list(map(int, grid))
    if data.get("feature_cache_dir"):
        data.feature_cache_teacher_ids = {name: teacher_identity(fe, name) for name in names}
    dataset = FutureDataset(
        mixture,
        data,
        stage2_training=stage2,
        cache_names=names,
        required_targets=("future_z", "cosmos_future") if stage2 else None,
    )
    workers = int(data.num_workers)
    kwargs = dict(
        batch_size=data.per_device_batch_size,
        collate_fn=collate_fn,
        num_workers=workers,
        pin_memory=True,
        shuffle=True,
        drop_last=True,
    )
    if workers:
        kwargs.update(persistent_workers=True, prefetch_factor=2)
    loader = DataLoader(dataset, **kwargs)
    if not dist.is_initialized() or dist.get_rank() == 0:
        dataset.save_dataset_statistics(Path(cfg.output_dir) / "dataset_statistics.json")
    return loader
