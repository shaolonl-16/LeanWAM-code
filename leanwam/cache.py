"""Estimate or precompute frozen features. Run from the repository root."""

import fcntl
import json
import os
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from leanwam.data.clips import (
    FutureDataset,
    cache_signature,
    dataset_cache_id,
    future_video_sample,
    resolve_teacher_horizon,
)
from leanwam.data.mixture import get_vla_dataset, collate_fn
from leanwam.models.cache import (
    cache_components,
    feature_shapes,
    storage_plan,
    teacher_identity,
    sample_noise_seed,
    VAE_CACHE_NAMES,
    training_cache_components,
)
from leanwam.models.spec import (
    image_size_wh,
    normalize_distillation_target,
    teacher_temporal_mode,
    active_losses,
    mot_variant,
)
from leanwam.models.core import teacher_target_layer_norm


def distributed_context(device_arg, sync_timeout_seconds=3600):
    """Bind each process to its GPU and use a CPU group for control synchronization.

    Cache workers perform independent teacher inference and only exchange small
    control messages/barriers. Gloo avoids tying those barriers to CUDA/NCCL and
    the configurable timeout tolerates legitimate rank skew on long cache passes.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    requested = torch.device(device_arg)
    if world_size > 1:
        if requested.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("torchrun requested CUDA caching, but CUDA is unavailable")
            if local_rank >= torch.cuda.device_count():
                raise RuntimeError(
                    f"LOCAL_RANK={local_rank} but only {torch.cuda.device_count()} CUDA devices are visible"
                )
            device = torch.device("cuda", local_rank)
            torch.cuda.set_device(device)
            backend = "gloo"
        elif requested.type == "cpu":
            device, backend = requested, "gloo"
        else:
            raise ValueError("Distributed feature caching supports only CUDA or CPU devices")
        if not dist.is_initialized():
            dist.init_process_group(
                backend=backend,
                init_method="env://",
                timeout=timedelta(seconds=sync_timeout_seconds),
            )
        return dist.get_rank(), dist.get_world_size(), device
    if requested.type == "cuda" and requested.index is not None:
        torch.cuda.set_device(requested)
    return 0, 1, requested


def shard_indices(indices, rank, world_size):
    """Give each rank one balanced contiguous slice, without padding or duplication."""
    start = len(indices) * rank // world_size
    end = len(indices) * (rank + 1) // world_size
    return indices[start:end]


def cache_passes(names):
    """Generate both VAE outputs in one pass; keep other teachers independent."""
    groups = []
    for name in names:
        if name in VAE_CACHE_NAMES:
            if not any(group[0] in VAE_CACHE_NAMES for group in groups):
                groups.append(tuple(key for key in VAE_CACHE_NAMES if key in names))
        else:
            groups.append((name,))
    return groups


def barrier(world_size):
    if world_size > 1:
        dist.barrier()


def create_cache_files(mixture, data_cfg, shapes, output, kind, identity):
    """Rank-zero-only creation prevents concurrent NumPy header writes."""
    if len(shapes) != 1:
        raise ValueError("Create one teacher cache at a time")
    name = next(iter(shapes))
    for single in mixture.datasets:
        cache_id = dataset_cache_id(single)
        folder = output / cache_id
        folder.mkdir(parents=True, exist_ok=True)
        meta = {
            "data": cache_signature(single, data_cfg),
            "kind": kind,
            "teacher_id": identity,
            "dtype": "float16",
            "complete": False,
        }
        manifest = folder / f"{name}.manifest.json"
        if manifest.exists():
            old_meta = json.loads(manifest.read_text())
            if {**old_meta, "complete": False} != meta:
                raise ValueError(f"Existing cache belongs to different data or teacher: {folder}")
        else:
            manifest.write_text(json.dumps(meta, indent=2))
        rows = len(single.all_steps)
        for name, shape in shapes.items():
            path = folder / f"{name}.npy"
            if not path.exists():
                array = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(rows, *shape))
                array.flush()
        path = folder / f"{name}.complete.npy"
        if not path.exists():
            complete = np.lib.format.open_memmap(path, mode="w+", dtype=np.bool_, shape=(rows,))
            complete[:] = False
            complete.flush()


def open_cache_files(mixture, data_cfg, shapes, output, kind, identity):
    name = next(iter(shapes))
    arrays, complete, metadata, missing = {}, {}, {}, []
    offset = 0
    for single in mixture.datasets:
        cache_id = dataset_cache_id(single)
        folder = output / cache_id
        meta = {
            "data": cache_signature(single, data_cfg),
            "kind": kind,
            "teacher_id": identity,
            "dtype": "float16",
            "complete": False,
        }
        manifest = folder / f"{name}.manifest.json"
        old_meta = json.loads(manifest.read_text())
        if {**old_meta, "complete": False} != meta:
            raise ValueError(f"Existing cache belongs to different data or teacher: {folder}")
        metadata[cache_id] = (manifest, meta)
        rows = len(single.all_steps)
        for name, shape in shapes.items():
            array = np.load(folder / f"{name}.npy", mmap_mode="r")
            expected = (rows, *shape)
            if array.dtype != np.float16 or array.shape != expected:
                raise ValueError(
                    f"Invalid cache array {folder / f'{name}.npy'}: {array.shape}, {array.dtype}"
                )
            arrays[cache_id, name] = array
        done = np.load(folder / f"{name}.complete.npy", mmap_mode="r")
        if done.dtype != np.bool_ or done.shape != (rows,):
            raise ValueError(f"Invalid completion bitmap: {folder / f'{name}.complete.npy'}")
        complete[cache_id] = done
        missing.extend((np.flatnonzero(~done) + offset).tolist())
        offset += rows
    return arrays, complete, metadata, missing


def open_complete_source(mixture, data_cfg, teacher_cfg, root, name):
    """Validate data, weights, grid and every completion bit before reusing inputs."""
    shapes = feature_shapes(
        name,
        teacher_cfg.get("image_size", 224),
        teacher_cfg.qformer.get("memory_grid_size", 8),
        video_h_as_action_cond=bool(teacher_cfg.get("video_h_as_action_cond", False)),
    )
    arrays, _, _, missing = open_cache_files(
        mixture, data_cfg, shapes, root, name, teacher_identity(teacher_cfg, name)
    )
    if missing:
        raise ValueError(f"Source {name} cache is incomplete at {root}; finish --kind {name} first")
    return arrays


class CachedTeacherInputs(Dataset):
    """Read cache rows directly; skip RGB/action decoding when all inputs are cached."""

    def __init__(self, dataset, arrays, needs_video):
        self.dataset, self.arrays, self.needs_video = dataset, arrays, needs_video
        self.ends = np.cumsum([len(single.all_steps) for single in dataset.mixture.datasets])
        self.ids = [dataset_cache_id(single) for single in dataset.mixture.datasets]

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        ds_index = int(np.searchsorted(self.ends, index, side="right"))
        start = 0 if ds_index == 0 else int(self.ends[ds_index - 1])
        row = int(index - start)
        sample = dict(cache_dataset_id=self.ids[ds_index], cache_row=row)
        if self.needs_video:
            single = self.dataset.mixture.datasets[ds_index]
            trajectory, step = single.all_steps[row]
            sample.update(future_video_sample(single, self.dataset.cfg, trajectory, step))
        for (cache_id, name), array in self.arrays.items():
            if cache_id == sample["cache_dataset_id"]:
                sample[name] = np.array(array[sample["cache_row"]], copy=True)
        return sample


def cached_batch(examples, name, device, dtype=torch.bfloat16):
    return torch.as_tensor(np.stack([sample[name] for sample in examples]), device=device, dtype=dtype)


def pwrite_all(file_descriptor, payload, offset):
    """Write an entire row even if the OS returns a short pwrite."""
    view = memoryview(payload)
    written = 0
    while written < len(view):
        count = os.pwrite(file_descriptor, view[written:], offset + written)
        if count <= 0:
            raise OSError("pwrite made no progress")
        written += count


def write_feature_batch(examples, features, arrays, complete, metadata, shapes):
    """Commit rows with locked positional writes instead of shared mmap updates.

    Separate long-lived mmap objects can flush stale pages over another process's
    rows, even when the row indices differ. Exact pwrite offsets avoid that
    false sharing. Teacher inference remains fully parallel across GPUs.
    """
    if set(features) != set(shapes):
        raise ValueError(f"Teacher feature names {set(features)} do not match cache {set(shapes)}")
    grouped = {}
    for index, sample in enumerate(examples):
        grouped.setdefault(sample["cache_dataset_id"], []).append((index, sample))
    for key, entries in grouped.items():
        folder = metadata[key][0].parent
        lock_path = folder / ".write.lock"
        with lock_path.open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                for name, values in features.items():
                    array = arrays[key, name]
                    row_bytes = int(np.prod(array.shape[1:], dtype=np.int64)) * array.dtype.itemsize
                    descriptor = os.open(folder / f"{name}.npy", os.O_WRONLY)
                    try:
                        for index, sample in entries:
                            payload = np.ascontiguousarray(values[index], dtype=np.float16).tobytes()
                            if len(payload) != row_bytes:
                                raise ValueError(
                                    f"Invalid {name} row size: {len(payload)} bytes != {row_bytes}"
                                )
                            offset = array.offset + sample["cache_row"] * row_bytes
                            pwrite_all(descriptor, payload, offset)
                        os.fsync(descriptor)
                    finally:
                        os.close(descriptor)
                # Feature bytes are durable before their completion bits.
                bitmap = complete[key]
                name = next(iter(shapes))
                descriptor = os.open(folder / f"{name}.complete.npy", os.O_WRONLY)
                try:
                    for _, sample in entries:
                        pwrite_all(descriptor, b"\x01", bitmap.offset + sample["cache_row"])
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def prepare_teacher_cache(single, data_cfg, output, name, identity, *, rebuild=False):
    """Delete explicitly selected components; refuse unverified cache reuse."""
    folder = output / dataset_cache_id(single)
    if folder.is_symlink():
        raise ValueError(f"Refusing to modify a symlinked cache directory: {folder}")
    if rebuild:
        for suffix in ("npy", "complete.npy", "manifest.json"):
            path = folder / f"{name}.{suffix}"
            if path.exists():
                path.unlink()
                print(f"Deleted for rebuild: {path}")
        return
    manifest = folder / f"{name}.manifest.json"
    if manifest.exists() or not (folder / f"{name}.npy").exists():
        return
    raise ValueError(f"Cache {folder} has no verified manifest; regenerate it in a new output directory.")


def rank_zero_action(action, rank, world_size):
    """Propagate initialization errors so other torchrun ranks do not wait forever."""
    error = [None]
    if rank == 0:
        try:
            action()
        except Exception as exc:
            error[0] = f"{type(exc).__name__}: {exc}"
    if world_size > 1:
        dist.broadcast_object_list(error, src=0)
    if error[0]:
        raise RuntimeError(error[0])


def run(args, overrides, rank, world_size, device):
    if args.batch_size <= 0 or args.workers < 0:
        raise ValueError("batch-size must be positive and workers must be nonnegative")
    if not 0 <= args.min_free_fraction < 1:
        raise ValueError("min-free-fraction must be in [0,1)")
    if getattr(args, "sync_timeout_seconds", 3600) <= 0:
        raise ValueError("sync-timeout-seconds must be positive")
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(overrides))
    output_feature = bool(cfg.framework.future_extractor.get("cosmos_output_feature", False))
    names = cache_components(args.kind, output_feature)
    source_root = Path(args.stage1_cache) if getattr(args, "stage1_cache", None) else None
    if source_root is not None and not set(names) <= {"future_z", "cosmos_future"}:
        raise ValueError("--stage1-cache is for --kind stage2, future_z, or cosmos_future")
    if set(args.rebuild) - set(names):
        raise ValueError("--rebuild can only name teachers selected by --kind")
    if args.kind in ("stage1", "alignment") and cfg.framework.get("name") == "LeanWAMStage1":
        names = training_cache_components(cfg.framework, args.kind)
    elif args.kind == "stage2" and cfg.framework.get("name") == "LeanWAMStage2":
        enabled = active_losses(cfg.framework, stage=2)
        # Computing video targets needs z even when FE distillation is disabled.
        names = (
            ("future_z", "cosmos_future")
            if enabled["distill_video"]
            else (("future_z",) if enabled["distill_fe"] else ())
        )
    if not names:
        raise ValueError("No teacher caches are needed for the enabled losses")
    if set(args.rebuild) - set(names):
        raise ValueError("--rebuild selected a teacher disabled by the loss weights")
    variant = mot_variant(cfg.framework)
    data_cfg = cfg.datasets.vla_data
    data_cfg.feature_cache_dir = None
    if cfg.framework.get("action_model"):
        data_cfg.action_horizon = int(cfg.framework.action_model.action_horizon)
    teacher_cfg = cfg.framework.future_extractor
    if rank == 0 and set(names) & {"semantic", "geometric"}:
        temporal = teacher_temporal_mode(teacher_cfg)
        print(f"Alignment teacher time reduction: keep current frame + {temporal}")
    use_video = bool(teacher_cfg.get("video_h_as_action_cond", False))
    if "cosmos_future" in names and teacher_cfg.get("video_h_layer_all_features", False) and not use_video:
        raise ValueError("video_h_layer_all_features requires video_h_as_action_cond=true")
    if "cosmos_future" in names and variant is not None and not use_video:
        raise ValueError("MoT requires video_h_as_action_cond=true; MoT distills compressed w tokens")
    data_cfg.feature_cache_video_h_as_action_cond = use_video
    data_cfg.feature_cache_cosmos_output_feature = output_feature
    memory_grid = teacher_cfg.get("qformer", {}).get("memory_grid_size", 8)
    data_cfg.feature_cache_memory_grid_size = memory_grid
    image_size = image_size_wh(teacher_cfg.get("image_size", 224))
    if image_size_wh(data_cfg.get("future_image_size", 224)) != image_size:
        raise ValueError("future_image_size must match framework.future_extractor.image_size")
    mixture = get_vla_dataset(
        data_cfg,
        iterate_all_data=True,
        balance_dataset_weights=data_cfg.get("balance_dataset_weights", False),
        balance_trajectory_weights=data_cfg.get("balance_trajectory_weights", False),
    )
    if set(names) & {"future_z", "cosmos_future"}:
        resolve_teacher_horizon(
            cfg,
            mixture.datasets,
            cache_roots=(args.output, source_root),
            cache_names=tuple(dict.fromkeys((*names, *VAE_CACHE_NAMES))),
        )
    # Cache original teacher targets even when the Stage 2 YAML has use_aug=true.
    dataset = FutureDataset(mixture, data_cfg, stage2_training=False)
    output = Path(args.output)
    shapes = feature_shapes(
        args.kind,
        image_size,
        memory_grid,
        video_h_as_action_cond=use_video,
        cosmos_output_feature=output_feature,
    )
    shapes = {name: shapes[name] for name in names}
    identities = {name: teacher_identity(teacher_cfg, name) for name in names} if args.write else {}
    if args.write and set(names) & {"future_z", "cosmos_future"}:
        from leanwam.models.pretrained import stage1_weights, validate_video_teacher_mode

        state = stage1_weights(teacher_cfg.stage1_checkpoint)
        if "cosmos_future" in names:
            validate_video_teacher_mode(state, teacher_cfg)  # Validate before deleting old caches.
        del state
    existing_bytes, reclaimed_bytes = 0, 0
    for single in mixture.datasets:
        folder = output / dataset_cache_id(single)
        for name in names:
            if name in args.rebuild:
                # Account for the old arrays without deleting them during the space check.
                for suffix in ("npy", "complete.npy", "manifest.json"):
                    path = folder / f"{name}.{suffix}"
                    if path.exists() and not path.is_symlink():
                        reclaimed_bytes += path.stat().st_blocks * 512
                continue
            manifest = folder / f"{name}.manifest.json"
            if manifest.exists():
                meta = json.loads(manifest.read_text())
                if meta["data"] != cache_signature(single, data_cfg) or meta["kind"] != name:
                    raise ValueError(f"Cache/data mismatch: {manifest}; use --rebuild {name}")
                if args.write and meta["teacher_id"] != identities[name]:
                    raise ValueError(f"Cache/teacher mismatch: {manifest}; use --rebuild {name}")
                for suffix in ("npy", "complete.npy"):
                    path = folder / f"{name}.{suffix}"
                    if path.exists():
                        existing_bytes += path.stat().st_blocks * 512
    plan = storage_plan(
        len(dataset),
        args.kind,
        output,
        existing_bytes,
        image_size=image_size,
        reclaimed_bytes=reclaimed_bytes,
        memory_grid_size=memory_grid,
        video_h_as_action_cond=use_video,
        components=names,
        cosmos_output_feature=output_feature,
    )
    if rank == 0:
        print(json.dumps(plan, indent=2))
        if args.rebuild and not args.write:
            print(f"Dry run: --write will delete selected old caches first: {args.rebuild}")
    if not args.write:
        return
    if plan["remaining_fraction"] < args.min_free_fraction:
        raise RuntimeError("Cache would exceed the disk reserve; existing features were not deleted")
    sources = {}
    if source_root is not None:
        source_names = []
        if "future_z" in names:
            source_names.append("wan_features")
            if rank == 0:
                print(
                    "Reuse cached WAN features; run DINO for the five-frame future_z input. "
                    "semantic is temporally compressed and cannot replace those five frames."
                )
        if "cosmos_future" in names:
            source_names.append("cosmos_latent")
        for name in source_names:
            sources.update(open_complete_source(mixture, data_cfg, teacher_cfg, source_root, name))
        if rank == 0:
            print(f"Reusing Stage 1 inputs from {source_root}: {source_names}")
    if names == ("cosmos_future",):
        # Validate z before a requested rebuild can remove an existing video cache.
        open_complete_source(mixture, data_cfg, teacher_cfg, output, "future_z")

    # Delete all explicitly selected old arrays after preflight, before allocating replacements.
    def prepare():
        for single in mixture.datasets:
            for name in names:
                prepare_teacher_cache(
                    single,
                    data_cfg,
                    output,
                    name,
                    identities[name],
                    rebuild=name in args.rebuild,
                )

    rank_zero_action(prepare, rank, world_size)

    for group in cache_passes(names):
        caches = {}
        missing = set()
        for name in group:
            rank_zero_action(
                lambda: create_cache_files(
                    mixture, data_cfg, {name: shapes[name]}, output, name, identities[name]
                ),
                rank,
                world_size,
            )
            caches[name] = open_cache_files(
                mixture, data_cfg, {name: shapes[name]}, output, name, identities[name]
            )
            missing.update(caches[name][3])
        missing = sorted(missing)
        local_missing = shard_indices(missing, rank, world_size)
        label = "+".join(group)
        if rank == 0:
            print(f"{label}: {len(missing):,} missing rows, {world_size} ranks, batch/GPU={args.batch_size}")
        if local_missing:
            name = group[0]
            inputs = {}
            needs_video = True
            if name in VAE_CACHE_NAMES:
                from leanwam.models.pretrained import FrozenVAEFeatures

                teacher = FrozenVAEFeatures(teacher_cfg).to(device).eval()
            elif name == "future_z":
                from leanwam.models.pretrained import FutureExtractor

                inputs = {key: value for key, value in sources.items() if key[1] == "wan_features"}
                teacher = (
                    FutureExtractor(
                        teacher_cfg,
                        load_vae_encoder=not inputs,
                    )
                    .load_stage1(teacher_cfg.stage1_checkpoint)
                    .to(device)
                    .eval()
                )
            elif name == "cosmos_future":
                # The joint stage2 pass writes z first. A standalone Cosmos rebuild reuses it.
                inputs = {key: value for key, value in sources.items() if key[1] == "cosmos_latent"}
                needs_video = not inputs
                inputs.update(open_complete_source(mixture, data_cfg, teacher_cfg, output, "future_z"))
                from leanwam.models.pretrained import FrozenStage1Teacher

                teacher = FrozenStage1Teacher(teacher_cfg, cached_only=not needs_video).to(device).eval()
            else:
                from leanwam.models.teachers import AlignmentTeachers

                teacher = AlignmentTeachers(teacher_cfg, names=(name,)).to(device).eval()
            loader = DataLoader(
                Subset(CachedTeacherInputs(dataset, inputs, needs_video), local_missing),
                batch_size=args.batch_size,
                num_workers=args.workers,
                collate_fn=collate_fn,
                shuffle=False,
                pin_memory=device.type == "cuda",
                persistent_workers=args.workers > 0,
            )
            for examples in tqdm(loader, desc=f"Cache {label} rank {rank}", disable=rank != 0):
                video = (
                    cached_batch(examples, "future_video", device, torch.float32) / 255
                    if needs_video
                    else None
                )
                with torch.no_grad(), torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    if name == "future_z":
                        hidden = (
                            cached_batch(examples, "wan_features", device)
                            if "wan_features" in examples[0]
                            else None
                        )
                        features = {"future_z": teacher(video, hidden_features=hidden)}
                    elif name == "cosmos_future":
                        cached_z = cached_batch(examples, "future_z", device, torch.float32)
                        clean = cached_batch(examples, "cosmos_latent", device) if not needs_video else None
                        seeds = [
                            sample_noise_seed(
                                s["cache_dataset_id"], s["cache_row"], teacher_cfg.get("cache_noise_seed", 42)
                            )
                            for s in examples
                        ]
                        _, future = teacher(video, cached_z=cached_z, clean_latents=clean, noise_seeds=seeds)
                        if normalize_distillation_target(teacher_cfg, name):
                            future = teacher_target_layer_norm(future)
                        features = {"cosmos_future": future}
                    else:
                        features = teacher(video)
                features = {key: features[key].float().cpu().numpy().astype(np.float16) for key in group}
                if not all(np.isfinite(value).all() for value in features.values()):
                    raise RuntimeError("Teacher produced nonfinite features; batch was not cached")
                for key in group:
                    arrays, complete, metadata, _ = caches[key]
                    # An interrupted joint pass may have committed only one output.
                    # Recompute once, but write only each component's missing rows.
                    pending = [
                        i
                        for i, sample in enumerate(examples)
                        if not complete[sample["cache_dataset_id"]][sample["cache_row"]]
                    ]
                    if pending:
                        write_feature_batch(
                            [examples[i] for i in pending],
                            {key: features[key][pending]},
                            arrays,
                            complete,
                            metadata,
                            {key: shapes[key]},
                        )
            del teacher, loader, inputs
            if device.type == "cuda":
                torch.cuda.empty_cache()
        barrier(world_size)

        def finish(caches=caches, group=group):
            for key in group:
                for path, meta in caches[key][2].values():
                    done = np.load(path.parent / f"{key}.complete.npy", mmap_mode="r")
                    meta["complete"] = bool(done.all())
                    temporary = path.with_suffix(".tmp")
                    temporary.write_text(json.dumps(meta, indent=2))
                    temporary.replace(path)
                    if not meta["complete"]:
                        raise RuntimeError(f"Incomplete {key} cache; rerun without --rebuild to resume")
                print(f"{key} complete. teacher_id={identities[key]}")

        rank_zero_action(finish, rank, world_size)
        del caches
