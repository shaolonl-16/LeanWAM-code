# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""PolicyNormProcessor — reuse the training-time ComposedModalityTransform.

This class replaces the hand-rolled un-normalization math that previously
lived in every eval client. It rebuilds the *exact* ``ComposedModalityTransform``
used at training time from a checkpoint:

  1. Read ``config.yaml`` next to the ckpt → resolve ``data_mix`` →
     look up ``robot_type`` from ``DATASET_NAMED_MIXTURES`` →
     fetch the ``DataConfig`` from ``ROBOT_TYPE_CONFIG_MAP``.
  2. Build the transform pipeline via ``data_config.transform()``.
  3. Reconstruct a ``DatasetMetadata`` from the saved
     ``dataset_statistics.json`` (which stores **combined** per-modality
     arrays of length ``D``) by splitting it into per-key entries that match
     ``data_config.action_keys`` / ``state_keys``.
  4. ``set_metadata(...)`` binds the metadata into every transform.

After construction the caller simply invokes :meth:`unapply_actions` /
:meth:`apply_state` to get/normalize tensors using the same code path as
training — there is no second source of truth for normalization math.
"""
from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import torch
from leanwam.data.lerobot.registry import DATASET_NAMED_MIXTURES, ROBOT_TYPE_CONFIG_MAP
from leanwam.data.lerobot.schema import DatasetMetadata, StateActionMetadata
from leanwam.data.lerobot.transform.base import ComposedModalityTransform
from leanwam.compat import read_mode_config

logger = logging.getLogger(__name__)


def _resolve_robot_type(model_cfg: dict, unnorm_key: Optional[str] = None) -> str:
    """Look up the training robot_type from the saved cfg."""
    try:
        data_mix = model_cfg["datasets"]["vla_data"]["data_mix"]
    except (KeyError, TypeError) as e:
        raise KeyError(
            "ckpt config.yaml is missing `datasets.vla_data.data_mix`; cannot resolve training-time robot_type."
        ) from e
    if data_mix not in DATASET_NAMED_MIXTURES:
        raise KeyError(
            f"data_mix={data_mix!r} not in DATASET_NAMED_MIXTURES (available: {sorted(DATASET_NAMED_MIXTURES.keys())[:20]} ...). Did you forget to register the example under examples/<bench>/train_files/data_registry/?"
        )
    mixture = DATASET_NAMED_MIXTURES[data_mix]
    robot_types = sorted({entry[2] for entry in mixture})
    if len(robot_types) == 1:
        return robot_types[0]
    if unnorm_key is not None and unnorm_key in robot_types:
        return unnorm_key
    raise ValueError(
        f"data_mix={data_mix!r} contains multiple robot_types {robot_types}. Pass `unnorm_key` matching one of them to disambiguate (e.g. unnorm_key={robot_types[0]!r})."
    )


def _infer_key_dims(
    data_config: Any, combined_stats: Dict[str, Any], modality_keys: Sequence[str], modality: str
) -> Dict[str, int]:
    """Compute per-key dimensions for splitting combined stats arrays."""
    attr = f"{modality}_key_dims"
    if hasattr(data_config, attr):
        return dict(getattr(data_config, attr))
    combined = combined_stats.get(modality, {})
    stat_arr = next((v for k, v in combined.items() if k != "mask"), None)
    n_keys = len(modality_keys)
    if stat_arr is not None and n_keys > 0:
        D_total = len(stat_arr)
        if D_total == n_keys:
            return {k: 1 for k in modality_keys}
        elif n_keys > 0 and D_total % n_keys == 0:
            dim = D_total // n_keys
            return {k: dim for k in modality_keys}
        else:
            raise ValueError(
                f"Cannot infer per-key dims for modality={modality!r}: D_total={D_total} is not evenly divisible by n_keys={n_keys}. Add `{attr} = {{key: dim, ...}}` to the DataConfig (keys={list(modality_keys)})."
            )
    return {k: 1 for k in modality_keys}


def _build_dataset_metadata(
    stats_for_key: Dict[str, Any],
    embodiment_tag: Any,
    action_keys: Sequence[str],
    state_keys: Sequence[str],
    action_key_dims: Optional[Dict[str, int]] = None,
    state_key_dims: Optional[Dict[str, int]] = None,
) -> DatasetMetadata:
    """Convert the *combined* stats arrays from ``dataset_statistics.json``"""
    if action_key_dims is None:
        action_key_dims = {k: 1 for k in action_keys}
    if state_key_dims is None:
        state_key_dims = {k: 1 for k in state_keys}

    def _split_combined(combined: Dict[str, Sequence[float]], keys: Sequence[str], key_dims: Dict[str, int]):
        """Split combined arrays into per-subkey dicts using per-key dims."""
        stats_per_subkey: Dict[str, Dict[str, List[float]]] = {}
        meta_per_subkey: Dict[str, StateActionMetadata] = {}
        cursor = 0
        for full_key in keys:
            subkey = full_key.split(".", 1)[1]
            dim_k = key_dims.get(full_key, 1)
            per_key: Dict[str, List[float]] = {}
            for stat_name, arr in combined.items():
                if stat_name == "mask":
                    continue
                end = cursor + dim_k
                if end > len(arr):
                    continue
                per_key[stat_name] = [float(v) for v in arr[cursor:end]]
            stats_per_subkey[subkey] = per_key
            meta_per_subkey[subkey] = StateActionMetadata(
                absolute=True, rotation_type=None, shape=(dim_k,), continuous=True
            )
            cursor += dim_k
        return (stats_per_subkey, meta_per_subkey)

    action_combined = stats_for_key.get("action", {})
    state_combined = stats_for_key.get("state", {})
    action_stats, action_meta = _split_combined(action_combined, action_keys, action_key_dims)
    statistics: Dict[str, Any] = {"action": action_stats}
    modalities: Dict[str, Any] = {"video": {}, "action": action_meta}
    if state_combined:
        state_stats, state_meta = _split_combined(state_combined, state_keys, state_key_dims)
        statistics["state"] = state_stats
        modalities["state"] = state_meta
    return DatasetMetadata.model_validate(
        {
            "statistics": statistics,
            "modalities": modalities,
            "embodiment_tag": embodiment_tag.value if hasattr(embodiment_tag, "value") else embodiment_tag,
        }
    )


class PolicyNormProcessor:
    """Server-side normalization helper backed by training-time transforms."""

    def __init__(self, ckpt_path: str, unnorm_key: Optional[str] = None) -> None:
        self._ckpt_path = str(ckpt_path)
        cfg, norm_stats = read_mode_config(self._ckpt_path)
        self._model_cfg = cfg
        self._norm_stats = norm_stats
        if unnorm_key is None:
            if len(norm_stats) == 1:
                unnorm_key = next(iter(norm_stats.keys()))
        elif unnorm_key not in norm_stats:
            raise KeyError(f"unnorm_key={unnorm_key!r} not in {list(norm_stats.keys())}")
        self._unnorm_key = unnorm_key
        robot_type = _resolve_robot_type(cfg, unnorm_key=unnorm_key)
        if robot_type not in ROBOT_TYPE_CONFIG_MAP:
            raise KeyError(
                f"robot_type={robot_type!r} not in ROBOT_TYPE_CONFIG_MAP (available: {sorted(ROBOT_TYPE_CONFIG_MAP.keys())}). Make sure the example's data_registry/data_config.py is importable."
            )
        self._data_config = ROBOT_TYPE_CONFIG_MAP[robot_type]
        self._action_keys: List[str] = list(self._data_config.action_keys)
        self._state_keys: List[str] = list(getattr(self._data_config, "state_keys", []))
        transform = self._data_config.transform()
        if not isinstance(transform, ComposedModalityTransform):
            transform = ComposedModalityTransform(transforms=[transform])
        self._transform = transform
        if self._unnorm_key is None:
            raise ValueError(
                f"Multiple unnorm_keys in dataset_statistics.json: {list(norm_stats.keys())}. Pass unnorm_key explicitly."
            )
        unnorm_key = self._unnorm_key
        stats_for_unnorm = norm_stats[unnorm_key]
        self._action_key_dims: Dict[str, int] = _infer_key_dims(
            self._data_config, stats_for_unnorm, self._action_keys, "action"
        )
        self._state_key_dims: Dict[str, int] = _infer_key_dims(
            self._data_config, stats_for_unnorm, self._state_keys, "state"
        )
        ds_meta = _build_dataset_metadata(
            stats_for_key=stats_for_unnorm,
            embodiment_tag=self._data_config.embodiment_tag,
            action_keys=self._action_keys,
            state_keys=self._state_keys,
            action_key_dims=self._action_key_dims,
            state_key_dims=self._state_key_dims,
        )
        self._transform.set_metadata(ds_meta)
        self._transform.eval()
        logger.info(
            "PolicyNormProcessor ready: robot_type=%s, unnorm_key=%s, action_keys=%s (dims=%s), state_keys=%s",
            robot_type,
            unnorm_key,
            self._action_keys,
            [self._action_key_dims[k] for k in self._action_keys],
            self._state_keys,
        )

    @property
    def action_keys(self) -> List[str]:
        return list(self._action_keys)

    @property
    def state_keys(self) -> List[str]:
        return list(self._state_keys)

    @property
    def action_key_dims(self) -> Dict[str, int]:
        return dict(self._action_key_dims)

    @property
    def state_key_dims(self) -> Dict[str, int]:
        return dict(self._state_key_dims)

    @property
    def unnorm_key(self) -> str:
        return self._unnorm_key

    @property
    def available_unnorm_keys(self) -> List[str]:
        return list(self._norm_stats.keys())

    @property
    def action_dim(self) -> int:
        return sum(self._action_key_dims.values())

    @property
    def state_dim(self) -> int:
        return sum(self._state_key_dims.values())

    @property
    def transform(self) -> ComposedModalityTransform:
        return self._transform

    def apply_state(self, raw_state: np.ndarray) -> np.ndarray:
        """Normalize raw state with the training-time transform."""
        raw_state = np.asarray(raw_state, dtype=np.float32)
        if raw_state.ndim == 1:
            raw_state = raw_state[None, :]
        if raw_state.ndim != 2:
            raise ValueError(f"Expected state shape (T, D), got {raw_state.shape}")
        data = {}
        cursor = 0
        for full_key in self._state_keys:
            dim_k = self._state_key_dims.get(full_key, 1)
            data[full_key] = raw_state[..., cursor : cursor + dim_k].copy()
            cursor += dim_k
        if cursor != raw_state.shape[-1]:
            raise ValueError(
                f"State key dimensions sum to {cursor}, but received state_dim={raw_state.shape[-1]}"
            )
        output = self._transform.apply(data)
        parts = []
        for full_key in self._state_keys:
            value = output[full_key]
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            parts.append(np.asarray(value))
        return np.concatenate(parts, axis=-1)

    def unapply_actions(self, normalized_actions: np.ndarray) -> np.ndarray:
        """Invert action normalization using the training-time pipeline."""
        normalized_actions = np.asarray(normalized_actions)
        assert normalized_actions.ndim == 2, f"Expected (T, D); got shape {normalized_actions.shape}"
        data: Dict[str, torch.Tensor] = {}
        cursor = 0
        for full_key in self._action_keys:
            dim_k = self._action_key_dims.get(full_key, 1)
            slice_ = normalized_actions[..., cursor : cursor + dim_k]
            data[full_key] = torch.as_tensor(slice_, dtype=torch.float32)
            cursor += dim_k
        if cursor != normalized_actions.shape[-1]:
            raise ValueError(
                f"Sum of per-key dims ({cursor}) != action_dim ({normalized_actions.shape[-1]}). action_keys={self._action_keys}, action_key_dims={self._action_key_dims}"
            )
        out = self._transform.unapply(data)
        parts: List[np.ndarray] = []
        for full_key in self._action_keys:
            v = out[full_key]
            if isinstance(v, torch.Tensor):
                v = v.detach().cpu().numpy()
            parts.append(np.asarray(v))
        return np.concatenate(parts, axis=-1)
