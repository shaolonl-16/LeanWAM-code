# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by Jinhui YE / HKUST University] in [2025].

from pathlib import Path
from typing import List, Optional
import numpy as np
import torch
import torch.nn as nn
from leanwam.models.base import baseframework
from leanwam.compat import populate_layerwise_dit_cfg
from leanwam.models.action_expert import LayerwiseFlowmatchingActionHead, get_action_model
from leanwam.models.backbone import _QWen3_5_VL_Interface


class PolicyBase(baseframework):

    def __init__(
        self, config: Optional[dict] = None, action_dit_num_layers: Optional[int] = None, **kwargs
    ) -> None:
        """
        Construct all submodules and cache key configuration values.

        Args:
            config: Hierarchical configuration (OmegaConf/dict) containing framework + trainer sections.
            action_dit_num_layers: Optional depth override for subclasses with their own
                conditioning route. The base framework defaults to the full VLM depth.
            **kwargs: Reserved for future overrides (unused).
        """
        super().__init__()
        self.config = config
        self.qwen_vl_interface = _QWen3_5_VL_Interface(config=self.config)
        vlm_hf_cfg = self.qwen_vl_interface.model.config
        text_cfg = getattr(vlm_hf_cfg, "text_config", vlm_hf_cfg)
        num_vl_layers = int(text_cfg.num_hidden_layers)
        llm_hidden_size = int(vlm_hf_cfg.hidden_size)
        self.config.framework.qwenvl.vl_hidden_dim = llm_hidden_size
        self.config.framework.qwenvl.num_vl_layers = num_vl_layers
        diffusion_model_cfg = self.config.framework.action_model.diffusion_model_cfg
        action_dit_hidden_dim = diffusion_model_cfg.get("action_dit_hidden_dim", None)
        if action_dit_hidden_dim is None:
            action_dit_hidden_dim = llm_hidden_size
        self.action_dit_hidden_dim = int(action_dit_hidden_dim)
        num_dit_layers = num_vl_layers if action_dit_num_layers is None else int(action_dit_num_layers)
        if num_dit_layers < 1:
            raise ValueError("Action DiT num_layers must be positive")
        populate_layerwise_dit_cfg(
            self.config, dit_hidden_dim=self.action_dit_hidden_dim, num_dit_layers=num_dit_layers
        )
        action_cfg = self.config.framework.action_model
        self.use_dino = bool(action_cfg.get("use_dino", False))
        self.dino_image_processor = None
        self.dino_vision_encoder = None
        self.dino_num_register_tokens = 0
        if self.use_dino:
            from transformers import AutoConfig, AutoImageProcessor, AutoModel

            dino_path = Path(str(action_cfg.get("dino_model_path", ""))).expanduser()
            if not dino_path.is_absolute():
                dino_path = (Path.cwd() / dino_path).resolve()
            if not dino_path.is_dir():
                raise FileNotFoundError(f"DINOv3 model directory does not exist: {dino_path}")
            dino_cfg = AutoConfig.from_pretrained(dino_path, local_files_only=True)
            self.dino_image_processor = AutoImageProcessor.from_pretrained(dino_path, local_files_only=True)
            self.dino_vision_encoder = AutoModel.from_pretrained(
                dino_path, torch_dtype=torch.bfloat16, local_files_only=True
            )
            self.dino_vision_encoder.requires_grad_(False)
            self.dino_vision_encoder.eval()
            self.dino_num_register_tokens = int(getattr(dino_cfg, "num_register_tokens", 0))
            action_cfg.dino_feature_dim = int(dino_cfg.hidden_size)
            action_cfg.dino_model_path = str(dino_path)
        self.action_model: LayerwiseFlowmatchingActionHead = get_action_model(config=self.config)
        self.num_action_dit_layers = len(self.action_model.model.transformer_blocks)
        self.project_layers = nn.ModuleList(
            [
                (
                    nn.Identity()
                    if llm_hidden_size == self.action_dit_hidden_dim
                    else nn.Sequential(
                        nn.LayerNorm(llm_hidden_size), nn.Linear(llm_hidden_size, self.action_dit_hidden_dim)
                    )
                )
                for _ in range(self.num_action_dit_layers)
            ]
        )
        self.action_horizon = int(self.config.framework.action_model.action_horizon)
        vla_data_cfg = self.config.datasets.vla_data
        self.state_input = str(vla_data_cfg.get("state_input", "vlm")).lower()
        if self.state_input not in {"vlm", "action"}:
            raise ValueError(
                f"datasets.vla_data.state_input must be either 'vlm' or 'action', got {self.state_input!r}"
            )
        self.state_dim = int(self.config.framework.action_model.get("state_dim", 0))

    def _route_state(self, instructions: List[str], state):
        return (instructions, state)

    def _state_to_action_tensor(self, state, reference: torch.Tensor) -> Optional[torch.Tensor]:
        """Convert normalized proprio input to ``(B, S, state_dim)`` for its MLP."""
        if state is None:
            return None
        state_tensor = torch.as_tensor(np.asarray(state), device=reference.device, dtype=reference.dtype)
        if state_tensor.ndim == 2:
            state_tensor = state_tensor.unsqueeze(1)
        if state_tensor.ndim != 3:
            raise ValueError(
                f"Action-routed state must have shape (B, state_dim) or (B, S, state_dim), got {tuple(state_tensor.shape)}"
            )
        if self.state_dim <= 0:
            raise ValueError("framework.action_model.state_dim must be positive when state_input=action")
        if state_tensor.shape[-1] != self.state_dim:
            raise ValueError(
                f"State dimension mismatch: data has {state_tensor.shape[-1]}, but framework.action_model.state_dim={self.state_dim}"
            )
        return state_tensor
