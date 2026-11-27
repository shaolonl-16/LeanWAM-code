# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Shijie LIAN/ Huazhong University of Science & Technology] in [2026].
# Design and Merged by [Jinhui YE / HKUST University] in [2026].

import os
from typing import Optional
import torch
from transformers.utils import is_flash_attn_2_available as has_flash_attn
from leanwam.training import initialize_overwatch
from transformers import AutoProcessor
from transformers.modeling_outputs import CausalLMOutputWithPast

try:
    from transformers import Qwen3_5ForConditionalGeneration
except ImportError as import_error:
    raise ImportError(
        "Qwen3.5 model class is unavailable. Please install transformers >= 5.2.0 or check your transformers version."
    ) from import_error
logger = initialize_overwatch(__name__)
IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = 248056
VIDEO_TOKEN_INDEX = 248057
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_VIDEO_TOKEN = "<video>"
_ACTION_TOKEN_MIN = 248077
_ACTION_TOKEN_MAX = 248077 + 2047
import torch.nn as nn


def _patch_qwen35_fa2_mrope_packed_sequence_detection() -> None:
    import transformers.modeling_flash_attention_utils as fa_utils

    current = fa_utils._is_packed_sequence
    if getattr(current, "_starvla_qwen35_mrope_guard", False):
        return

    def guarded_is_packed_sequence(position_ids, batch_size):
        if position_ids is not None and position_ids.ndim > 2:
            return False
        return current(position_ids, batch_size)

    guarded_is_packed_sequence._starvla_qwen35_mrope_guard = True
    fa_utils._is_packed_sequence = guarded_is_packed_sequence


class _QWen3_5_VL_Interface(nn.Module):
    """
    This exists because of the diversity of VLMs, so we encapsulate the changes here.
    Lightweight wrapper around Qwen3.5-VL (Qwen3_5ForConditionalGeneration).

    Purpose:
        - Unify interface with other VLM backends (CausalLM-like usage).
        - Centralize preprocessing (tokenization + multimodal packing).
        - Provide consistent forward / generate signatures.

    """

    def __init__(self, config: Optional[dict] = None, **kwargs):
        """
        Initialize the Qwen3.5-VL wrapper.
        Following https://huggingface.co/Qwen/Qwen3.5-0.8B

        """
        super().__init__()
        qwenvl_config = config.framework.get("qwenvl", {})
        model_id = qwenvl_config.get("base_vlm", "Qwen/Qwen3.5-0.8B")
        configured_attn = qwenvl_config.get("attn_implementation", "sdpa")
        attn_implementation = os.environ.get("LEANWAM_ATTN_IMPLEMENTATION", configured_attn).strip()
        if attn_implementation not in {"eager", "sdpa", "flash_attention_2"}:
            raise ValueError(
                f"LEANWAM_ATTN_IMPLEMENTATION / qwenvl.attn_implementation must be eager, sdpa, or flash_attention_2; got {attn_implementation!r}"
            )
        if attn_implementation == "flash_attention_2":
            if not has_flash_attn():
                print("[WARNING] flash_attn not installed, falling back to sdpa")
                attn_implementation = "sdpa"
            else:
                _patch_qwen35_fa2_mrope_packed_sequence_detection()
        logger.info("Qwen3.5 attention backend: %s (configured=%s)", attn_implementation, configured_attn)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_id, attn_implementation=attn_implementation, torch_dtype=torch.bfloat16
        )
        processor = AutoProcessor.from_pretrained(model_id)
        processor.tokenizer.padding_side = "left"
        self.model = model
        self.processor = processor
        self.config = config
        self.model.config.hidden_size = self.model.config.text_config.hidden_size
        if "-Action" in model_id:
            self._ACTION_TOKEN_MIN = _ACTION_TOKEN_MIN
            self._ACTION_TOKEN_MAX = _ACTION_TOKEN_MAX

    def forward(self, **kwargs) -> CausalLMOutputWithPast:
        """
        Forward pass delegating to underlying Qwen3.5-VL backbone.
        """
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.model(**kwargs)
        return outputs

    def add_camera_role_tokens(self, tokens):
        """Install dedicated camera markers; reconstruct the same IDs at checkpoint load."""
        tokenizer = self.processor.tokenizer
        existing = tokenizer.get_vocab()
        tokenizer.add_special_tokens(
            {"extra_special_tokens": list(tokens)}, replace_extra_special_tokens=False
        )
        embedding = self.model.get_input_embeddings()
        if len(tokenizer) > embedding.num_embeddings:
            self.model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
            embedding = self.model.get_input_embeddings()
        anchor = tokenizer.convert_tokens_to_ids("<|vision_start|>")
        with torch.no_grad():
            for token in tokens:
                if token not in existing:
                    embedding.weight[tokenizer.convert_tokens_to_ids(token)].copy_(embedding.weight[anchor])
        self.camera_role_tokens = tuple(tokens)

    def build_qwenvl_inputs(self, images, instructions, solutions=None, camera_indices=None, **kwargs):
        """
        Build model inputs from raw data (images + instructions + optional solutions).
        Follow Oficial Qwen3.5-VL Instruct format: https://huggingface.co/Qwen/Qwen3.5-0.8B
        """
        messages = []
        assert len(images) == len(instructions), "Images and instructions must have the same length"
        if camera_indices is not None and len(camera_indices) != len(images):
            raise ValueError("Camera identities must have one list per sample")
        for sample_index, (imgs, instruction) in enumerate(zip(images, instructions)):
            if camera_indices is None:
                content = [{"type": "image", "image": img} for img in imgs]
            else:
                ids = camera_indices[sample_index]
                if len(ids) != len(imgs):
                    raise ValueError("Each Qwen image must carry one canonical camera identity")
                content = []
                for image, camera_id in zip(imgs, ids):
                    if not 0 <= camera_id < len(self.camera_role_tokens):
                        raise ValueError(f"Unknown canonical camera ID: {camera_id}")
                    content.extend(
                        [
                            {"type": "text", "text": self.camera_role_tokens[camera_id]},
                            {"type": "image", "image": image},
                        ]
                    )
            prompt = instruction
            content.append({"type": "text", "text": prompt})
            msg = [{"role": "user", "content": content}]
            messages.append(msg)
        batch_inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            padding=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        return batch_inputs.to(self.model.device)
