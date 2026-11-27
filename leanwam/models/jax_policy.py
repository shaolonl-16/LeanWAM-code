"""Standalone JAX policy. Imported only by the explicit JAX entry point."""

import numpy as np
import torch
import jax
import jax.numpy as jnp
from .jax_inference import JaxLeanWAMRuntime


class JaxLeanWAMPolicy:
    """B=1 LIBERO MoT-v1 inference with the existing .pt checkpoint.

    ``prepare`` accepts raw state and two correctly oriented images, like the
    deployment PolicyWrapper. Only ``predict_prepared`` is neural inference;
    decoding returns physical actions without the LIBERO gripper convention.
    """

    def __init__(self, model, checkpoint, seed=20261113, unnorm_key="franka"):
        from .inference import TorchLeanWAMRuntime
        from leanwam.normalization import PolicyNormProcessor

        jax.config.update("jax_default_matmul_precision", "highest")
        self.checkpoint = str(checkpoint)
        self.parameter_count = sum((p.numel() for p in model.parameters()))
        self.runtime = JaxLeanWAMRuntime(model, [[1, 14, 14], [1, 14, 14]])
        self.model = model.cpu()
        torch.cuda.empty_cache()
        options = dict(
            qwen_dino_parallel=False, cuda_graph=False, compile_action=False, compact_action_kv=False
        )
        self.preprocessor = TorchLeanWAMRuntime(self.model, options)
        self.processor = PolicyNormProcessor(self.checkpoint, unnorm_key=unnorm_key)
        self.key = jax.device_put(jax.random.key(seed), jax.devices("gpu")[0])

        @jax.jit
        def sample_noise(key):
            key, sample_key = jax.random.split(key)
            return (key, jax.random.normal(sample_key, (1, 16, 7), dtype=jnp.float32))

        self.sample_noise = sample_noise

    def prepare(self, examples):
        if len(examples) != 1:
            raise ValueError("This JAX backend supports batch size 1")
        processed = []
        for example in examples:
            sample = dict(example)
            if sample.get("state") is not None:
                sample["state"] = self.processor.apply_state(sample["state"])
            processed.append(sample)
        with torch.inference_mode():
            prepared = self.preprocessor.prepare(processed)
        return self.runtime.prepare(prepared, torch.zeros(1, 16, 7))

    def predict_prepared(self, prepared, *, noise=None):
        if noise is None:
            self.key, noise = self.sample_noise(self.key)
        return self.runtime.predict(dict(prepared, noise=noise))

    def decode(self, normalized):
        normalized = np.asarray(normalized, dtype=np.float32)
        return np.stack([self.processor.unapply_actions(x) for x in normalized])

    def predict_action(self, examples):
        result = self.predict_prepared(self.prepare(examples))
        return {"actions": self.decode(result)}
