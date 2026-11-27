"""Backend-independent observation and physical-action interface."""

import numpy as np


class TorchPolicy:
    def __init__(self, public, checkpoint=None, device="cuda"):
        from .weights import load_policy_model
        from .normalization import PolicyNormProcessor

        self.checkpoint = str(checkpoint or public.assets.stage2_checkpoint)
        self.model = load_policy_model(public, self.checkpoint, device)
        self.processor = PolicyNormProcessor(self.checkpoint, unnorm_key=public.inference.unnorm_key)
        self.checkpoint_validation = self.model.checkpoint_validation

    def predict_action(self, examples):
        import torch

        processed = []
        for sample in examples:
            sample = dict(sample)
            if sample.get("state") is not None:
                sample["state"] = self.processor.apply_state(sample["state"])
            processed.append(sample)
        with torch.inference_mode():
            normalized = self.model.predict_action(processed)["normalized_actions"]
        return {"actions": np.stack([self.processor.unapply_actions(x) for x in normalized])}


def load_policy(public, checkpoint=None):
    if public.inference.backend == "pytorch":
        return TorchPolicy(public, checkpoint)
    if public.inference.backend == "jax":
        from .config import policy_seed
        from .weights import load_policy_model
        from .models.jax_policy import JaxLeanWAMPolicy

        checkpoint = str(checkpoint or public.assets.stage2_checkpoint)
        model = load_policy_model(public, checkpoint)
        policy = JaxLeanWAMPolicy(
            model, checkpoint, seed=policy_seed(public), unnorm_key=public.inference.unnorm_key
        )
        policy.checkpoint_validation = model.checkpoint_validation
        return policy
    raise ValueError("inference.backend must be pytorch or jax")
