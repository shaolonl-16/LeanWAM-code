"""One policy process, shared by both benchmark clients."""

import json
import numpy as np
from leanwam.config import execution_horizon
from .websocket_policy_server import WebsocketPolicyServer


class PolicyAdapter:
    def __init__(self, policy, public):
        self.policy = policy
        proc = policy.processor
        horizon = int(policy.model.config.framework.action_model.action_horizon)
        execution = execution_horizon(public)
        if not 1 <= execution <= horizon:
            raise ValueError("Execution horizon must be within the checkpoint action horizon")
        self.metadata = dict(
            env="leanwam",
            policy_backend=public.inference.backend,
            framework="LeanWAMStage2",
            action_chunk_size=horizon,
            action_execution_horizon=execution,
            num_inference_timesteps=10,
            available_unnorm_keys=proc.available_unnorm_keys,
            default_unnorm_key=proc.unnorm_key,
            action_keys=proc.action_keys,
            state_keys=proc.state_keys,
            training_data_mix="libero_all",
            training_camera_mode="two",
            training_image_count=2,
            training_obs_image_size=[224, 224],
            runtime_contract=dict(
                version=1,
                image_color_order="rgb",
                camera_mode="two",
                image_count=2,
                state_input="raw_env",
                state_normalization="training_transform",
                action_output="unnormalized_env",
                action_dim=7,
                state_dim=8,
            ),
        )

    def predict_action(
        self, examples, unnorm_key=None, do_sample=False, use_ddim=True, num_ddim_steps=10, **kwargs
    ):
        if unnorm_key not in (None, self.policy.processor.unnorm_key):
            raise ValueError(f"Unexpected normalization key: {unnorm_key}")
        if do_sample or num_ddim_steps != 10 or kwargs:
            raise ValueError("LeanWAM uses the checkpoint flow sampler with 10 integration steps")
        if len(examples) != 1 or len(examples[0].get("image", [])) != 2 or examples[0].get("state") is None:
            raise ValueError("Expected two RGB images in head/wrist order and an 8-dimensional state")
        result = self.policy.predict_action(examples)
        actions = np.asarray(result["actions"])
        if actions.shape != (1, self.metadata["action_chunk_size"], 7) or not np.isfinite(actions).all():
            raise RuntimeError("Invalid policy action output")
        return result


def serve(public, checkpoint=None, host="127.0.0.1", port=10095):
    from leanwam.policy import load_policy

    policy = load_policy(public, checkpoint)
    adapter = PolicyAdapter(policy, public)
    print(json.dumps({"checkpoint_validation": policy.checkpoint_validation, **adapter.metadata}), flush=True)
    WebsocketPolicyServer(adapter, host=host, port=port, metadata=adapter.metadata).serve_forever()
