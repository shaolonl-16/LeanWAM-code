# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.

"""LIBERO action-chunk scheduling; physical action decoding happens on the server."""
import numpy as np
from leanwam.serving.websocket_policy_client import WebsocketClientPolicy


class ModelClient:
    def __init__(self, unnorm_key=None, host="127.0.0.1", port=10095):
        self.client = WebsocketClientPolicy(host, port)
        metadata = self.client.get_server_metadata()
        self.action_chunk_size = int(metadata["action_chunk_size"])
        self.action_execution_horizon = int(metadata.get("action_execution_horizon", self.action_chunk_size))
        if not 1 <= self.action_execution_horizon <= self.action_chunk_size:
            raise ValueError("Invalid execution horizon")
        self.unnorm_key = unnorm_key
        self.task_description = None
        self.raw_actions = None

    def reset(self, task_description):
        self.task_description, self.raw_actions = task_description, None

    def step(self, example, step=0):
        if example.get("lang") != self.task_description:
            self.reset(example.get("lang"))
        if step % self.action_execution_horizon == 0 or self.raw_actions is None:
            response = self.client.predict_action(
                dict(
                    examples=[example],
                    unnorm_key=self.unnorm_key,
                    do_sample=False,
                    use_ddim=True,
                    num_ddim_steps=10,
                )
            )
            self.raw_actions = np.asarray(response["data"]["actions"])[0]
        action = self.raw_actions[step % self.action_execution_horizon]
        return {
            "raw_action": {
                "world_vector": np.array(action[:3]),
                "rotation_delta": np.array(action[3:6]),
                "open_gripper": np.array(action[6:7]),
            }
        }
