from leanwam.data.lerobot.datasets import ModalityConfig
from leanwam.data.lerobot.transform.base import ComposedModalityTransform
from leanwam.data.lerobot.transform.state_action import StateActionToTensor, StateActionTransform
from leanwam.data.lerobot.embodiment_tags import EmbodimentTag


class Libero4in1DataConfig:
    embodiment_tag = EmbodimentTag.FRANKA
    video_keys = ["video.primary_image", "video.wrist_image"]
    state_keys = [
        "state.x",
        "state.y",
        "state.z",
        "state.roll",
        "state.pitch",
        "state.yaw",
        "state.pad",
        "state.gripper",
    ]
    action_keys = [
        "action.x",
        "action.y",
        "action.z",
        "action.roll",
        "action.pitch",
        "action.yaw",
        "action.gripper",
    ]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(8))
    state_indices = [0]

    def modality_config(self):
        return {
            "video": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=self.state_indices, modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
            "language": ModalityConfig(
                delta_indices=self.observation_indices, modality_keys=self.language_keys
            ),
        }

    def transform(self):
        return ComposedModalityTransform(
            transforms=[
                StateActionToTensor(apply_to=self.action_keys),
                StateActionTransform(
                    apply_to=self.action_keys,
                    normalization_modes={
                        "action.x": "min_max",
                        "action.y": "min_max",
                        "action.z": "min_max",
                        "action.roll": "min_max",
                        "action.pitch": "min_max",
                        "action.yaw": "min_max",
                    },
                ),
            ]
        )


ROBOT_TYPE_CONFIG_MAP = {"libero_franka": Libero4in1DataConfig()}
ROBOT_TYPE_TO_EMBODIMENT_TAG = {"libero_franka": EmbodimentTag.FRANKA}
DATASET_NAMED_MIXTURES = {
    "libero_all": [
        (f"libero_{name}_no_noops_1.0.0_lerobot", 1.0, "libero_franka")
        for name in ("object", "goal", "spatial", "10")
    ]
}
for name in ("object", "goal", "spatial", "10"):
    DATASET_NAMED_MIXTURES[f"libero_{name}"] = [
        (f"libero_{name}_no_noops_1.0.0_lerobot", 1.0, "libero_franka")
    ]
