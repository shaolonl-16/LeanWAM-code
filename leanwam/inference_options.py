"""Read only inference switches; never override checkpoint architecture from YAML."""

from pathlib import Path
import yaml

INFERENCE_KEYS = ("qwen_dino_parallel", "cuda_graph", "compile_action", "compact_action_kv")


def read_inference_options(path):
    document = yaml.safe_load(Path(path).read_text()) or {}
    framework = document.get("framework", document)
    result = {name: framework.get(name, False) for name in INFERENCE_KEYS}
    if any(not isinstance(value, bool) for value in result.values()):
        raise ValueError("Inference YAML switches must be true/false booleans")
    return result


def inference_overrides(path):
    return [f"framework.{name}={str(value).lower()}" for name, value in read_inference_options(path).items()]
