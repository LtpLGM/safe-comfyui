import os

import folder_paths
from safe_comfyui import is_safe_mode
from safe_comfyui.encrypted_store import encrypted_store


def state_path(filename):
    directory = os.path.join(folder_paths.models_dir, "model_states")
    if not filename.endswith(".safetensors"):
        filename += ".safetensors"
    path = os.path.abspath(os.path.join(directory, filename))
    if not folder_paths.is_within_directory(directory, path):
        raise ValueError(f"Model state files must be inside models/model_states: {filename!r}")
    if is_safe_mode():
        encrypted_store.makedirs(os.path.dirname(path), exist_ok=True)
    else:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    return path
