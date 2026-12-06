"""Small JSON configuration and filesystem helpers."""

import copy
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path


def load_config(filename, workspace=None, output=None):
    filename = Path(filename).resolve()
    config = json.loads(filename.read_text(encoding="utf-8"))
    paths = config["paths"]
    root = Path(workspace).resolve() if workspace else (filename.parent / paths["workspace"]).resolve()
    resolved = {key: (root / value).resolve() for key, value in paths.items() if key != "workspace"}
    resolved["workspace"] = root
    # Story metadata belongs to the code configuration, not the data workspace.
    resolved["story"] = (filename.parent / paths["story"]).resolve()
    if output:
        resolved["output"] = Path(output).resolve()
    return config, resolved


def write_json(filename, value):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    filename.write_text(json.dumps(value, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def require_new_directory(directory):
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Output is not empty: {directory}. Choose a new output directory.")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def sha256(filename):
    digest = hashlib.sha256()
    with Path(filename).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_record(config, **details):
    packages = {}
    for package in [
        "numpy",
        "Pillow",
        "opencv-python-headless",
        "torch",
        "diffusers",
        "transformers",
        "accelerate",
        "peft",
        "bitsandbytes",
    ]:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {
        "config": copy.deepcopy(config),
        "python": platform.python_version(),
        "packages": packages,
        **details,
    }
