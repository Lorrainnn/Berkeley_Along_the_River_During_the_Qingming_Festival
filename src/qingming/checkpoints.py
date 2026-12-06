"""Checkpoint inventory without deserializing executable pickle state."""

import json
import struct
from pathlib import Path
from .config import sha256


def inspect_safetensors(filename):
    filename = Path(filename)
    with filename.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError("Invalid safetensors header.")
        length = struct.unpack("<Q", prefix)[0]
        if length > min(filename.stat().st_size - 8, 16 * 1024 * 1024):
            raise ValueError("Safetensors header is too large or truncated.")
        header = json.loads(handle.read(length))
    tensors = {key: value for key, value in header.items() if key != "__metadata__"}
    return {
        "bytes": filename.stat().st_size,
        "sha256": sha256(filename),
        "tensor_count": len(tensors),
        "prefixes": sorted({key.split(".")[0] for key in tensors}),
        "metadata": header.get("__metadata__", {}),
        "note": "Header inspection only; inference and optimizer restoration are not verified.",
    }


def inventory(directory):
    directory = Path(directory)
    records = []
    for weight in sorted(directory.glob("**/pytorch_lora_weights.safetensors")):
        state = {
            name: (weight.parent / name).is_file()
            for name in ["optimizer.bin", "scheduler.bin", "scaler.pt", "random_states_0.pkl"]
        }
        records.append(
            {
                "path": str(weight.relative_to(directory)),
                "kind": "intermediate_checkpoint"
                if weight.parent.name.startswith("checkpoint-")
                else "inference_adapter",
                "training_state_files": state,
                **inspect_safetensors(weight),
            }
        )
    return {
        "format": "Diffusers UNet LoRA",
        "base_model": "stabilityai/stable-diffusion-xl-base-1.0",
        "records": records,
        "resume_status": "State files are inventoried, never unpickled. Exact legacy restoration requires the original environment and trainer.",
    }
