"""Prepare local sharing manifests and an inference package; never upload anything."""

import argparse
import json
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qingming.checkpoints import inventory
from qingming.config import require_new_directory, sha256, write_json


def candidates(root):
    explicit = [
        "README.md",
        "pyproject.toml",
        "requirements-cpu-validation.txt",
        ".gitignore",
        "compose.py",
        "upscale.py",
        "labels.py",
        "captions.py",
    ]
    files = [root / name for name in explicit]
    for directory in ["src", "scripts", "configs", "docs", "tests"]:
        files.extend(
            path
            for path in (root / directory).rglob("*")
            if path.is_file()
            and "__pycache__" not in path.parts
            and not any(part.endswith(".egg-info") for part in path.parts)
        )
    files.extend(
        root / "website" / name for name in ["build_site.py", "index.tpl.html", "site_data.json", "README.md"]
    )
    files.append(root / "notebooks/exploration.ipynb")
    return sorted(set(files))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--output", default=".local/sharing")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    destination = require_new_directory(args.output)
    patterns = {
        "hf_token": r"\bhf_[A-Za-z0-9]{20,}\b",
        "api_key": r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b",
        "github_token": r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b",
        "private_key": r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
    }
    files, matches, local_paths = [], [], []
    for path in candidates(root):
        text = path.read_text(encoding="utf-8")
        relative = str(path.relative_to(root))
        files.append({"path": relative, "bytes": path.stat().st_size, "sha256": sha256(path)})
        for category, pattern in patterns.items():
            count = len(re.findall(pattern, text))
            if count:
                matches.append({"file": relative, "category": category, "count": count})
        # Report locations, never dump potentially sensitive values.
        machine_paths = r"/(?:Users|home)/[^\s/]+/" + "|" + "/content" + "/drive/"
        if re.search(machine_paths, text):
            local_paths.append(relative)
    manifest = {
        "status": "LOCAL_PREPARATION_ONLY_NOT_APPROVED_FOR_PUBLICATION",
        "github_target": "https://github.com/Lorrainnn/Berkeley_Along_the_River_During_the_Qingming_Festival",
        "files": files,
        "credential_pattern_matches": matches,
        "files_with_machine_paths": local_paths,
        "required_approvals": [
            "Team code ownership and code license",
            "Third-party code and image derivatives",
            "Any chosen sample outputs",
            "Private Hugging Face namespace and team access",
        ],
        "excluded": [
            "Original notebooks and historical scripts",
            "Raw images and training data",
            "LoRA and optimizer checkpoints",
            "Generated website and output images",
            "Virtual environments, caches, and local sharing packages",
        ],
    }
    write_json(destination / "github_manifest.json", manifest)
    checkpoint_inventory = inventory(root / "lora")
    write_json(destination / "checkpoint_inventory.json", checkpoint_inventory)
    inference = destination / "huggingface-inference"
    inference.mkdir()
    weights = root / "lora/pytorch_lora_weights.safetensors"
    shutil.copy2(weights, inference / weights.name)
    shutil.copy2(root / "docs/README-model-template.md", inference / "README.md")
    shutil.copy2(root / "configs/baseline.json", inference / "baseline_config.json")
    write_json(
        inference / "release.json",
        {
            "version": "legacy-baseline-v1",
            "private": True,
            "upload_status": "not uploaded",
            "repo_id": None,
            "code_commit": None,
            "historical_code_commit": "unknown",
            "base_model_revision": "unknown",
            "sha256": sha256(weights),
            "checkpoint": "checkpoint-1200",
            "inference_runtime_validated": False,
            "notes": "No optimizer state or base model weights included. Licensing and namespace approval pending.",
        },
    )
    if sha256(inference / weights.name) != sha256(weights):
        raise RuntimeError("Inference package copy failed verification.")
    print(
        json.dumps(
            {
                "output": str(destination),
                "candidate_files": len(files),
                "secret_pattern_matches": len(matches),
                "machine_path_files": local_paths,
                "uploaded": False,
            },
            indent=2,
        )
    )
    if matches:
        raise SystemExit("Credential patterns require review before sharing.")


if __name__ == "__main__":
    main()
