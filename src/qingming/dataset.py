"""Explicit-input baseline crop preparation without downloads."""

import json
from pathlib import Path
from .config import require_new_directory, sha256, write_json


def prepare_dataset(source_dir, destination, settings):
    import numpy as np
    from PIL import Image

    sources = [Path(source_dir) / name for name in settings["sources"]]
    if not sources or any(not path.is_file() for path in sources):
        raise FileNotFoundError("Every explicitly configured source image must exist.")
    destination = require_new_directory(destination)
    rows, provenance = [], []
    for source in sorted(sources):
        with Image.open(source) as image:
            image = image.convert("RGB")
        width, height = image.size
        side = min(height, settings["max_crop_side"])
        if side < 2:
            raise ValueError("Source image is too small.")
        ys = [0] if height <= side else range(0, height - side + 1, side // 2)
        for y in ys:
            for x in range(0, width - side + 1, side // 2):
                crop = image.crop((x, y, x + side, y + side))
                if np.asarray(crop.convert("L")).std() < settings["blank_std_threshold"]:
                    continue
                filename = f"{source.stem}_{len(rows):04d}.jpg"
                crop.resize((settings["resolution"],) * 2, Image.Resampling.LANCZOS).save(
                    destination / filename, quality=settings["jpeg_quality"]
                )
                rows.append({"file_name": filename, "text": settings["caption"]})
                provenance.append(
                    {"file_name": filename, "source": source.name, "box": [x, y, x + side, y + side]}
                )
    if not rows:
        raise ValueError("No crops passed the configured filter.")
    (destination / "metadata.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    write_json(
        destination / "dataset_manifest.json",
        {"settings": settings, "sources": {path.name: sha256(path) for path in sources}, "crops": provenance},
    )
    return rows


def validate_dataset(directory):
    directory = Path(directory)
    rows = [
        json.loads(line) for line in (directory / "metadata.jsonl").read_text().splitlines() if line.strip()
    ]
    if not rows:
        raise ValueError("Dataset metadata is empty.")
    names = [row["file_name"] for row in rows]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate image names in dataset metadata.")
    for row in rows:
        target = (directory / row["file_name"]).resolve()
        if not target.is_relative_to(directory.resolve()) or not target.is_file() or not row.get("text"):
            raise ValueError(f"Missing image, invalid path, or empty caption: {row['file_name']}")
    return rows
