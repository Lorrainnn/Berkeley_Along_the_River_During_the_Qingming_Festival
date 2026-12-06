"""Baseline color processing, caption composition, and story-order tile exports."""

from pathlib import Path
from .windows import segment_left


def vivid(array, color=1.5, contrast=1.15, cutoff=0.5):
    import numpy as np
    from PIL import Image, ImageEnhance, ImageOps

    image = ImageOps.autocontrast(Image.fromarray(array), cutoff=cutoff)
    return np.asarray(ImageEnhance.Color(ImageEnhance.Contrast(image).enhance(contrast)).enhance(color))


def export_tiles(image, directory, keys, quality=93):
    directory = Path(directory)
    if image.width % len(keys):
        raise ValueError("Image width must be divisible by the number of story segments.")
    directory.mkdir(parents=True, exist_ok=True)
    width = image.width // len(keys)
    for index, key in enumerate(keys):
        left = segment_left(index, len(keys), width)
        image.crop((left, 0, left + width, image.height)).save(
            directory / f"{index:02d}_{key}.jpg", quality=quality
        )


def compose_labels(image_path, overlay_path, destination, keys):
    from PIL import Image

    with Image.open(image_path) as source, Image.open(overlay_path) as overlay:
        if source.size != overlay.size:
            raise ValueError("Caption overlay and image dimensions differ.")
        image = Image.alpha_composite(source.convert("RGBA"), overlay.convert("RGBA")).convert("RGB")
    destination = Path(destination)
    image.save(destination / "scroll_labeled.png")
    export_tiles(image, destination / "tiles_labeled", keys)
    return image
