"""CPU diagnostics and matched-coordinate visual comparisons."""

from pathlib import Path


def seam_scores(image, segment_width=1024):
    import cv2
    import numpy as np

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    energy = np.abs(np.diff(gray, axis=1)).mean(0)
    denominator = float(np.median(energy))
    boundaries = list(range(segment_width, image.shape[1], segment_width))
    if not denominator:
        return {
            "boundaries": boundaries,
            "scores": None,
            "mean": None,
            "note": "Undefined for zero median gradient energy.",
        }
    scores = [float(energy[b - 2 : b + 2].mean() / denominator) for b in boundaries]
    return {
        "boundaries": boundaries,
        "scores": scores,
        "mean": float(np.mean(scores)) if scores else None,
        "note": "Boundary-gradient diagnostic, not a perceptual seam or semantic-quality guarantee.",
    }


def compare_images(before_path, after_path, destination, *, segment_width=1024, boxes=None):
    import numpy as np
    from PIL import Image, ImageDraw
    from .config import write_json

    with Image.open(before_path) as image:
        before = image.convert("RGB")
    with Image.open(after_path) as image:
        after = image.convert("RGB")
    if before.size != after.size:
        raise ValueError("Comparison requires matching image dimensions and coordinate systems.")
    if boxes is None:
        count = before.width // segment_width
        indices = sorted(set([min(5, count - 1), min(7, count - 1), min(12, count - 1)]))
        boxes = [
            [(count - 1 - i) * segment_width, 0, (count - i) * segment_width, before.height] for i in indices
        ]
    for box in boxes:
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= before.width and 0 <= y0 < y1 <= before.height):
            raise ValueError(f"Invalid comparison box: {box}")
    rows = []
    for box in boxes:
        left, right = before.crop(box), after.crop(box)
        row = Image.new("RGB", (left.width * 2, left.height + 26), "white")
        row.paste(left, (0, 26))
        row.paste(right, (left.width, 26))
        draw = ImageDraw.Draw(row)
        draw.text((8, 6), "Before", fill="black")
        draw.text((left.width + 8, 6), "After", fill="black")
        rows.append(row)
    if not rows:
        raise ValueError("At least one comparison crop is required.")
    sheet = Image.new("RGB", (max(row.width for row in rows), sum(row.height for row in rows)), "white")
    y = 0
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height
    destination = Path(destination)
    sheet.save(destination / "comparison.png")
    a, b = np.asarray(before), np.asarray(after)
    result = {
        "size": list(before.size),
        "boxes": boxes,
        "before": seam_scores(a, segment_width),
        "after": seam_scores(b, segment_width),
        "pixel_mae": float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean()),
        "review": {
            "clarity": "not reviewed",
            "object_integrity": "not reviewed",
            "layout": "not reviewed",
            "style": "not reviewed",
        },
    }
    write_json(destination / "comparison.json", result)
    return result
