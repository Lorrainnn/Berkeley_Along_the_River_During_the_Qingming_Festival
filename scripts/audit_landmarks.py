"""Inspect the existing landmark pipeline on CPU without changing baseline assets."""

import argparse
import ast
import csv
import html
import inspect
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qingming.config import load_config, sha256  # noqa: E402
from qingming.layout import build_control  # noqa: E402
from qingming.story import build_story  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="out/landmark-audit")
    args = parser.parse_args()
    OUT = Path(args.output).resolve()
    OUT.mkdir(exist_ok=False)
    (OUT / "images").mkdir()
    config, paths = load_config(ROOT / "configs/baseline.json")
    story = build_story(paths["story"], **config["layout"])
    source_lines, first_line = inspect.getsourcelines(build_control)
    tree = ast.parse("".join(source_lines))
    loop_line = next(
        n.lineno + first_line - 1
        for n in ast.walk(tree)
        if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == "p"
    )
    steps = []
    seen = set()

    def trace(frame, event, arg):
        if frame.f_code is build_control.__code__ and event == "line" and frame.f_lineno == loop_line:
            v = frame.f_locals
            if "p" in v and v["p"]["name"] not in seen and v.get("im") is not None and "sub_e" in v:
                seen.add(v["p"]["name"])
                steps.append(
                    {
                        "name": v["p"]["name"],
                        "box": [v["xa"], v["ya"], v["xb"], v["y1"]],
                        "edge": v["sub_e"].copy(),
                        "hull": v["sub_h"].copy(),
                        "unclipped_size": [v["ew"], v["eh"]],
                    }
                )
        return trace

    old = sys.gettrace()
    try:
        sys.settrace(trace)
        rebuilt = build_control(story, paths)
    finally:
        sys.settrace(old)
    actual = np.asarray(Image.open(paths["control"]).convert("RGB"))
    assert np.array_equal(rebuilt, actual), "Rebuilt layout differs from the stored layout."
    expected = sum(
        (paths["landmarks"] / p["file"]).exists()
        or (paths["landmarks_clean"] / (Path(p["file"]).stem + ".png")).exists()
        for p in story["placed"]
    )
    assert len(steps) == expected, f"Expected {expected} recorded landmark contributions; got {len(steps)}"
    owner = np.full(actual.shape[:2], -1, dtype=np.int16)
    for i, step in enumerate(steps):
        xa, ya, xb, yb = step["box"]
        region = owner[ya:yb, xa:xb]
        region[step["hull"] > 0] = -1
        region[step["edge"] > 0] = i

    credits = {r["file"]: r for r in csv.DictReader((ROOT / "docs/asset_credits.csv").open())}
    raw = Image.open(ROOT / "out/scroll_raw.png").convert("RGB")
    processed = Image.open(ROOT / "out/scroll.png").convert("RGB")
    assert raw.size == processed.size == (story["width"], story["height"])
    rows, sheets = [], []

    def checker(image):
        rgba = image.convert("RGBA")
        a = np.indices((rgba.height, rgba.width)).sum(0) // 12 % 2
        bg = np.where(a[..., None], 225, 245).astype(np.uint8)
        bg = Image.fromarray(np.repeat(bg, 3, axis=2)).convert("RGBA")
        return Image.alpha_composite(bg, rgba).convert("RGB")

    def placeholder(text):
        im = Image.new("RGB", (320, 240), "#eeeeee")
        ImageDraw.Draw(im).text((12, 100), text, fill="black")
        return im

    for p in story["placed"]:
        stem = Path(p["file"]).stem
        original_path = paths["landmarks"] / p["file"]
        clean_path = paths["landmarks_clean"] / (stem + ".png")
        step = next((s for s in steps if s["name"] == p["name"]), None)
        index = steps.index(step) if step else None
        row = {
            "name": p["name"],
            "file": p["file"],
            "reference_count": int(original_path.exists()),
            "processed_exists": clean_path.exists(),
            "target_height_px": p["h"] * story["height"],
            "x_px": p["x_px"],
            "base_y_px": p["base"] * story["height"],
            "source": credits.get(p["file"], {}),
            "panels": {},
        }
        panels = []
        if original_path.exists():
            im = ImageOps.exif_transpose(Image.open(original_path)).convert("RGB")
            row["original_size"] = list(im.size)
            row["original_sha256"] = sha256(original_path)
            panels.append(("Original reference", im))
        else:
            row["original_size"] = None
            panels.append(("Original reference", placeholder("Missing reference")))
        if clean_path.exists():
            clean = Image.open(clean_path).convert("RGBA")
            alpha = np.asarray(clean.getchannel("A"))
            row["processed_size"] = list(clean.size)
            row["alpha_foreground_fraction"] = float((alpha >= 128).mean())
            row["processed_sha256"] = sha256(clean_path)
            panels.append(("Processed cutout", checker(clean)))
        else:
            row["processed_size"] = None
            panels.append(("Processed cutout", placeholder("Missing cutout")))
        if step:
            x0, y0, x1, y1 = step["box"]
            box = [
                max(0, x0 - 48),
                max(0, y0 - 48),
                min(story["width"], x1 + 48),
                min(story["height"], y1 + 48),
            ]
            edge = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), "black")
            edge.paste(Image.fromarray(step["edge"]).convert("RGB"), (x0 - box[0], y0 - box[1]))
            count = int(np.count_nonzero(step["edge"]))
            retained = int(np.count_nonzero(owner == index))
            row.update(
                control_box=step["box"],
                control_size=step["unclipped_size"],
                edge_pixels=count,
                retained_edge_pixels=retained,
                retained_fraction=retained / count if count else 0,
                latent_height=step["unclipped_size"][1] / 8,
                edge_density=count / step["edge"].size,
            )
        else:
            x, y = int(p["x_px"]), int(p["base"] * story["height"])
            box = [
                max(0, x - 200),
                max(0, y - int(p["h"] * story["height"]) - 48),
                min(story["width"], x + 200),
                min(story["height"], y + 48),
            ]
            edge = placeholder("No landmark edges contributed")
            row.update(
                control_box=None,
                control_size=None,
                edge_pixels=0,
                retained_edge_pixels=0,
                retained_fraction=0,
                latent_height=0,
                edge_density=0,
            )
        row["crop_box"] = box
        panels.extend(
            [
                ("Isolated placed Canny", edge),
                ("Final composite control", Image.fromarray(actual).crop(box)),
                ("Generated raw (same ROI)", raw.crop(box)),
                ("Processed scroll (same ROI)", processed.crop(box)),
            ]
        )
        sheet = Image.new("RGB", (1920, 330), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((8, 5), p["name"], fill="black")
        for j, (title, im) in enumerate(panels):
            full = im.copy()
            full.thumbnail((1800, 1800))
            filename = f"images/{stem}-{j}.png"
            full.save(OUT / filename)
            row["panels"][title] = filename
            thumb = ImageOps.contain(im, (312, 260))
            sheet.paste(thumb, (j * 320 + (320 - thumb.width) // 2, 50 + (260 - thumb.height) // 2))
            draw.text((j * 320 + 5, 29), title, fill="black")
        sheet.save(OUT / f"images/{stem}-comparison.jpg", quality=92)
        sheets.append(sheet)
        rows.append(row)
    for k in range(0, len(sheets), 5):
        page = Image.new("RGB", (1920, 330 * len(sheets[k : k + 5])), "white")
        for j, sheet in enumerate(sheets[k : k + 5]):
            page.paste(sheet, (0, j * 330))
        page.save(OUT / f"overview-{k // 5 + 1}.jpg", quality=92)
    (OUT / "inventory.json").write_text(json.dumps(rows, indent=2) + "\n")
    fields = [
        "name",
        "reference_count",
        "original_size",
        "processed_size",
        "control_size",
        "target_height_px",
        "latent_height",
        "edge_pixels",
        "retained_fraction",
        "edge_density",
    ]
    with (OUT / "inventory.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fields})
    body = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Landmark visual-information audit</title><style>body{font:16px system-ui;margin:24px;background:#faf9f6;color:#222}section{margin:36px 0;border-top:1px solid #aaa}.panels{display:flex;overflow:auto;gap:12px}.panel{flex:0 0 300px}.panel img{width:300px;height:250px;object-fit:contain;background:#ddd}small{display:block}a{color:#18527d}nav a{margin-right:12px}p{max-width:1100px}</style><h1>Landmark visual-information audit</h1><p>Existing local references, cutouts, Canny contributions, composite control, and historical generated crops. Raw/processed output crops use the same coordinates as the control. Source and cutout panels show full images fitted to the panel. Click any panel to inspect its larger image. Original input files are unchanged.</p><p>All 20 recorded contributions reconstruct the stored control map pixel-for-pixel. Retained edge fraction tracks landmark ownership after later convex-hull occlusion; it is not a semantic-quality score. Processed scroll precedes the website\'s 2× blend and animation overlays.</p><nav>'
    ]
    for r in rows:
        body.append(f'<a href="#{Path(r["file"]).stem}">{html.escape(r["name"])}</a>')
    body.append("</nav>")
    for r in rows:
        body.append(
            f'<section id="{Path(r["file"]).stem}"><h2>{html.escape(r["name"])}</h2><p>References: {r["reference_count"]}; original: {r["original_size"]}; processed: {r["processed_size"]}; placed edges: {r["control_size"]}; retained edges: {r["retained_fraction"]:.1%}; estimated latent height: {r["latent_height"]:.1f} cells. Crop: {r["crop_box"]}.</p>'
        )
        c = r["source"]
        if c:
            body.append(
                f'<p>Source: <a href="{html.escape(c["page"], quote=True)}">{html.escape(c["title"])}</a>; {html.escape(c["author"])}; {html.escape(c["license"])}.</p>'
            )
        body.append('<div class="panels">')
        for title, filename in r["panels"].items():
            body.append(
                f'<div class="panel"><h3>{html.escape(title)}</h3><a href="{filename}"><img src="{filename}" loading="lazy" alt="{html.escape(r["name"] + ": " + title)}"></a></div>'
            )
        body.append("</div></section>")
    body.append("</html>")
    (OUT / "index.html").write_text("".join(body))
    (OUT / "validation.json").write_text(
        json.dumps(
            {
                "control_matches_stored": True,
                "landmark_count": len(rows),
                "contributions": len(steps),
                "control_sha256": sha256(paths["control"]),
                "raw_sha256": sha256(ROOT / "out/scroll_raw.png"),
                "layout_source_sha256": sha256(Path(inspect.getfile(build_control))),
            },
            indent=2,
        )
        + "\n"
    )
    for r in rows:
        print(
            r["name"],
            r["original_size"],
            r["processed_size"],
            r["control_size"],
            round(r["retained_fraction"], 3),
        )
    print(OUT / "index.html")


if __name__ == "__main__":
    main()
