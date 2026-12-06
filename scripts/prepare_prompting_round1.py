"""Prepare local prompting comparisons without loading models or running inference."""

import argparse
import copy
import json
from pathlib import Path
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qingming.config import load_config, require_new_directory, sha256, write_json
from qingming.story import build_story
from qingming.windows import window_starts


REGIONS = {"greek": [2, 3, 4], "crowd": [5, 6, 7]}
STYLE = "qmsht style, Song dynasty handscroll, fine ink lines, mineral colors on silk, "
COMPACT = {
    "campus0": "Memorial Stadium bowl, International House domed tower, university trees, a few separate students on a path",
    "campus1": "Berkeley Greek Theatre, open air amphitheater, curved tiered stone seating facing a rectangular colonnaded stage, separate small students on foreground paths",
    "campus2": "Hearst Mining Building, three tall arched entrances, grassy glade, small separate groups of students walking beside a creek",
    "campus3": "Campanile granite bell tower with green pyramid roof, Evans Hall, South Hall, small separate groups of students on foreground paths",
    "campus4": "Sproul Plaza, student tables, small groups of distinct students in hoodies and backpacks, clear gaps between bodies, each person walking or standing, neoclassical campus halls behind",
    "campus5": "Doe Library columns, Sather Gate iron arch and stone pillars, student union, creek, small separate groups of students walking on paths",
}
NEGATIVE = (
    "photo, photorealistic, 3d render, text, watermark, signature, blurry, "
    "large figures, close-up portrait, frame, border, faded, washed out, "
    "fused bodies, extra limbs, malformed limbs, human animal hybrids, "
    "merged people and vehicles, hanfu, traditional costume"
)


def prepare(destination, workspace=None):
    root = Path(__file__).resolve().parents[1]
    config, paths = load_config(root / "configs/baseline.json", workspace)
    story_data = json.loads(paths["story"].read_text())
    original = build_story(paths["story"], **config["layout"])
    destination = require_new_directory(destination).resolve()
    commands, audit = [], []
    for variant in ["baseline", "style_only", "compact", "compact_negative"]:
        cfg, data = copy.deepcopy(config), copy.deepcopy(story_data)
        cfg["paths"]["workspace"] = str(paths["workspace"])
        cfg["paths"]["story"] = f"{variant}-story.json"
        if variant != "baseline":
            cfg["generation"]["style_prompt"] = STYLE
        if variant in {"compact", "compact_negative"}:
            data["segment_prompts"] = COMPACT
        if variant == "compact_negative":
            cfg["generation"]["negative_prompt"] = NEGATIVE
        write_json(destination / f"{variant}.json", cfg)
        story_path = destination / cfg["paths"]["story"]
        write_json(story_path, data)
        story = build_story(story_path, **cfg["layout"])
        for region, indices in REGIONS.items():
            left = (len(story["segments"]) - 1 - max(indices)) * story["segment_width"]
            windows = []
            for start in window_starts(3 * 128, 128, cfg["generation"]["stride_latent"]):
                local_segment = int((start + 64) * 8 // 1024)
                windows.append({"global_x": left + start * 8, "story_index": list(reversed(indices))[local_segment]})
            audit.append({
                "variant": variant, "region": region, "segments": indices,
                "windows": windows,
                "positive_prompts": [cfg["generation"]["style_prompt"] + story["segments"][i]["prompt"] for i in reversed(indices)],
                "negative_prompt": cfg["generation"]["negative_prompt"],
            })
            command = ["python", "scripts/render_scroll.py", "--config", str(destination / f"{variant}.json"),
                       "--segments", *map(str, indices), "--output", str(destination / "renders" / f"{region}-{variant}")]
            commands.append({"region": region, "variant": variant, "preview": shlex.join(command),
                             "inference": shlex.join(command + ["--execute"])})
    write_json(destination / "prompt_audit.json", audit)
    write_json(destination / "commands.json", commands)
    write_json(destination / "inputs.json", {
        "config_sha256": sha256(root / "configs/baseline.json"),
        "story_sha256": sha256(paths["story"]), "control_sha256": sha256(paths["control"]),
        "adapter_sha256": sha256(paths["lora"] / config["models"]["lora_weight_name"]),
        "regions": REGIONS, "seed": config["generation"]["seed"],
        "steps": config["generation"]["steps"], "status": "prepared; inference pending",
    })
    from PIL import Image, ImageDraw

    for region, indices in REGIONS.items():
        left = (len(original["segments"]) - 1 - max(indices)) * 1024
        sheet = Image.new("RGB", (3072, 1596), "white")
        for row, filename in enumerate([paths["workspace"] / "out/scroll_raw.png", paths["control"]]):
            with Image.open(filename) as image:
                sheet.paste(image.convert("RGB").crop((left, 0, left + 3072, 768)), (0, row * 798 + 30))
            ImageDraw.Draw(sheet).text((8, row * 798 + 6), filename.name, fill="black")
        sheet.save(destination / f"{region}-historical-layout.png")
    print(f"Prepared {destination}; no inference executed.")
    for item in commands:
        if item["variant"] in {"baseline", "compact"}:
            print(item["preview"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workspace")
    args = parser.parse_args()
    prepare(args.output, args.workspace)
