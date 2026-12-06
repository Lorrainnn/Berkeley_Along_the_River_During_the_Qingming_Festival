"""Build a reviewed Sather Gate mask and independent fixed-parameter conditions."""

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qingming.config import load_config, sha256  # noqa: E402
from qingming.story import build_story  # noqa: E402
from qingming.layout import build_control  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo", required=True)
    parser.add_argument("--illustration", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    OUT = Path(args.output).resolve()
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "references").mkdir()
    import shutil

    shutil.copy2(args.photo, OUT / "references/photo.webp")
    shutil.copy2(args.illustration, OUT / "references/illustration.jpeg")
    photo = Image.open(OUT / "references/photo.webp").convert("RGB")
    assert photo.size == (1024, 768)
    mask = Image.new("L", photo.size, 0)
    d = ImageDraw.Draw(mask)
    # Reviewed source-pixel polygons isolate architecture; the arch opening stays empty.
    arch = [
        (234, 231),
        (250, 197),
        (343, 156),
        (354, 124),
        (440, 97),
        (459, 74),
        (492, 60),
        (490, 36),
        (516, 7),
        (540, 16),
        (559, 60),
        (578, 80),
        (600, 94),
        (702, 126),
        (710, 155),
        (796, 193),
        (849, 224),
        (847, 265),
        (814, 256),
        (759, 227),
        (690, 203),
        (610, 184),
        (544, 177),
        (474, 177),
        (400, 188),
        (329, 211),
        (276, 238),
        (268, 265),
        (236, 267),
    ]
    d.polygon(arch, fill=255)
    d.polygon(
        [
            (150, 162),
            (227, 160),
            (247, 198),
            (246, 529),
            (268, 539),
            (267, 566),
            (83, 568),
            (78, 543),
            (128, 523),
            (128, 201),
            (134, 174),
        ],
        fill=255,
    )
    d.ellipse((153, 58, 220, 160), fill=255)
    d.rectangle((181, 35, 192, 68), fill=255)
    d.polygon(
        [
            (850, 160),
            (935, 159),
            (960, 195),
            (958, 521),
            (1011, 536),
            (1011, 563),
            (805, 561),
            (805, 536),
            (840, 523),
            (839, 199),
        ],
        fill=255,
    )
    d.ellipse((869, 51, 936, 153), fill=255)
    d.rectangle((895, 26, 908, 64), fill=255)
    d.polygon([(237, 239), (276, 231), (276, 531), (248, 539)], fill=255)
    d.polygon([(813, 238), (852, 245), (849, 537), (813, 529)], fill=255)
    mask.save(OUT / "gate-mask.png")
    cut = photo.convert("RGBA")
    cut.putalpha(mask)
    cut.save(OUT / "gate-cutout.png")
    config, paths = load_config(ROOT / "configs/baseline.json")
    story = build_story(paths["story"], **config["layout"])
    baseline = np.array(Image.open(paths["control"]).convert("RGB"))
    with tempfile.TemporaryDirectory() as tmp:
        clean = Path(tmp)
        for p in paths["landmarks_clean"].glob("*.png"):
            if p.stem != "sather_gate":
                (clean / p.name).symlink_to(p)
        cut.save(clean / "sather_gate.png")
        newpaths = dict(paths, landmarks_clean=clean)
        fixed = build_control(story, newpaths)
    Image.fromarray(fixed).save(OUT / "control-repaired.png")
    Image.fromarray(baseline).save(OUT / "control-baseline.png")
    changed = np.any(baseline != fixed, axis=2)
    ys, xs = np.nonzero(changed)
    change_box = [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]
    # All changes must stay within the gate's local segment and vertical neighborhood.
    assert xs.min() > 8192 and xs.max() < 9216
    roi = [8420, 230, 9000, 590]
    checks = Image.new("RGB", (1800, 500), "white")
    draw = ImageDraw.Draw(checks)
    for j, (title, im) in enumerate(
        [
            ("User photograph", photo),
            (
                "Reviewed architectural mask",
                Image.alpha_composite(Image.new("RGBA", photo.size, "white"), cut).convert("RGB"),
            ),
            ("Baseline control", Image.fromarray(baseline).crop(roi)),
            ("Repaired control", Image.fromarray(fixed).crop(roi)),
        ]
    ):
        thumb = ImageOps.contain(im, (440, 450))
        checks.paste(thumb, (j * 450 + (450 - thumb.width) // 2, 40 + (450 - thumb.height) // 2))
        draw.text((j * 450 + 8, 10), title, fill="black")
    checks.save(OUT / "input-comparison.png")
    source = json.loads((ROOT / "configs/story.json").read_text())
    revs = json.loads((ROOT / "out/prompting-round1/model-revisions.json").read_text())
    for variant in ["baseline", "map_only", "map_prompt", "map_prompt_warm"]:
        cfg = copy.deepcopy(config)
        data = copy.deepcopy(source)
        cfg["paths"]["story"] = variant + "-story.json"
        cfg["paths"]["workspace"] = str(ROOT)
        for key in ["base", "vae", "controlnet"]:
            cfg["models"][key + "_revision"] = revs[cfg["models"][key]]
        if variant in {"map_prompt", "map_prompt_warm"}:
            cfg["generation"]["style_prompt"] = (
                "qmsht style, Chinese handscroll, fine ink lines, mineral colors on silk, "
            )
            data["segment_prompts"] = {
                "campus4": "Sproul Plaza, neoclassical campus halls, separate small groups of students walking on clear paths",
                "campus5": "Sather Gate, green open wrought iron arch between two tall stone pillars with globe lamps, an empty open passage beneath the arch, fine iron latticework, small students outside the opening",
                "campus6": "a broad art deco science hall, eucalyptus grove beside a small creek, separate small groups of students on paths",
            }
        if variant == "map_prompt_warm":
            cfg["generation"]["style_prompt"] = (
                "qmsht style, Song dynasty handscroll, fine ink lines, light mineral washes on warm ochre silk, "
            )
            data["segment_prompts"]["campus5"] = (
                data["segment_prompts"]["campus5"]
                .replace("green open", "open")
                .replace(", an empty", ", empty")
            )
        (OUT / (variant + ".json")).write_text(json.dumps(cfg, indent=2) + "\n")
        (OUT / (variant + "-story.json")).write_text(json.dumps(data, indent=2) + "\n")
    metadata = {
        "source": "User-provided photograph (attachment 1)",
        "reference_photo_sha256": sha256(OUT / "references/photo.webp"),
        "reference_illustration_sha256": sha256(OUT / "references/illustration.jpeg"),
        "illustration_use": "Human structural reference only; not passed to generation",
        "baseline_control_sha256": sha256(paths["control"]),
        "repaired_control_sha256": sha256(OUT / "control-repaired.png"),
        "adapter_sha256": sha256(paths["lora"] / "pytorch_lora_weights.safetensors"),
        "changed_pixels": int(changed.sum()),
        "change_box": change_box,
        "review_box": roi,
        "segments": [6, 7, 8],
        "seed": 280,
        "steps": 30,
        "conditions": ["baseline", "map_only", "map_prompt", "map_prompt_warm"],
        "arch_polygon": arch,
    }
    (OUT / "preparation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
