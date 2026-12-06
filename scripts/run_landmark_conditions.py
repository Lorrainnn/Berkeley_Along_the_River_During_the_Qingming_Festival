"""Run fixed-parameter local landmark conditions with one shared SDXL pipeline."""

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qingming.config import load_config, require_new_directory, run_record, sha256, write_json
from qingming.story import build_story


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--segments", nargs="+", type=int, default=[6, 7, 8])
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["baseline", "map_only", "map_prompt"],
    )
    args = parser.parse_args()
    experiment = Path(args.experiment).resolve()
    names = args.conditions
    indices = args.segments
    if indices != sorted(set(indices)) or indices != list(range(min(indices), max(indices) + 1)):
        raise ValueError("Segments must be sorted, unique, and contiguous.")
    configs = [load_config(experiment / f"{name}.json", args.workspace) for name in names]
    reference, paths = load_config(experiment / "baseline.json", args.workspace)
    invariant_keys = [
        "seed",
        "steps",
        "guidance",
        "controlnet_scale",
        "lora_scale",
        "stride_latent",
        "precision",
        "device",
        "color",
        "contrast",
        "autocontrast_cutoff",
    ]
    for config, _ in configs:
        assert config["models"] == reference["models"]
        assert config["layout"] == reference["layout"]
        for key in invariant_keys:
            assert config["generation"][key] == reference["generation"][key], key
    for name, (config, _) in zip(names, configs):
        if name.startswith("map_") and "prompt" not in name:
            assert config["generation"] == reference["generation"]
    print(f"Conditions: {names}; story segments {indices}; seed 280; 30 steps.", flush=True)
    if not args.execute:
        print("Preview only; no model loading or GPU allocation.")
        return

    import numpy as np
    from PIL import Image
    import torch
    from qingming.generation import multidiffusion
    from qingming.models import load_pipeline
    from qingming.postprocess import vivid

    destination = require_new_directory(args.output)
    loaded_at = time.perf_counter()
    pipe = load_pipeline(reference, paths, allow_downloads=False)
    torch.cuda.synchronize()
    loading_seconds = time.perf_counter() - loaded_at
    results = []
    for name, (config, condition_paths) in zip(names, configs):
        story = build_story(condition_paths["story"], **config["layout"])
        left = (len(story["segments"]) - 1 - max(indices)) * story["segment_width"]
        right = left + len(indices) * story["segment_width"]
        named_control = experiment / f"control-{name}.png"
        control_path = named_control if named_control.exists() else experiment / ("control-baseline.png" if name == "baseline" else "control-repaired.png")
        with Image.open(control_path) as image:
            if image.size != (story["width"], story["height"]):
                raise ValueError("Control map dimensions differ from the story.")
            control = np.array(image.convert("RGB"))[:, left:right].copy()
        prompts = [story["segments"][i]["prompt"] for i in reversed(indices)]
        settings = config["generation"]
        folder = require_new_directory(destination / name)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.no_grad():
            raw = multidiffusion(
                pipe,
                control,
                prompts,
                segment_width=story["segment_width"],
                steps=settings["steps"],
                guidance=settings["guidance"],
                cn_scale=settings["controlnet_scale"],
                stride=settings["stride_latent"],
                seed=settings["seed"],
                style=settings["style_prompt"],
                negative=settings["negative_prompt"],
                device=settings["device"],
                precision=settings["precision"],
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        Image.fromarray(raw).save(folder / "scroll_raw.png")
        Image.fromarray(
            vivid(raw, settings["color"], settings["contrast"], settings["autocontrast_cutoff"])
        ).save(folder / "scroll.png")
        record = run_record(
            config,
            condition=name,
            segments=indices,
            image_offset=left,
            prompts=prompts,
            control_sha256=sha256(control_path),
            adapter_sha256=sha256(paths["lora"] / config["models"]["lora_weight_name"]),
            generation_seconds=elapsed,
            loading_seconds=loading_seconds,
            gpu=torch.cuda.get_device_name(),
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        )
        write_json(folder / "run.json", record)
        results.append(
            {
                "condition": name,
                "generation_seconds": elapsed,
                "peak_allocated_mib": record["peak_allocated_mib"],
            }
        )
        write_json(destination / "summary.json", results)
        print(f"Saved {name}: {elapsed:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
