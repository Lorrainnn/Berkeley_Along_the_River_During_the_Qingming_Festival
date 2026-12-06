"""Command-line entry points; model operations require explicit execution."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess

from .config import load_config, require_new_directory, run_record, sha256, write_json
from .story import build_story


def parser():
    result = argparse.ArgumentParser(description="Berkeley handscroll tools. No command uploads content.")
    sub = result.add_subparsers(dest="command", required=True)
    for name, description in {
        "prepare-data": "Prepare crops from explicitly selected local scans.",
        "download-assets": "Download configured Commons assets only with explicit approval.",
        "clean-landmarks": "Prepare local landmark cutouts on CPU.",
        "layout": "Build the baseline Canny control map.",
        "train": "Preview or explicitly execute the official SDXL LoRA trainer.",
        "render": "Preview or explicitly execute baseline panorama generation.",
        "compose": "Composite an existing caption overlay.",
        "labels": "Create an English caption overlay using a local font.",
        "upscale": "Preview or explicitly execute local Real-ESRGAN weights.",
        "website": "Build the existing static website without changing its assets.",
        "compare": "Compare matching-coordinate local images on CPU.",
        "checkpoints": "Inventory adapter headers and training-state file presence.",
    }.items():
        command = sub.add_parser(name, help=description, description=description)
        command.add_argument("--config", default="configs/baseline.json")
        command.add_argument(
            "--workspace", help="Override the data workspace, independent of the code checkout."
        )
        command.add_argument(
            "--output", help="Use a new output directory; existing artifacts are never overwritten."
        )
        if name in {"train", "render", "upscale", "download-assets"}:
            command.add_argument(
                "--execute", action="store_true", help="Explicitly authorize this operation."
            )
        if name in {"train", "render", "download-assets", "clean-landmarks"}:
            command.add_argument("--allow-downloads", action="store_true")
        if name == "train":
            command.add_argument("--trainer", help="Reviewed upstream trainer file.")
            command.add_argument(
                "--resume", help="Trusted local checkpoint path; optimizer restoration is version-dependent."
            )
        elif name == "render":
            command.add_argument("--preview", action="store_true")
            command.add_argument("--segments", type=int, nargs="+", help="Contiguous story indices.")
            command.add_argument("--no-lora", action="store_true")
            command.add_argument(
                "--lora", help="Local adapter directory or approved Hugging Face model repo ID."
            )
            command.add_argument("--lora-revision", help="Immutable Hugging Face revision for the adapter.")
            command.add_argument("--control", help="Override the local control image.")
        elif name == "download-assets":
            command.add_argument("--sources", default="configs/asset_sources.json")
            command.add_argument("--user-agent", required=True)
        elif name == "clean-landmarks":
            command.add_argument("--remove-background", action="store_true")
            command.add_argument("--crops", help="Optional JSON mapping filenames to fractional crop boxes.")
        elif name == "labels":
            command.add_argument("--font", help="Optional local TTF; no font is downloaded.")
        elif name in {"compose", "upscale"}:
            command.add_argument("--image", required=True)
            if name == "compose":
                command.add_argument("--overlay", required=True)
            else:
                command.add_argument(
                    "--weights",
                    required=True,
                    help="Existing local RealESRGAN_x4plus.pth; never downloaded automatically.",
                )
                command.add_argument("--device", default="cuda")
                command.add_argument("--strip", type=int, default=256)
                command.add_argument("--pad", type=int, default=16)
        elif name == "website":
            command.add_argument("--tiles", required=True)
            command.add_argument("--tiles-2x", required=True)
            command.add_argument("--web-dir", default="website")
        elif name == "compare":
            command.add_argument("--before", required=True)
            command.add_argument("--after", required=True)
            command.add_argument(
                "--boxes", help="Optional JSON list of matching image-coordinate crop boxes."
            )
    return result


def main(argv=None):
    arguments = parser().parse_args(argv)
    try:
        return dispatch(arguments)
    except (ValueError, FileNotFoundError, FileExistsError, ImportError) as error:
        raise SystemExit(str(error)) from error


def dispatch(args):
    config, paths = load_config(args.config, args.workspace, args.output)
    command = args.command
    if command == "train":
        return train(args, config, paths)
    if command == "render":
        return render(args, config, paths)
    if command == "download-assets":
        if not (args.execute and args.allow_downloads):
            print(
                "Download disabled. Review configs/asset_sources.json, then explicitly pass --execute --allow-downloads."
            )
            return 0
        from .assets import download_assets

        download_assets(args.sources, paths, args.user_agent)
        return 0
    if command == "checkpoints":
        from .checkpoints import inventory

        result = inventory(paths["lora"])
        print(json.dumps(result, indent=2))
        if args.output:
            write_json(require_new_directory(paths["output"]) / "checkpoints.json", result)
        return 0
    if command == "upscale" and not args.execute:
        print(
            f"Would upscale {args.image} using local weights {args.weights} on {args.device}. Pass --execute to run."
        )
        return 0
    destination = paths["output"]
    if command == "prepare-data":
        from .dataset import prepare_dataset

        if not args.output:
            raise ValueError(
                "Use --output with a new dataset directory; the historical dataset is protected."
            )
        rows = prepare_dataset(paths["source"], destination, config["dataset"])
        print(f"Prepared {len(rows)} crops in {destination}")
        return 0
    destination = require_new_directory(destination)
    if command == "clean-landmarks":
        from .assets import clean_landmarks

        crops = json.loads(Path(args.crops).read_text()) if args.crops else None
        clean_landmarks(
            paths["landmarks"],
            destination,
            remove_background=args.remove_background,
            allow_downloads=args.allow_downloads,
            crops=crops,
        )
    elif command == "layout":
        from PIL import Image
        from .layout import build_control

        story = build_story(paths["story"], **config["layout"])
        control = build_control(story, paths)
        Image.fromarray(control).save(destination / "control.png")
        write_json(destination / "story.json", story)
    elif command == "website":
        from .presentation import build_site

        build_site(args.tiles, args.tiles_2x, args.web_dir, destination)
    elif command == "compare":
        from .evaluation import compare_images

        boxes = json.loads(Path(args.boxes).read_text()) if args.boxes else None
        compare_images(
            args.before, args.after, destination, segment_width=config["layout"]["segment_width"], boxes=boxes
        )
    elif command == "compose":
        from .postprocess import compose_labels

        story = build_story(paths["story"], **config["layout"])
        compose_labels(
            args.image, args.overlay, destination, [segment["key"] for segment in story["segments"]]
        )
    elif command == "labels":
        from .labels import create_overlay

        story = build_story(paths["story"], **config["layout"])
        create_overlay(story, args.font).save(destination / "labels_overlay.png")
    elif command == "upscale":
        upscale(args, paths)
    write_json(destination / "run.json", run_record(config, command=command))
    print(f"Saved {command} outputs to {destination}")
    return 0


def train(args, config, paths):
    from .training import training_command, validate_trainer

    destination = paths["output"] if args.output else paths["output"] / "training"
    command = training_command(config, paths, trainer=args.trainer, output=destination, resume=args.resume)
    print(shlex.join(command))
    if not args.execute:
        print("Preview only. No training, model download, or GPU allocation occurred.")
        return 0
    from .dataset import validate_dataset

    rows = validate_dataset(paths["dataset"])
    trainer = validate_trainer(config, args.trainer or config["training"]["trainer_script"] or "")
    if args.resume:
        checkpoint = Path(args.resume).resolve()
        if checkpoint.parent != destination.resolve():
            raise ValueError(
                "Resume checkpoint must be inside the chosen output directory. Copy trusted legacy states to a new run first."
            )
        for filename in [
            "pytorch_lora_weights.safetensors",
            "optimizer.bin",
            "scheduler.bin",
            "random_states_0.pkl",
        ]:
            if not (checkpoint / filename).is_file():
                raise FileNotFoundError(checkpoint / filename)
        if (destination / "pytorch_lora_weights.safetensors").exists():
            raise FileExistsError("A completed adapter already exists in this run directory.")
    else:
        require_new_directory(destination)
    environment = dict(
        os.environ,
        HF_HOME=str(paths["cache"]),
        HF_HUB_OFFLINE="0" if args.allow_downloads else "1",
        HF_DATASETS_OFFLINE="0" if args.allow_downloads else "1",
    )
    write_json(
        destination / "run.json",
        run_record(
            config,
            command=command,
            trainer_sha256=sha256(trainer),
            dataset_samples=len(rows),
            metadata_sha256=sha256(paths["dataset"] / "metadata.jsonl"),
            resume=args.resume,
        ),
    )
    subprocess.run(command, env=environment, check=True)
    return 0


def render(args, config, paths):
    if args.lora_revision:
        config["models"]["lora_revision"] = args.lora_revision
    story = build_story(paths["story"], **config["layout"])
    settings = config["generation"]
    indices = args.segments or (
        settings["preview_segments"] if args.preview else list(range(len(story["segments"])))
    )
    if (
        indices != list(range(min(indices), max(indices) + 1))
        or min(indices) < 0
        or max(indices) >= len(story["segments"])
    ):
        raise ValueError("Segments must be ascending, contiguous, valid story indices.")
    steps = settings["preview_steps"] if args.preview else settings["steps"]
    print(
        f"Render story segments {indices}; {steps} steps; seed {settings['seed']}; device {settings['device']}."
    )
    if not args.execute:
        print(
            "Preview only. Pass --execute for inference; downloads remain disabled unless explicitly allowed."
        )
        return 0
    import numpy as np
    import torch
    from PIL import Image
    from .generation import multidiffusion
    from .models import load_pipeline
    from .postprocess import export_tiles, vivid
    from .windows import segment_left

    control_path = Path(args.control) if args.control else paths["control"]
    with Image.open(control_path) as image:
        if image.size != (story["width"], story["height"]):
            raise ValueError("Control dimensions do not match the configured story.")
        left = segment_left(max(indices), len(story["segments"]), story["segment_width"])
        right = (
            segment_left(min(indices), len(story["segments"]), story["segment_width"])
            + story["segment_width"]
        )
        control = np.asarray(image.convert("RGB"))[:, left:right]
    destination = require_new_directory(paths["output"])
    with torch.no_grad():
        pipe = load_pipeline(
            config, paths, no_lora=args.no_lora, allow_downloads=args.allow_downloads, lora_source=args.lora
        )
        raw = multidiffusion(
            pipe,
            control,
            [story["segments"][i]["prompt"] for i in reversed(indices)],
            segment_width=story["segment_width"],
            steps=steps,
            guidance=settings["guidance"],
            cn_scale=settings["controlnet_scale"],
            stride=settings["stride_latent"],
            seed=settings["seed"],
            style=settings["style_prompt"],
            negative=settings["negative_prompt"],
            device=settings["device"],
            precision=settings["precision"],
        )
    Image.fromarray(raw).save(destination / "scroll_raw.png")
    processed = Image.fromarray(
        vivid(raw, settings["color"], settings["contrast"], settings["autocontrast_cutoff"])
    )
    processed.save(destination / "scroll.png")
    if len(indices) == len(story["segments"]):
        export_tiles(processed, destination / "tiles", [segment["key"] for segment in story["segments"]])
    write_json(
        destination / "run.json",
        run_record(
            config,
            segments=indices,
            steps=steps,
            prompts=[story["segments"][i]["prompt"] for i in reversed(indices)],
            no_lora=args.no_lora,
            lora=args.lora or str(paths["lora"]),
            control_sha256=sha256(control_path),
            image_offset=left,
        ),
    )
    print(f"Saved generation to {destination}")
    return 0


def upscale(args, paths):
    if args.strip <= 0 or args.pad < 0:
        raise ValueError("Strip width must be positive and padding nonnegative.")
    if not Path(args.weights).is_file():
        raise FileNotFoundError(args.weights)
    import numpy as np
    import torch
    from PIL import Image
    from spandrel import ModelLoader
    from .superresolution import upscale as upscale_array
    from .postprocess import export_tiles

    config, _ = load_config(args.config, args.workspace, args.output)
    story = build_story(paths["story"], **config["layout"])
    model = ModelLoader().load_from_file(args.weights).to(args.device).eval()
    if args.device.startswith("cuda") and model.supports_half:
        model.half()
    with Image.open(args.image) as image:
        source = np.asarray(image.convert("RGB"))
    with torch.no_grad():
        up4 = upscale_array(source, model, args.strip, args.pad, args.device)
    image = Image.fromarray(up4).resize((source.shape[1] * 2, source.shape[0] * 2), Image.Resampling.LANCZOS)
    image.save(paths["output"] / "scroll_2x.jpg", quality=92)
    export_tiles(
        image, paths["output"] / "tiles_2x", [segment["key"] for segment in story["segments"]], quality=92
    )
