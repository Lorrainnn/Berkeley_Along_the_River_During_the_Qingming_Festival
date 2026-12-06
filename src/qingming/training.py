"""Preview-first launcher for the official SDXL LoRA trainer."""

from pathlib import Path
import sys
from .config import sha256


def training_command(config, paths, *, trainer=None, output=None, resume=None):
    settings, models = config["training"], config["models"]
    if models["vae_revision"] != models["base_revision"]:
        raise ValueError(
            "The upstream trainer has one shared revision argument. Use local model snapshots for independently pinned VAE/base components."
        )
    trainer = trainer or settings["trainer_script"]
    if not trainer:
        trainer = "<path-to-diffusers/examples/text_to_image/train_text_to_image_lora_sdxl.py>"
    command = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        "--num_processes=1",
        "--num_machines=1",
        f"--mixed_precision={settings['mixed_precision']}",
        str(trainer),
    ]
    arguments = {
        key: value
        for key, value in settings.items()
        if key not in {"diffusers_version", "trainer_script", "trainer_sha256"}
    }
    arguments.update(
        pretrained_model_name_or_path=models["base"],
        pretrained_vae_model_name_or_path=models["vae"],
        train_data_dir=str(paths["dataset"]),
        caption_column="text",
        output_dir=str(output or paths["lora"]),
    )
    if models["base_revision"]:
        arguments["revision"] = models["base_revision"]
    if resume:
        arguments["resume_from_checkpoint"] = str(Path(resume).resolve())
    for key, value in arguments.items():
        if isinstance(value, bool):
            if value:
                command.append(f"--{key}")
        elif value is not None:
            command.append(f"--{key}={value}")
    return command


def validate_trainer(config, trainer):
    import importlib.metadata

    trainer = Path(trainer).resolve()
    if not trainer.is_file():
        raise FileNotFoundError(trainer)
    expected = config["training"]["trainer_sha256"]
    if not expected or sha256(trainer) != expected:
        raise ValueError("Trainer SHA-256 is missing or does not match the reviewed configuration.")
    installed = importlib.metadata.version("diffusers")
    if installed != config["training"]["diffusers_version"]:
        raise ValueError(f"Expected diffusers {config['training']['diffusers_version']}; found {installed}.")
    return trainer
