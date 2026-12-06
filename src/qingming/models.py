"""Diffusers loading for local caches or explicit Hugging Face revisions."""

from pathlib import Path


def load_pipeline(config, paths, *, no_lora=False, allow_downloads=False, lora_source=None):
    import torch
    from diffusers import (
        AutoencoderKL,
        ControlNetModel,
        EulerDiscreteScheduler,
        StableDiffusionXLControlNetPipeline,
    )

    models, settings = config["models"], config["generation"]
    dtype = getattr(torch, settings["precision"])
    common = {"torch_dtype": dtype, "cache_dir": str(paths["cache"]), "local_files_only": not allow_downloads}
    controlnet = ControlNetModel.from_pretrained(
        models["controlnet"], revision=models["controlnet_revision"], **common
    )
    vae = AutoencoderKL.from_pretrained(models["vae"], revision=models["vae_revision"], **common)
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        models["base"], revision=models["base_revision"], controlnet=controlnet, vae=vae, **common
    ).to(settings["device"])
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    if not no_lora and settings["lora_scale"] > 0:
        source = lora_source or str(paths["lora"])
        if lora_source is None and not (Path(source) / models["lora_weight_name"]).is_file():
            raise FileNotFoundError("Configured LoRA is missing. Supply --lora or explicitly use --no-lora.")
        pipe.load_lora_weights(
            source,
            weight_name=models["lora_weight_name"],
            revision=models["lora_revision"],
            cache_dir=str(paths["cache"]),
            local_files_only=not allow_downloads,
        )
        pipe.fuse_lora(lora_scale=settings["lora_scale"])
    pipe.vae.enable_tiling()
    return pipe
