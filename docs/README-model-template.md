---
library_name: diffusers
base_model: stabilityai/stable-diffusion-xl-base-1.0
tags:
  - stable-diffusion-xl
  - lora
  - text-to-image
  - handscroll
---

# Berkeley Qingming SDXL Style LoRA — Legacy Baseline v1

An SDXL style LoRA for long handscroll paintings inspired by *Along the River During the Qingming Festival*. The project combines this adapter with Canny ControlNet and overlapping-window MultiDiffusion.

## Model and training

- Base model: `stabilityai/stable-diffusion-xl-base-1.0`.
- VAE: `madebyollin/sdxl-vae-fp16-fix`.
- UNet LoRA rank 32; text encoders frozen.
- 1,200 training steps, learning rate 1e-4, seed 42, FP16, batch size 1, gradient accumulation 4.
- Data: 41 overlapping crops from one Song painting scan, resized to 1024 × 1024. Captions share the trigger `qmsht style`.
- Trainer: Diffusers SDXL text-to-image LoRA example.
- The released adapter matches checkpoint 1200.

## Loading

The public adapter can be downloaded without authentication. This example loads it into SDXL on a CUDA GPU:

```python
import torch
from diffusers import AutoencoderKL, StableDiffusionXLPipeline

vae = AutoencoderKL.from_pretrained(
    "madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16
)
pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    vae=vae,
    torch_dtype=torch.float16,
).to("cuda")
pipe.load_lora_weights(
    "Lorrainnn/QingMingShangHeTu",
    revision="legacy-baseline-v1",
    weight_name="pytorch_lora_weights.safetensors",
)
pipe.fuse_lora(lora_scale=1.0)
```

For full handscroll generation, use the [project CLI](https://github.com/Lorrainnn/Berkeley_Along_the_River_During_the_Qingming_Festival#load-the-model-and-generate), which adds the control image, scene prompts, Canny ControlNet, and MultiDiffusion.

## Release and checkpoints

- File: `pytorch_lora_weights.safetensors`, Diffusers-format UNet adapter.
- Release tag: `legacy-baseline-v1`.
- Immutable adapter revision: `a5b034c7450df7c73a8aded7902b2acaf235d164`.
- SHA-256: `e0b71ce74129f2374ed8a9c924a6c26e31ddb77046d35ae9b43cc6c98c8d7c04`.

Load the base model, VAE, and ControlNet separately. Optimizer, scheduler, scaler, and RNG state are stored in the original local training checkpoints; use those complete directories to resume training.

## Quality and reproducibility

Training on a single aged scan with generic captions limits content-specific supervision. People, buildings, boats, and water/land boundaries can be ambiguous. The next priorities are prompt clarity, control-image quality, and local detail refinement.

CPU checks cover dataset, layout, processing, and website parity. GPU loading in the refactored environment and legacy optimizer resumption await validation. Historical model/dependency revisions and the original training code commit were not recorded.

## Sources and code

Training scan: [Alongtheriver QingMing.jpg](https://commons.wikimedia.org/wiki/File:Alongtheriver_QingMing.jpg), attributed to Zhang Zeduan and recorded as public domain in the original credits. See the project's [asset credits and upstream model terms](https://github.com/Lorrainnn/Berkeley_Along_the_River_During_the_Qingming_Festival/blob/main/docs/sharing_review.md).

[Refactored baseline code](https://github.com/Lorrainnn/Berkeley_Along_the_River_During_the_Qingming_Festival/tree/ad56bf84b4146d3d08e3cd3855779b79ad824931).
