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

**Local release draft. This model has not been uploaded. Keep the eventual repository private until the team approves distribution, namespace, membership, and applicable license terms.** No model license is asserted by this draft.

## Contents and intended use

`pytorch_lora_weights.safetensors` contains Diffusers-format SDXL UNet LoRA weights. It is not a standalone model, not a Canny ControlNet, and not an optimizer-resumable checkpoint. The release metadata records its SHA-256 and training settings.

- Base: `stabilityai/stable-diffusion-xl-base-1.0`.
- VAE used during training and inference: `madebyollin/sdxl-vae-fp16-fix`.
- Rank: 32; seed: 42; 1,200 steps; learning rate: 1e-4; FP16; batch size 1 with accumulation 4.
- Training input: 41 overlapping crops of a single Song painting scan, resized to 1024 square pixels. All captions are identical and contain `qmsht style`.
- Training script: historical unpinned Diffusers SDXL text-to-image LoRA example. The exact historical commit is unknown.
- Text encoders were not trained. The root adapter is byte-identical to checkpoint 1200.

## Loading

After access is approved, authenticate using `hf auth login` outside source code. Replace the repository and revision placeholders with the real private model repository and immutable commit SHA.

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
    revision="<immutable-model-commit>",
    weight_name="pytorch_lora_weights.safetensors",
)
pipe.fuse_lora(lora_scale=1.0)
```

This example downloads model components and allocates GPU memory when executed. It was not executed during refactoring. Full panorama generation also requires the project's Canny ControlNet, layout, prompts, and MultiDiffusion implementation; use the GitHub CLI instructions rather than treating the simple pipeline above as the full project.

## Limitations

The adapter learns an aged scan, has limited content-specific supervision, and can produce ambiguous people, structures, and water/land relationships. Saved output exists, but no historical controlled quantitative quality comparison was found. CLIP similarity alone does not establish artistic fidelity. Base-model and dependency revisions were not saved. Inference loading in the refactored environment and exact optimizer resumption remain unverified.

## Further training and resumption

Loading this adapter for inference does not restore optimizer, scheduler, scaler, or RNG state. Intermediate legacy checkpoints are managed separately. The current training wrapper supports explicit checkpoint resumption through the official trainer; it does not add a new weights-only post-training algorithm. Validate legacy state compatibility in a separately approved run before relying on exact continuation.

## Provenance and sharing

Source scan: `File:Alongtheriver QingMing.jpg`, attributed to Zhang Zeduan and recorded as public domain in the original credits. Review source rights and base-model derivative terms before distribution. No base-model weights, source photographs, or training-state pickle files are included in the inference package. The code repository and commit must be filled in after the first approved code release; do not invent a historical commit.
