# Assets and attribution

## Published repositories

- [GitHub](https://github.com/Lorrainnn/Berkeley_Along_the_River_During_the_Qingming_Festival): modules, CLI scripts, configurations, documentation, tests, and website source.
- [Hugging Face](https://huggingface.co/Lorrainnn/QingMingShangHeTu): public inference adapter, baseline configuration, release metadata, and model card; tag `legacy-baseline-v1`.

Original datasets, photographs, generated images, intermediate checkpoints, training states, and the built website are preserved locally. See [model sharing](model_sharing.md) for the checkpoint inventory and loading instructions.

## Asset sources

| Material | Source or terms |
|---|---|
| Song painting scan | Zhang Zeduan; public domain in the original credits |
| Landmark photographs | Per-image CC BY, CC BY-SA, CC0, or public-domain records |
| Cutouts and control map | Derived from landmark photographs |
| Generated scroll and sprites | Baseline pipeline output |
| EBGaramond font binary | License file absent from the archive; binary excluded from code release |
| SDXL and Canny ControlNet | OpenRAIL++ model terms; loaded separately |
| FP16-fix VAE | MIT; loaded separately |
| Style LoRA | Project-trained adapter, published on Hugging Face |

Per-image attribution is recorded in [asset_credits.csv](asset_credits.csv). The website footer references a credits file absent from the built output; include these credits with a deployment.

Upstream sources: [painting](https://commons.wikimedia.org/wiki/File:Alongtheriver_QingMing.jpg), [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0), [ControlNet](https://huggingface.co/diffusers/controlnet-canny-sdxl-1.0), and [VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix).

The project has not selected a code or adapter license.
