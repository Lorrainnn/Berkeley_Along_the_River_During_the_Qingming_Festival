# Baseline preservation and validation

## Implementation generations

- **Original:** byte-preserved notebook/scripts in `notebooks/original`, excluded from public tracking pending ownership/metadata review. Historical files retain their original language, paths, and outputs as evidence; new code/docs are English.
- **Refactored baseline v1:** shared modules and baseline config. No new training algorithm or quality enhancement is claimed.
- **Future variants:** separate configurations/output/model versions. Scan restoration, semantic region conditioning, diffusion detail passes, and reward training are planned rather than implemented.

`baseline_files.json` records sizes and hashes for preserved artifacts and relocated archives. Data, LoRA, checkpoints, output images, and the original built website remain intact.

## Recovered settings and gaps

Training uses SDXL base 1.0, the FP16-fix VAE, rank 32, 1e-4 learning rate, seed 42, batch size 1, accumulation 4, FP16, gradient checkpointing, 8-bit Adam, 1,200 steps, constant scheduling, no warmup, and 400-step checkpoint spacing. Text encoders were not trained. TensorBoard contains 1,200 loss scalars over approximately 6,520 seconds. Loss does not establish visual quality.

The scan is 38,414 × 1,800. Forty-one full-height overlapping crops were resized to 1024² and given identical captions. Generation uses 1024 × 768 segments, 61 full-scroll windows, latent width 128, stride 32, Euler scheduling, seed 280, LoRA 1.0, ControlNet 0.7, guidance 7.0, and 30 steps. Preview segments 3–8 use 25 steps.

Prompt order, embedding order, FP32 noise accumulation, taper floor 0.05, scheduler stepping, VAE decoding, and color processing were preserved. The exact historical Diffusers commit, training-script bytes, model revisions, environment lock, and Git commit are unknown. Refactored v0.36.0 is a reviewed compatibility target, not a recovered historical environment.

## Intentional operational changes

Inputs/outputs are explicit and protected against replacement. Dataset sources are an explicit list. Missing LoRA weights fail unless no-LoRA mode is requested. Training/inference default to previews; model downloads default to disabled. No automatic package installs or cloud uploads remain in active modules. Colab mounting and GPU release stay in the archive. Formal generation no longer depends on notebook state.

Experimental generated sprites and parallax logic remain archived; the working website uses crops from the painting. Historical caption scripts are consolidated into shared caption functions, and old root filenames are explicit CLI wrappers.

## Validation evidence

CPU checks used Python 3.15.2, NumPy 2.5.5, Pillow 13.0.0, OpenCV-headless 5.1.0.95, pytest 9.2.0, and Ruff 0.17.6. This is not a GPU training recommendation.

- Original versus refactored story coordinates and prompts match.
- Canny layout and color operations match pixel-for-pixel against original code under the same CPU environment.
- All 41 generated metadata rows and decoded crop pixels match the preserved dataset: mean/max pixel MAE 0.
- All 28 website files match a fresh original-builder run byte-for-byte under the same environment.
- Historical hashes were checked after CPU validation.
- Tests cover window coverage, story direction, output protection, metadata validity, comparison errors, and no-execution CLI previews.

Private historical tests skip when archives are unavailable. Website parity is a build comparison, not browser screenshot validation. SDXL numeric execution, model loading, optimizer restoration, and GPU dependency compatibility remain unverified. Different kernels/packages can alter GPU pixels even with equivalent source math.

A local browser smoke check opened the page, paused animation, invoked zoom-in, and opened the Lawrence Hall of Science card. This is not an exhaustive cross-browser audit.
