# Berkeley Along the River

A generative art project that paints a journey from the Berkeley Hills through campus to San Francisco as a long handscroll inspired by *Along the River During the Qingming Festival*. The goal is a clear, maintainable pipeline the team can run and improve, with an interactive website for the finished painting.

The initial baseline is **SDXL + style LoRA + Canny ControlNet + overlapping-window MultiDiffusion**. It generates a 16,384 × 768 image in 16 segments, read right to left. This is an image-generation project; no new training algorithm was introduced during refactoring.

## Status

- Trained LoRA, 400/800/1200-step checkpoints, full scrolls, previews, tiles, and the original website are preserved locally.
- Shared modules and CLI commands replace the notebook as the formal pipeline. Historical notebooks/scripts are archived locally.
- CPU checks verified baseline crop pixels, story/prompts, layout calculations, color processing, and website build outputs. GPU inference, adapter loading, and optimizer restoration have **not** been rerun.
- Code is published on GitHub. The inference adapter is published publicly at [Lorrainnn/QingMingShangHeTu](https://huggingface.co/Lorrainnn/QingMingShangHeTu), tag `legacy-baseline-v1`. The uploaded adapter SHA-256 matches the preserved original. See the model-sharing guide for an immutable revision and loading instructions.
- Existing numerical evaluation was not run historically. Comparisons now provide useful diagnostics and visual review, not a claim of improved quality.

See [baseline validation](docs/baseline.md), [model loading/sharing](docs/model_sharing.md), [quality priorities](docs/generation_quality.md), and [publication review](docs/sharing_review.md).

## Structure

```text
src/qingming/          Shared data, layout, generation, training, evaluation,
                      post-processing, and website functions
scripts/              Runnable CLI wrappers and local sharing preparation
configs/              Baseline settings, story, and source-image identities
notebooks/            Small shared-code exploration notebook
notebooks/original/   Historical snapshot; preserved locally and Git-ignored
website/              Existing template, scene metadata, and build wrapper
docs/                 Operation guides, baseline evidence, and next steps
tests/                CPU checks and baseline parity tests
```

The original local folders `source`, `dataset`, `landmarks`, `landmarks_clean`, `layout`, `lora`, and `out` remain in place and are Git-ignored. New outputs default to `out/refactored-baseline`; commands reject nonempty destinations. Keep historical assets intact.

## Environment

Use Python 3.11 as the starting point for a future GPU environment. Choose and install a compatible PyTorch/CUDA build for the actual machine before installing GPU extras. Do not install all optional dependencies by default.

CPU tools and tests:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/qingming.py --help
python -m pytest -q
```

Optional groups are `.[inference]`, `.[training]`, `.[upscale]`, and `.[cutouts]`. These are compatibility targets, not a recovered historical lockfile. GPU dependencies were not installed during refactoring. See [environment notes](docs/environments.md).

Run commands from the code checkout. No Drive mount is required. `--workspace /path/to/data-root` relocates data/cache paths; story metadata stays with the selected config. `--output` selects a new destination. Edit a copy of [baseline.json](configs/baseline.json) for parameter changes, keeping its `story` path relative to that config file.

## Use existing results

With approved local tiles, build the website on CPU:

```bash
python scripts/qingming.py website --tiles out/tiles --tiles-2x out/tiles_2x   --output .local/site-preview
python -m http.server 8000 --directory .local/site-preview
```

Open `http://localhost:8000`. This retains the original tile blend, hover cards, zoom, moving figures, water, trees, birds, and mist. It does not deploy the site. See [website instructions](website/README.md).

A fresh GitHub checkout will not include original result assets. Obtain a team-approved result bundle or generate them explicitly; no permanent bundle URL is available yet.

## Prepare data and layout

Place the approved scan at `source/qingming_song.jpg`, reference photos in `landmarks`, and reviewed cutouts in `landmarks_clean`. [Asset sources](configs/asset_sources.json) and [credits](docs/asset_credits.csv) record source identities. Optional acquisition is available through `download-assets --help`; it requires `--execute --allow-downloads` and a real contact User-Agent, and refuses existing files.

```bash
python scripts/prepare_data.py --output dataset-baseline-v1
python scripts/build_layout.py --output layout-baseline-v1
```

The existing scan is 38,414 × 1,800. Baseline preparation makes full-height, overlapping square crops, filters low-variation regions, and resizes to 1024². It yields 41 crops with one generic caption. Explicit source selection prevents accidental mixing of alternate/restored scans. Update `paths.dataset` and `paths.control` in a copied config to use new artifacts. `clean-landmarks --help` provides optional CPU background removal; U²-Net weights need separate download authorization.

## Load the model and generate

The existing adapter is `lora/pytorch_lora_weights.safetensors`, a Diffusers UNet LoRA rather than a full SDXL model. It needs the separately loaded base model, VAE, and ControlNet. For the public Hub release, use `--lora Lorrainnn/QingMingShangHeTu` and the immutable revision below. No token is required for public downloads; credentials for any future private releases must stay outside committed code. See [model loading](docs/model_sharing.md).

Review the published adapter configuration without loading models or allocating a GPU:

```bash
python scripts/render_scroll.py --preview --lora Lorrainnn/QingMingShangHeTu --lora-revision a5b034c7450df7c73a8aded7902b2acaf235d164 --output out/hub-preview-v1
```

This previews only. After compute/download approval, add `--execute --allow-downloads`. The complete renderer still requires a local control image and the separately loaded SDXL/VAE/ControlNet components.

Review local-adapter generation without loading models:

```bash
python scripts/render_scroll.py --preview --output out/preview-v1
```

Only after compute approval:

```bash
python scripts/render_scroll.py --preview --output out/preview-v1 --execute
python scripts/render_scroll.py --output out/full-v1 --execute
```

Downloads are disabled unless `--allow-downloads` is explicitly added. `--no-lora` explicitly requests a base-model comparison; missing local adapters otherwise fail. Preview uses segments 3–8 at 25 steps; full generation uses 30 steps. The baseline renderer targets CUDA/FP16. Each run saves raw/processed images and a resolved record; full generation also exports 16 tiles.

## Training

The wrapper uses the official Diffusers SDXL LoRA example, not a new training loop. It requires the reviewed v0.36.0 trainer and matching library; the expected script SHA-256 is in the config. This is a compatibility target, not the unknown historical revision.

```bash
# Preview only: no training or download.
python scripts/train_lora.py   --trainer /path/to/diffusers/examples/text_to_image/train_text_to_image_lora_sdxl.py   --output out/train-v1
```

An approved training run must add `--execute`; downloads require `--allow-downloads`. Defaults preserve rank 32, 1,200 steps, learning rate 1e-4, seed 42, FP16, batch size 1, accumulation 4, and 400-step checkpoints. New runs never default to overwriting the legacy LoRA.

For trusted resumption, copy a complete checkpoint into a new run directory, then use `--resume /new-run/checkpoint-400 --output /new-run`. Max steps is the final total target, not additional steps. Exact legacy optimizer restoration is unverified. Weights-only initialization for a new post-training trajectory remains future work.

## Post-processing and comparison

```bash
python scripts/qingming.py compose --image out/scroll.png   --overlay out/labels_overlay.png --output out/labeled-v1
python scripts/qingming.py labels --output out/labels-v1
python scripts/compare_results.py --before out/scroll_raw.png   --after out/scroll.png --output out/color-review-v1
```

The label command accepts `--font /path/to/font.ttf` and never downloads fonts. Use the existing overlay for exact historical appearance. `upscale --help` requires local Real-ESRGAN weights and explicit execution. The 50/50 texture-preserving blend happens in the website builder.

Comparisons require matching dimensions and coordinates. They save a crop sheet, seam diagnostics, and a human-review checklist. Compare raw to raw for model changes; color and upscale processing otherwise confound the result. Existing LoRA and dry-run previews cover different scenes and are not a controlled comparison.

## Collaboration and next steps

GitHub holds reviewed code/configuration/docs and approved small examples. Hugging Face holds the public baseline adapter; future releases can use the appropriate reviewed visibility. Savio is for future approved GPU work. Drive remains a historical backup until replacement sharing is verified.

Prioritize prompt budgeting, input/control quality, and local inference refinement before retraining. Data/caption improvements, region conditioning, and detail passes are [future work](docs/generation_quality.md). No Savio job or new training was run during this refactor.
