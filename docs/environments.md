# Environments and future Savio use

## Dependencies

Core CPU utilities need NumPy, Pillow, and headless OpenCV. Python 3.15.2 was used for local CPU validation; Python 3.11 is the suggested starting point for a future GPU environment, subject to the chosen PyTorch/CUDA stack.

Optional groups in `pyproject.toml` separate inference, training, cutouts, super-resolution, and development. GPU groups are bounded starting requirements, not validated locks. After a GPU smoke run, capture exact package versions, Python/CUDA, GPU, model revisions, and trainer hash alongside the run.

## Trainer source

Obtain the official `huggingface/diffusers` v0.36.0 source from its release tag. Use `examples/text_to_image/train_text_to_image_lora_sdxl.py` with the matching Diffusers library. Its reviewed SHA-256 is in the configuration; actual execution rejects an unexpected file/version. The wrapper does not fetch or execute remote training code automatically.

This trainer uses attention adapters and supports the preserved arguments, but is not the unknown historical revision. It shares one revision argument across model components; independently pinned VAE snapshots should be supplied as local paths rather than pretending a separate VAE revision is forwarded.

## Local machines and Colab

Core modules have no Drive mounting or notebook magic. Mount storage externally if using Colab and set `--workspace` appropriately. The original Colab runtime-release cell is archived.

## Future Savio workflow

The launcher fixes single-process training to preserve original batch semantics. Slurm-compatible CLI execution is provided, but distributed expansion and GPU compatibility are unverified. Confirm current allocation/account, partition, GPU, memory, time, modules, network, and storage policies using [Berkeley Research IT](https://docs-research-it.berkeley.edu/services/high-performance-computing/user-guide/running-your-jobs/). Do not train on login nodes.

Keep code in a checkout, stage data/cache on cluster storage, and archive important state durably. `--workspace` relocates data; `paths.cache` and `--output` control cache/run placement. Pre-stage models for offline nodes.

Slurm script outline:

```bash
#!/bin/bash
# Add site-specific SBATCH directives before use.
set -euo pipefail
cd '<code-checkout>'
source '<validated-environment>/bin/activate'
python scripts/train_lora.py \
  --config configs/baseline.json \
  --workspace '<data-root>' \
  --trainer '<diffusers-source>/examples/text_to_image/train_text_to_image_lora_sdxl.py' \
  --output '<new-run-directory>'
# Add --execute to run training.
```

Training records config, package versions, trainer/metadata hashes, and arguments. Pin data and code versions before important runs.
