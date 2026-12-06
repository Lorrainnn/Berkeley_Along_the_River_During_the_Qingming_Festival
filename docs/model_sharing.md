# Model weights and checkpoint sharing

## Existing inventory

The root adapter is byte-identical to checkpoint 1200, SHA-256:

`e0b71ce74129f2374ed8a9c924a6c26e31ddb77046d35ae9b43cc6c98c8d7c04`

It is 185,963,768 bytes with 1,120 FP32 UNet LoRA tensors. It is a Diffusers adapter, not a standalone SDXL/PEFT language model. It does not include tokenizer, base configuration, VAE, or ControlNet.

| Artifact | Purpose | Training state |
|---|---|---|
| Root adapter | Inference release, legacy-baseline-v1 | None |
| Checkpoint 400/800/1200 adapters | Intermediate model versions | Adapter alone is insufficient |
| Complete checkpoint directories | Possible optimizer resumption | Optimizer, scheduler, scaler, RNG pickle |
| TensorBoard and hparams | Historical evidence | Insufficient for exact restoration |

Run `python scripts/qingming.py checkpoints` for safe header/hash inventory. It never unpickles training state.

## Private repositories and versions

Proposed inference repository: `Lorrainnn/QingMingShangHeTu`. The project owner selected this repository. Team access is managed separately. Use immutable commit revisions and tags such as `legacy-baseline-v1` and later `quality-v2`. Include the adapter, model card, configuration, and provenance record; exclude base models and optimizer pickles.

Keep training states in the historical backup initially. If remote resumption is needed, use a separate private `<approved-owner>/berkeley-qingming-training-state` repository with complete checkpoint folders and exact environment/trainer records.

The owner-provided repository exists. No adapter upload or invitation has been completed: the cached credential was denied repository-settings access (HTTP 403), and the repository was still public at verification. Upload must wait for private visibility and sufficient write access. `python scripts/prepare_sharing.py` makes a local Git-ignored inference package with verified adapter copy, configuration, release metadata, and [draft model card](README-model-template.md). Code commit and model links remain explicitly unresolved.

## Loading without Drive

For a locally downloaded adapter, configure `paths.lora`. For an approved private Hub release:

```bash
hf auth login
python scripts/render_scroll.py --preview \
  --lora 'Lorrainnn/QingMingShangHeTu' \
  --lora-revision '<immutable-model-commit>' --output out/team-preview
```

This previews only. An approved run adds `--execute`; downloads additionally require `--allow-downloads`. Credentials stay outside source/configuration. The full renderer loads SDXL, VAE, and Canny ControlNet separately and also needs approved control/data assets.

## Training continuation

A new run uses a new LoRA unless `--resume` is explicit. Copy trusted checkpoint folders into a new run before testing continuation. The official trainer resolves checkpoint names inside its output directory; the wrapper enforces this relationship. Max steps is the final total optimizer target, not additional steps.

Loading an inference adapter does not restore optimizer/RNG state. Starting a fresh optimizer trajectory from adapter weights alone is a different operation and remains future work. Existing state files are present but exact legacy restoration is unverified because historical dependency/trainer revisions are missing. Only load trusted pickle state.

## Publication status

The reviewed code was pushed to the target GitHub repository at code commit `2f94713f3673c02d54ac54dcf1bf38398d472870`. Adapter upload is pending authentication/privacy setup; no model revision is advertised as downloadable.
