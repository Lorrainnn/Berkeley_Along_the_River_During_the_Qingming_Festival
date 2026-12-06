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

## Published inference release

- Model: [Lorrainnn/QingMingShangHeTu](https://huggingface.co/Lorrainnn/QingMingShangHeTu).
- Visibility: **public**, explicitly authorized by the project owner.
- Tag: `legacy-baseline-v1`.
- Immutable Hub commit: `a5b034c7450df7c73a8aded7902b2acaf235d164`.
- Associated code commit: `ad56bf84b4146d3d08e3cd3855779b79ad824931`.
- Contents: inference adapter, model card, baseline configuration, and release metadata, plus Hugging Face's `.gitattributes`.
- Verification: remote adapter LFS SHA-256 equals the preserved local adapter SHA-256 above.

No base-model weights, training images, intermediate adapters, optimizer states, or credentials were uploaded. Intermediate checkpoints and full training states remain preserved locally. The historical training code commit is unknown; the associated code commit identifies the portable refactored baseline, not the original training source.

## Load without Drive

The public model does not require a token. Review the operation first:

```bash
python scripts/render_scroll.py --preview --lora Lorrainnn/QingMingShangHeTu --lora-revision a5b034c7450df7c73a8aded7902b2acaf235d164 --output out/hub-preview-v1
```

An approved inference run adds `--execute`; model downloads additionally require `--allow-downloads`. Supply the local control image through the configuration or `--control`. The renderer loads SDXL, the VAE, and Canny ControlNet separately. Public availability of the adapter does not package the project's source photographs or control assets.

For local use, set `paths.lora` to the adapter directory. For future private model releases, authenticate through the local Hugging Face credential store; never place tokens in scripts, configurations, model cards, or Git history. Pin immutable model commits when reproducing an output rather than relying on the moving main branch.

## New training versus resumption

The training wrapper creates a new LoRA unless `--resume` is explicit. Copy complete trusted checkpoint directories into a new run before testing continuation. The official trainer resolves checkpoint names inside its output directory, and the wrapper enforces that relationship. Maximum steps is the final total optimizer target, not additional steps.

Loading this published inference adapter does not restore optimizer, scheduler, scaler, or RNG state. Starting a new optimizer trajectory from adapter weights alone is a different operation and remains future work. Exact legacy state compatibility is unverified because original dependency/trainer revisions are missing. Only load trusted pickle state. Keep optimizer-resumable states separately from inference releases.

## Release permissions

The owner explicitly authorized this public adapter upload. No project/model license was invented. Review the SDXL derivative terms and other applicable source terms before further redistribution. See [publication review](sharing_review.md). GPU adapter loading and generation were not executed as part of publication.
