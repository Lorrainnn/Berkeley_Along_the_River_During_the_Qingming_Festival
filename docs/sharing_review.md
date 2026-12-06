# Publication and sharing review

## Current state

Target: `Lorrainnn/Berkeley_Along_the_River_During_the_Qingming_Festival`, public and empty at inspection. The project owner authorized publishing the reviewed code and uploading the adapter to Lorrainnn/QingMingShangHeTu. Model visibility defaults to private. Raw data, generated samples, training states, and website deployment remain excluded.

The candidate code manifest includes source, CLI wrappers, configurations, English documentation, CPU tests, the small exploration notebook, and website source. It excludes historical notebook outputs/widgets, archived scripts, raw/processed inputs, datasets, weights, state, result images, built site, environments, and caches.

## Ownership and assets

No project code license has been declared. The historical notebook references `LuQilin6/CS280A-Final-Project` in its User-Agent; that repository had no declared license when inspected. This is a provenance lead, not proof of copying or permission. Confirm contributor ownership and the intended license before public release. No license was invented for the team.

| Material | Evidence | Current treatment |
|---|---|---|
| Song painting scan | Original credits identify Zhang Zeduan/public domain | Local preservation; source provenance review before redistribution |
| Landmark photos | CC BY, CC BY-SA, CC0, public-domain entries | Exclude raw images from initial code release |
| Cutouts and control map | Photo derivatives | Preserve locally; review attribution/share-alike treatment |
| Generated scroll/sprites | Pipeline outputs | Optional small local samples, pending public approval |
| EBGaramond font | No bundled license evidence | Exclude binary; explicit local/default font instead |
| SDXL and ControlNet | Model cards list OpenRAIL++ | Load separately; review derivative terms for LoRA sharing |
| FP16-fix VAE | Model card lists MIT | Load separately; no base weights packaged |
| LoRA | Existing training records and safetensors inventory | Private inference package; namespace/access/license pending |
| Optimizer/RNG state | Legacy pickle-based state | Preserve privately and separately |

References: [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0), [ControlNet](https://huggingface.co/diffusers/controlnet-canny-sdxl-1.0), [VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix), [painting source](https://commons.wikimedia.org/wiki/File:Alongtheriver_QingMing.jpg). These are review inputs, not legal clearance. Per-image records are in `asset_credits.csv`.

The original website footer references credits not copied into its built output. Resolve attribution packaging before public deployment. The preserved baseline was not modified to imply clearance.

## Release authorization and remaining exclusions

1. Confirm team permission and a code license.
2. Approve the concrete public file manifest and any selected visual samples.
3. Select a real private Hugging Face namespace and access arrangement.
4. Approve the adapter package and decide whether remote training-state storage is needed.

The sharing script reports common credential-pattern matches and machine-path locations without printing secret values, hashes candidate files, and verifies the copied inference adapter. This is not an exhaustive secret audit. Local Git setup does not change the remote. No pushes, cloud model repositories, collaborator invitations, or deployments occur automatically.

The owner subsequently instructed GitHub publication and selected `Lorrainnn/QingMingShangHeTu` for the adapter. This authorizes the reviewed code-only file set and private inference package; it does not assign a project license or authorize excluded source assets, optional samples, training state, or website deployment. No license is asserted by this release.

## Execution status

The reviewed 51-file code/documentation set was committed and pushed to GitHub with the owner's explicit authorization. Raw/processed data, image examples, optimizer state, model weights, and built website were excluded. The selected Hugging Face repository is `Lorrainnn/QingMingShangHeTu`; the cached token was denied settings access, so no adapter upload occurred. Private visibility and write access must be verified first.

## Completed model release

The owner subsequently authorized public visibility. The inference-only package was uploaded to `Lorrainnn/QingMingShangHeTu` at Hub commit `a5b034c7450df7c73a8aded7902b2acaf235d164` and tagged `legacy-baseline-v1`. Remote SHA-256 verification passed. The earlier cached-token/settings failure did not upload any model data; it was resolved using an owner-supplied write credential through hidden, ephemeral terminal input. Credentials were not written to source, configuration, model metadata, or Git history. Intermediate checkpoints, optimizer state, source assets, optional image examples, and website deployment remain excluded.
