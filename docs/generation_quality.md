# Practical generation-quality priorities

The goal is a better painting and a usable workflow. Keep a few fixed difficult crops and brief visual reviews instead of building a research framework. The causes below are hypotheses grounded in code and user observations, not proven diagnoses.

| Problem | Pipeline evidence | First next step | Training needed? |
|---|---|---|---|
| Blurry figures, boats, architecture | Training crops are reduced from 1800² to 1024²; output is 768 pixels high | Review raw 1× crops before judging upscale blur; try local inference refinement | Not initially |
| Objects merge or become malformed | One generic caption for all crops; tiny objects; prompt truncation | Shorten prompts and prioritize required objects; inspect difficult local renders | Not initially; caption/data changes need fine-tuning |
| Boats/buildings appear in unsuitable regions | Control map contains edges and faint guides, not semantic masks | Review cutouts and placement; consider region-conditioned inference | No new training required for an initial prototype |
| Landmarks are weak | Missing MLK photographic control; imperfect silhouettes and resized edges | Improve input/control quality before globally increasing ControlNet strength | Not necessarily |
| Local quality varies across a continuous scroll | Window overlap improves continuity, not object completeness or long-range semantics | Inspect window interiors and overlap areas separately | Not necessarily |
| Palette/texture versus clarity | LoRA learned an aged scan; color and ESRGAN passes alter presentation | Compare raw/processed outputs independently | No for presentation changes; yes for restored-data fine-tuning |

## Priority 1: inference and inputs

Choose matching crops around campus3, campus5, the bridge, and waterfront. Keep scene coverage, seed, and raw/processed status explicit. Existing dry-run and LoRA previews are not matched comparisons.

Inspect actual text truncation and move essential content into the available prompt budget. Review landmark cutouts and edge maps. Compare a few approved LoRA/ControlNet/guidance values on one scene when a concrete visual question justifies it. Inspect the website's 50/50 blend at actual display scale: super-resolution can sharpen edges but cannot reliably reconstruct missing object structure.

## Priority 2: targeted structural refinement

Region-conditioned window generation and landmark repainting are plausible inference improvements, not implemented features. Test one difficult area before regenerating the whole scroll. Compare object-region violations, recognizable structure, artistic texture, and composition drift. A high-resolution detail pass can invent details or move the composition.

The historical task note's denoising-strength arithmetic must be checked against actual img2img timestep conventions; it is not a certified recipe.

## Priority 3: data and LoRA

If inference controls cannot resolve persistent ambiguity, create a new explicit dataset version. Review full-resolution crop quality, filter empty regions, and add content-specific captions. Preserve original scan/captions as baseline. Evaluate scan restoration separately from caption changes when practical. Avoid random splits of overlapping neighboring crops if using a held-out check.

More steps or higher rank are not automatic quality improvements. Give each approved training run a visual acceptance goal and a limited budget.

## Longer term

Only consider diffusion-specific preference/reward training if simpler changes plateau and reliable human judgments exist. CLIP or sharpness rewards alone can favor unwanted artifacts or damage style. LLM SFT/GRPO and RL are not project requirements.

## Review mechanism

Use the comparison CLI for same-coordinate crop sheets and a short checklist: clarity, recognizable structure, correct object category, plausible placement, landmark identity, continuity, and texture. Pixel MAE measures change, not improvement. Seam scores measure boundary gradients, not all perceptual seams. Real edges can raise them and smooth errors can lower them. CLIP evaluation is not a default dependency because it requires another model and mixes content with style. No metric replaces team visual review.
