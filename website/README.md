# Website presentation

The original interactive handscroll viewer is preserved. Its template, scene metadata, sprite crops, tile blend, and animation settings are unchanged. The portable builder takes explicit inputs and does not execute on import.

From the checkout:

```bash
python scripts/qingming.py website --tiles out/tiles --tiles-2x out/tiles_2x   --output .local/site-preview
python -m http.server 8000 --directory .local/site-preview
```

Alternatively use `python website/build_site.py /path/to/data-root --output /new/site-directory`. Destinations must be empty. No command uploads or deploys the page.

Inputs are 16 story-order JPEG tiles at 1024 × 768 and 2048 × 1536, plus `site_data.json` and `index.tpl.html`. The builder blends super-resolution and Lanczos tiles 50/50, extracts 11 sprite images, and writes 22 movers, 16 trees, eight water regions, birds, and mist. Tile zero appears at the right end.

Edit hover boxes/card text in `site_data.json`; animation and sprite geometry live in `src/qingming/presentation.py`. These are hand-tuned for the baseline painting and need visual review after changing its content. The existing `website/site` remains preserved locally and Git-ignored.

CPU validation matched all 28 outputs against a fresh build using the archived original builder. This does not certify browser behavior. The page still requests Google Fonts, so offline typography may differ.

The original footer references a project credits file that is not bundled in the built page. Package or link approved per-image attribution and review derivative requirements before deployment; see [sharing review](../docs/sharing_review.md). Public deployment remains pending approval.

A local browser smoke check opened the page, paused animation, invoked zoom-in, and opened the Lawrence Hall of Science card. This is not an exhaustive cross-browser audit.
