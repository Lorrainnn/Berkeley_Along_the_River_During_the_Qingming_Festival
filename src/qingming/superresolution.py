"""Original overlapping-strip super-resolution math; caller owns model loading."""


def upscale(src, model, strip=256, pad=16, device="cuda"):
    import numpy as np
    import torch

    h, w, _ = src.shape
    s = model.scale
    up = np.zeros((h * s, w * s, 3), np.uint8)
    dt = torch.float16 if next(model.model.parameters()).dtype == torch.float16 else torch.float32
    for x in range(0, w, strip):
        a, b = (max(0, x - pad), min(w, x + strip + pad))
        n = min(strip, w - x)
        t = torch.from_numpy(np.ascontiguousarray(src[:, a:b])).to(device).to(dt).permute(2, 0, 1)[None] / 255
        y = (model(t).clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy() * 255 + 0.5).astype(np.uint8)
        up[:, x * s : (x + n) * s] = y[:, (x - a) * s : (x - a + n) * s]
    return up
