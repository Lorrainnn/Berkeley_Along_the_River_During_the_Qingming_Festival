"""Canny landmark layout extracted from notebook cell 14."""


def build_control(story, paths):
    import pathlib
    import cv2
    import numpy as np
    from PIL import Image

    W, H, SEG_W = story["width"], story["height"], story["segment_width"]
    SEGMENTS, PLACED = story["segments"], story["placed"]
    N = len(SEGMENTS)

    def seg_left(i):
        return (N - 1 - i) * SEG_W

    xs = np.arange(W)
    centers = np.array([seg_left(i) + SEG_W / 2 for i in range(N)])
    srt = np.argsort(centers)

    def profile(vals, sigma=300):
        raw = np.interp(xs, centers[srt], np.asarray(vals, float)[srt])
        k = np.exp(-0.5 * (np.arange(-3 * sigma, 3 * sigma + 1) / sigma) ** 2)
        k /= k.sum()
        return np.convolve(np.pad(raw, 3 * sigma, mode="edge"), k, mode="valid")

    water_top = profile([s["water"][0] for s in SEGMENTS]) * H + 4 * np.sin(xs / 210)
    hill_y = (0.20 + 0.05 * np.sin(xs / 900) + 0.025 * np.sin(xs / 330 + 1)) * H

    ctrl = np.zeros((H, W), np.uint8)

    def guide(ys, val=170, th=2):
        pts = np.ascontiguousarray(np.stack([xs, np.clip(ys, -10, H + 10)], 1)[::4].astype(np.int32)).reshape(
            -1, 1, 2
        )
        cv2.polylines(ctrl, [pts], False, val, th)

    guide(hill_y, 110, 1)
    guide(
        water_top, 110, 1
    )  # faint guides only; no bottom bank line, so the foreground fills with crowds and boats

    def load_landmark(fname):
        # Prefer the background-removed cutout from Step 0; fall back to the raw photo.
        c = paths["landmarks_clean"] / (pathlib.Path(fname).stem + ".png")
        if c.exists():
            rgba = np.array(Image.open(c).convert("RGBA"))
            rgb = rgba[..., :3].copy()
            rgb[rgba[..., 3] < 128] = 255
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), rgba[..., 3]
        f = paths["landmarks"] / fname
        return (cv2.imread(str(f)), None) if f.exists() else (None, None)

    def landmark_edges(im, alpha, target_h):
        g = cv2.bilateralFilter(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 9, 60, 60)
        e = cv2.Canny(g, 80, 180)
        if alpha is not None:
            m = (alpha >= 128).astype(np.uint8)
            e[cv2.erode(m, np.ones((5, 5), np.uint8)) == 0] = 0  # drop edges outside the building
            e = np.maximum(e, cv2.Canny(m * 255, 50, 150))  # keep its silhouette outline
        if not e.any():
            return np.zeros((max(1, int(target_h)), 1), np.uint8)
        ys_, xs_ = np.nonzero(e)
        e = e[ys_.min() : ys_.max() + 1, xs_.min() : xs_.max() + 1]  # crop to the edge bounding box
        scale = target_h / e.shape[0]
        e = cv2.resize(
            e, (max(1, int(e.shape[1] * scale)), max(1, int(target_h))), interpolation=cv2.INTER_AREA
        )
        return (e > 40).astype(np.uint8) * 255

    # Far (north) landmarks first; each nearer one clears the edges behind its own silhouette, like real occlusion.
    for p in sorted(PLACED, key=lambda p: p["base"]):
        im, alpha = load_landmark(p["file"])
        if im is None:
            continue
        e = landmark_edges(im, alpha, p["h"] * H)
        if e.shape[1] > 1.4 * SEG_W:
            e = cv2.resize(e, (int(1.4 * SEG_W), max(1, int(e.shape[0] * 1.4 * SEG_W / e.shape[1]))))
        eh, ew = e.shape
        hull = np.zeros_like(e)
        pts = cv2.findNonZero(e)
        if pts is not None:
            cv2.fillPoly(hull, [cv2.convexHull(pts)], 255)
        x0 = int(p["x_px"] - ew / 2)
        y1 = int(p["base"] * H)
        y0 = y1 - eh
        xa, xb, ya = max(0, x0), min(W, x0 + ew), max(0, y0)
        if xb <= xa or y1 <= ya:
            continue
        sub_e, sub_h = e[ya - y0 :, xa - x0 : xb - x0], hull[ya - y0 :, xa - x0 : xb - x0]
        region = ctrl[ya:y1, xa:xb]
        region[sub_h > 0] = 0
        ctrl[ya:y1, xa:xb] = np.maximum(region, sub_e)

    control = np.stack([ctrl] * 3, -1)
    return control
