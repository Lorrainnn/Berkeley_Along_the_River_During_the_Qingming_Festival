"""Existing static website build, with explicit input and output directories."""


def build_site(tiles_dir, tiles_2x_dir, web_dir, destination):
    import json
    from pathlib import Path
    import numpy as np
    from PIL import Image

    WEB, SITE = Path(web_dir), Path(destination)
    data = json.loads((WEB / "site_data.json").read_text(encoding="utf-8"))
    KEYS, NSEG, TW, _TH = data["keys"], len(data["keys"]), 1024, 768

    def name(i):
        return f"{i:02d}_{KEYS[i]}.jpg"

    def seg(i):
        return (NSEG - 1 - i) * TW  # image x of a tile's left edge (tile 0 is the right end)

    # 1. Tiles: Real-ESRGAN 2x blended 50/50 with a plain Lanczos 2x, which keeps crisp lines and the silk grain.
    (SITE / "tiles").mkdir(parents=True, exist_ok=True)
    for i in range(NSEG):
        e = Image.open(Path(tiles_2x_dir) / name(i)).convert("RGB")
        resized = Image.open(Path(tiles_dir) / name(i)).convert("RGB").resize(e.size, Image.LANCZOS)
        Image.blend(resized, e, 0.5).save(
            SITE / "tiles" / name(i), quality=86, optimize=True, progressive=True
        )
    print("tiles done")

    # 2. Sprites cut from the painting itself (tile, box in 1x tile coords). The silk is normalised to white,
    #    so on the page (multiply blending) only the ink and washes show.
    SPRITES = {
        "boat_sail": (12, 668, 572, 1004, 662),
        "boat_barge": (11, 328, 476, 702, 548),
        "boat_small": (11, 92, 66, 266, 138),
        "walker_a": (5, 462, 368, 512, 454),
        "walker_b": (5, 541, 446, 597, 532),
        "cyclist_a": (5, 523, 333, 592, 417),
        "cyclist_c": (7, 733, 148, 797, 200),
        "ox": (3, 462, 380, 538, 440),
        "carriers": (3, 85, 330, 175, 408),
        "walkers_pair": (3, 678, 450, 764, 508),
        "horses": (5, 338, 24, 458, 70),
    }
    (SITE / "sprites").mkdir(exist_ok=True)
    smeta = {}
    for sname, (i, x0, y0, x1, y1) in SPRITES.items():
        im = np.asarray(Image.open(SITE / "tiles" / name(i)).convert("RGB")).astype(np.float32)
        p = 10
        X0, Y0, X1, Y1 = max(0, 2 * x0 - p), max(0, 2 * y0 - p), 2 * x1 + p, 2 * y1 + p
        bx0, by0 = max(0, X0 - 60), max(0, Y0 - 60)
        big = im[by0 : Y1 + 60, bx0 : X1 + 60]
        ring = np.ones(big.shape[:2], bool)
        ring[Y0 - by0 : Y1 - by0, X0 - bx0 : X1 - bx0] = False
        silk = np.median(big[ring], 0)  # silk colour around the crop
        c = im[Y0:Y1, X0:X1]
        dark = 255 - np.clip(c / np.maximum(silk[None, None], 1) * 255, 0, 255)
        dark = np.clip(dark * 1.25, 0, 255) * np.clip((dark.mean(-1, keepdims=True) - 22) / 30, 0, 1)
        h, w = dark.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        edge = np.minimum.reduce([xx, w - 1 - xx, yy, h - 1 - yy]).astype(np.float32)
        out = 255 - dark * np.clip(edge / 12, 0, 1)[..., None]  # feather the crop borders
        Image.fromarray(out.astype(np.uint8)).save(SITE / "sprites" / f"{sname}.jpg", quality=88)
        smeta[sname] = (w, h)
    print("sprites done")

    # 3. Motion. movers: sprite, tile, baseline y, x from, x to, scale, seconds, kind
    MOVERS = [
        ("walker_a", 3, 470, 230, 640, 1, 44, "walk"),
        ("ox", 3, 442, 650, 300, 1, 60, "walk"),
        ("walkers_pair", 3, 506, 300, 700, 1, 52, "walk"),
        ("carriers", 3, 412, 130, 420, 1, 40, "walk"),
        ("cyclist_a", 5, 522, 455, 575, 1, 16, "ride"),
        ("cyclist_c", 7, 200, 560, 900, 1, 26, "ride"),
        ("boat_small", 7, 575, 80, 820, 0.8, 75, "boat"),
        ("boat_sail", 12, 565, 30, 560, 0.7, 90, "boat"),
        ("boat_barge", 13, 738, 980, 470, 0.8, 95, "boat"),
        ("walker_b", 0, 548, 880, 600, 1, 38, "walk"),
        ("walkers_pair", 0, 470, 330, 520, 0.9, 46, "walk"),
        ("horses", 1, 520, 120, 520, 0.9, 58, "walk"),
        ("cyclist_a", 10, 505, 30, 300, 1, 22, "ride"),
        ("ox", 10, 735, 700, 420, 1, 64, "walk"),
        ("walker_a", 9, 520, 200, 700, 1, 50, "walk"),
        ("cyclist_c", 8, 560, 650, 250, 1, 30, "ride"),
        ("carriers", 6, 520, 300, 650, 1, 46, "walk"),
        ("boat_small", 15, 500, 300, 700, 0.7, 80, "boat"),
        ("boat_sail", 15, 470, 950, 620, 0.5, 85, "boat"),
        ("boat_small", 14, 700, 790, 1000, 0.6, 55, "boat"),
        ("boat_small", 12, 545, 420, 80, 0.6, 70, "boat"),
        ("boat_sail", 11, 560, 60, 330, 0.5, 75, "boat"),
    ]
    WATER = [
        (7, 0, 450, 1024, 768),
        (11, 0, 410, 720, 560),
        (12, 0, 470, 1024, 768),
        (13, 0, 470, 1024, 768),
        (14, 770, 480, 1024, 768),
        (15, 0, 250, 1024, 500),
        (12, 0, 150, 1024, 260),
        (4, 0, 480, 620, 768),
    ]  # rippling water
    TREES = [
        (0, 410, 230, 640, 430),
        (0, 770, 120, 1024, 340),
        (0, 160, 160, 290, 325),
        (0, 840, 490, 1024, 768),
        (3, 40, 140, 300, 335),
        (3, 560, 170, 770, 325),
        (3, 230, 440, 640, 720),
        (5, 690, 250, 1024, 470),
        (7, 790, 40, 905, 160),
        (10, 0, 520, 300, 768),
        (14, 330, 520, 570, 750),
        (15, 600, 560, 960, 768),
        (1, 100, 150, 450, 420),
        (1, 600, 150, 950, 420),
        (2, 0, 560, 300, 768),
        (4, 720, 40, 1000, 330),
    ]  # swaying canopies
    BIRDS = [
        (12, 40, 900, 100, 38),
        (15, 30, 1000, 200, 44),
        (0, 50, 100, 900, 50),
        (13, 45, 800, 150, 40),
        (11, 30, 200, 900, 46),
    ]
    MIST = [(0, 140, 220), (1, 120, 240), (15, 60, 240), (14, 40, 160)]

    movers = []
    for sname, i, y, a, b, sc, dur, kind in MOVERS:
        w, h = smeta[sname][0] / 2 * sc, smeta[sname][1] / 2 * sc
        movers.append(
            dict(
                src=f"sprites/{sname}.jpg",
                x=seg(i) + min(a, b),
                y=y - h,
                w=round(w, 1),
                h=round(h, 1),
                dist=abs(b - a),
                rev=b < a,
                dur=dur,
                kind=kind,
            )
        )

    def box(t):
        return dict(tile=t[0], x=seg(t[0]) + t[1], y=t[2], w=t[3] - t[1], h=t[4] - t[2], tx=t[1], ty=t[2])

    data.update(
        movers=movers,
        water=[box(t) for t in WATER],
        trees=[box(t) for t in TREES],
        birds=[dict(x=seg(i) + a, y=y, dist=b - a, dur=d) for i, y, a, b, d in BIRDS],
        mist=[dict(x=seg(i), y=y, w=TW, h=h) for i, y, h in MIST],
    )

    # 4. Page: the template with all data inlined.
    html = (
        open(WEB / "index.tpl.html", encoding="utf-8")
        .read()
        .replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
    )
    (SITE / "index.html").write_text(html, encoding="utf-8")
    print(
        f"Built {SITE}/index.html with {len(movers)} moving figures, {len(TREES)} trees, {len(WATER)} water areas."
    )
    return SITE
