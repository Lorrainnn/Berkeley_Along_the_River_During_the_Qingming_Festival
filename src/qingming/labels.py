"""Historical English caption placement with explicit story state and local fonts."""

from pathlib import Path


def create_overlay(story, font_path=None, size=15):
    import io
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    PLACED, CHAPTERS, DISTRICTS = story["placed"], story["chapters"], story["districts"]
    ch_range, H, CREEK_Y = story["ranges"], story["height"], story["creek_y"]
    LABEL_SIZE = size
    DISTRICT_Y = {
        "Strawberry Canyon": 0.62,
        "Faculty Glade": 0.56,
        "Memorial Glade": 0.50,
        "Sproul Plaza": 0.72,
        "Telegraph Avenue": 0.90,
        "Eucalyptus Grove": 0.58,
    }

    def _label_font(size):
        if font_path:
            return ImageFont.truetype(io.BytesIO(Path(font_path).read_bytes()), size)
        return ImageFont.load_default(size=size)

    def label_items():
        items = [
            dict(
                name=p["name"].replace(" (Campanile)", ""),
                x=p["x_px"],
                y=max(14, (p["base"] - p["h"]) * H - 16),
            )
            for p in PLACED
        ]
        for ch in CHAPTERS:
            if "lon" not in ch:
                continue
            L, R = ch_range[ch["key"]]
            east, west = ch["lon"]

            def to_x(lon):
                return R - (east - lon) / (east - west) * (R - L)

            for d in DISTRICTS:
                if d["lon"][1] <= east and d["lon"][0] >= west:
                    xa, xb = (to_x(min(d["lon"][0], east)), to_x(max(d["lon"][1], west)))
                    items.append(dict(name=d["name"], x=(xa + xb) / 2, y=DISTRICT_Y.get(d["name"], 0.65) * H))
        L, R = ch_range["campus"]
        items.append(dict(name="Strawberry Creek", x=L + 0.12 * (R - L), y=CREEK_Y * H + 0.04 * H))
        return items

    def draw_labels(img, x_offset=0):
        im = Image.fromarray(img).convert("RGBA")
        over = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        f = _label_font(LABEL_SIZE)
        placed = []
        for it in sorted(label_items(), key=lambda t: t["x"]):
            x = it["x"] - x_offset
            if not 0 <= x < im.width:
                continue
            bw, bh = (d.textlength(it["name"], font=f) + 14, LABEL_SIZE + 9)
            for dy in (0, -bh - 4, bh + 4, -2 * bh - 8, 2 * bh + 8, -3 * bh - 12):
                bx = min(max(2, x - bw / 2), im.width - bw - 2)
                by = min(max(2, it["y"] + dy - bh / 2), im.height - bh - 2)
                box = (bx, by, bx + bw, by + bh)
                if all((box[2] < p[0] or box[0] > p[2] or box[3] < p[1] or (box[1] > p[3]) for p in placed)):
                    break
            placed.append(box)
            d.rectangle(box, fill=(238, 226, 198, 228), outline=(70, 52, 34, 255), width=1)
            d.text((bx + 7, by + 3), it["name"], font=f, fill=(48, 36, 24, 255))
        return over

    return draw_labels(np.zeros((H, story["width"], 3), dtype=np.uint8))
