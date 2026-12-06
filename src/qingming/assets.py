"""Optional, explicitly authorized asset acquisition and CPU cutout preparation."""

import csv
import html
import json
import re
import time
from pathlib import Path
import urllib.parse
import urllib.request


def download_assets(source_map, paths, user_agent):
    if not user_agent or "example" in user_agent.lower():
        raise ValueError("Provide a descriptive User-Agent with your team's contact URL.")
    credits = []
    for item in json.loads(Path(source_map).read_text()):
        target = paths[item["directory"]] / item["filename"]
        if target.exists():
            raise FileExistsError(f"Refusing to replace existing asset: {target}. Use a fresh workspace.")
        params = {
            "action": "query",
            "titles": item["title"],
            "prop": "imageinfo",
            "iiprop": "url|extmetadata",
            "format": "json",
        }
        if item.get("width"):
            params["iiurlwidth"] = item["width"]
        url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
        with _request(url, user_agent) as response:
            page = next(iter(json.load(response)["query"]["pages"].values()))
        if "imageinfo" not in page:
            raise ValueError(f"Source not found: {item['title']}")
        info = page["imageinfo"][0]
        metadata = info.get("extmetadata", {})

        def clean(text):
            return re.sub(r"<[^>]+>", "", html.unescape(text or "")).strip()

        target.parent.mkdir(parents=True, exist_ok=True)
        image_url = info.get("thumburl") or info["url"]
        temporary = target.with_suffix(target.suffix + ".part")
        try:
            with _request(image_url, user_agent) as response, temporary.open("xb") as handle:
                while block := response.read(1024 * 1024):
                    handle.write(block)
            temporary.rename(target)
        finally:
            temporary.unlink(missing_ok=True)
        credits.append(
            dict(
                file=target.name,
                title=item["title"],
                author=clean(metadata.get("Artist", {}).get("value")),
                license=clean(metadata.get("LicenseShortName", {}).get("value")),
                page=info.get("descriptionurl", ""),
                url=image_url,
            )
        )
        time.sleep(3)
    paths["output"].mkdir(parents=True, exist_ok=True)
    with (paths["output"] / "credits.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "title", "author", "license", "page", "url"])
        writer.writeheader()
        writer.writerows(credits)


def _request(url, user_agent):
    import urllib.error

    for attempt in range(7):
        try:
            return urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": user_agent}), timeout=300
            )
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 6:
                raise
            delay = error.headers.get("Retry-After", "")
            time.sleep(int(delay) if delay.isdigit() else min(120, 5 * 2**attempt))
    raise RuntimeError("Download retries exhausted.")


def clean_landmarks(source, destination, *, remove_background=False, allow_downloads=False, crops=None):
    from PIL import Image, ImageOps
    from .config import require_new_directory

    destination = require_new_directory(destination)
    session = None
    if remove_background:
        import os
        import rembg

        weights = Path(os.environ.get("U2NET_HOME", str(Path.home() / ".u2net"))) / "u2net.onnx"
        if not allow_downloads and not weights.is_file():
            raise FileNotFoundError("Cache u2net.onnx first or explicitly allow downloads.")
        session = rembg.new_session("u2net", providers=["CPUExecutionProvider"])
    for path in sorted(Path(source).iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
        if crops and path.name in crops:
            left, top, right, bottom = crops[path.name]
            width, height = image.size
            image = image.crop(
                (int(left * width), int(top * height), int(right * width), int(bottom * height))
            )
        image.thumbnail((1600, 1600))
        result = rembg.remove(image, session=session) if remove_background else image.convert("RGBA")
        result.save(destination / (path.stem + ".png"))
