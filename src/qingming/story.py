"""Map-based story placement shared by layout, generation, and notebooks."""

import copy
import json
from pathlib import Path


def build_story(filename, segment_width=1024, height=768):
    data = copy.deepcopy(json.loads(Path(filename).read_text(encoding="utf-8")))
    chapters, landmarks, districts = data["chapters"], data["landmarks"], data["districts"]
    count = sum(chapter["n"] for chapter in chapters)
    width = count * segment_width

    def latitude_y(latitude):
        value = 0.32 + (37.8770 - latitude) / (37.8770 - 37.8680) * (0.76 - 0.32)
        return float(min(0.82, max(0.26, value)))

    creek_y = latitude_y(37.8713)

    def segment_at(x):
        return count - 1 - int(x // segment_width)

    segments, ranges, placed = [], {}, []
    k = 0
    for chapter in chapters:
        first = k
        for j in range(chapter["n"]):
            segments.append(
                dict(
                    key=chapter["key"] + (str(j) if chapter["n"] > 1 else ""),
                    title=chapter["title"],
                    chapter=chapter["key"],
                    landmarks=[],
                    extra=[],
                    water=(creek_y - 0.02, creek_y + 0.02)
                    if chapter["water"] == "creek"
                    else chapter["water"],
                )
            )
            k += 1
        ranges[chapter["key"]] = ((count - k) * segment_width, (count - first) * segment_width)
    for chapter in chapters:
        left, right = ranges[chapter["key"]]
        if "lon" in chapter:
            east, west = chapter["lon"]

            def to_x(longitude):
                return right - (east - longitude) / (east - west) * (right - left)

            geographic = sorted(
                [item for item in landmarks if "lon" in item and west <= item["lon"] <= east],
                key=lambda item: -item["lon"],
            )
            for rank, landmark in enumerate(geographic):
                u = 0.5 * (east - landmark["lon"]) / (east - west) + 0.5 * (rank + 0.5) / len(geographic)
                base = landmark.get("base", latitude_y(landmark["lat"]))
                if chapter["water"] == "creek" and abs(base - creek_y) < 0.04:
                    base = creek_y + (0.045 if base > creek_y else -0.045)
                placed.append(dict(landmark, x_px=right - u * (right - left), base=base))
            for district in districts:
                if district["lon"][1] <= east and district["lon"][0] >= west:
                    xa, xb = min(right - 1, to_x(district["lon"][0])), max(left, to_x(district["lon"][1]))
                    for i in range(segment_at(xa), segment_at(xb) + 1):
                        segments[i]["extra"].append(district["desc"])
        for landmark in landmarks:
            if landmark.get("chapter") == chapter["key"]:
                placed.append(
                    dict(landmark, x_px=left + landmark["x"] * (right - left), base=landmark["base"])
                )
    for landmark in placed:
        segments[segment_at(min(width - 1, landmark["x_px"]))]["landmarks"].append(landmark)
    for segment in segments:
        chapter = next(chapter for chapter in chapters if chapter["key"] == segment["chapter"])
        segment["prompt"] = ", ".join(
            dict.fromkeys(
                [item["desc"] or item["name"] for item in segment["landmarks"]]
                + segment["extra"]
                + [chapter["prompt"]]
            )
        )
    overrides = data.get("segment_prompts", {})
    unknown = set(overrides) - {segment["key"] for segment in segments}
    if unknown:
        raise ValueError(f"Unknown segment prompt keys: {sorted(unknown)}")
    for segment in segments:
        if segment["key"] in overrides:
            prompt = overrides[segment["key"]]
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Segment prompt overrides must be nonempty strings.")
            segment["prompt"] = prompt
    return dict(
        data,
        width=width,
        height=height,
        segment_width=segment_width,
        segments=segments,
        ranges=ranges,
        placed=placed,
        creek_y=creek_y,
    )
