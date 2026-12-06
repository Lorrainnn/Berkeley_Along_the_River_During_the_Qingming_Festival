"""Keep baseline placement unchanged while permitting controlled prompt experiments."""

import json
from pathlib import Path

import pytest

from qingming.story import build_story


def test_override_only_changes_selected_prompt(tmp_path):
    source = Path(__file__).resolve().parents[1] / "configs/story.json"
    original = build_story(source)
    data = json.loads(source.read_text())
    data["segment_prompts"] = {"campus1": "Greek Theatre, curved seating and colonnaded stage"}
    path = tmp_path / "story.json"
    path.write_text(json.dumps(data))
    changed = build_story(path)
    assert changed["placed"] == original["placed"]
    assert changed["ranges"] == original["ranges"]
    for before, after in zip(original["segments"], changed["segments"]):
        if before["key"] == "campus1":
            assert after["prompt"] == data["segment_prompts"]["campus1"]
            assert dict(before, prompt=after["prompt"]) == after
        else:
            assert before == after


@pytest.mark.parametrize("overrides", [{"missing": "test"}, {"campus1": ""}, {"campus1": 3}])
def test_invalid_overrides(tmp_path, overrides):
    source = Path(__file__).resolve().parents[1] / "configs/story.json"
    data = json.loads(source.read_text())
    data["segment_prompts"] = overrides
    path = tmp_path / "story.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        build_story(path)
