"""Behavioral CPU tests for the portable pipeline and historical extraction."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from qingming.config import load_config, require_new_directory
from qingming.dataset import prepare_dataset, validate_dataset
from qingming.evaluation import compare_images, seam_scores
from qingming.postprocess import export_tiles, vivid
from qingming.story import build_story
from qingming.training import training_command
from qingming.windows import segment_left, window_starts

ROOT = Path(__file__).resolve().parents[1]


def test_full_window_coverage_and_right_to_left_story():
    starts = window_starts(2048, 128, 32)
    assert len(starts) == 61
    coverage = np.zeros(2048)
    for start in starts:
        coverage[start : start + 128] += 1
    assert coverage.min() >= 1
    assert window_starts(271, 128, 32)[-1] == 143
    assert segment_left(0) == 15360
    assert segment_left(15) == 0
    with pytest.raises(ValueError):
        window_starts(100, 128, 32)


def test_story_has_expected_landmarks_and_image_order():
    story = build_story(ROOT / "configs/story.json")
    assert story["width"] == 16384
    assert len(story["segments"]) == 16
    assert [p["name"] for p in story["segments"][7]["landmarks"]] == [
        "Doe Library",
        "Sather Gate",
        "MLK Student Union",
    ]
    assert story["ranges"]["campus"] == (6144, 14336)
    assert story["segments"][-1]["key"] == "goldengate"


def test_local_config_does_not_depend_on_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _, paths = load_config(ROOT / "configs/baseline.json")
    assert paths["workspace"] == ROOT
    assert paths["story"] == ROOT / "configs/story.json"
    _, relocated = load_config(ROOT / "configs/baseline.json", workspace=tmp_path)
    assert relocated["dataset"] == tmp_path / "dataset"
    assert relocated["story"] == ROOT / "configs/story.json"


def test_dataset_selection_filter_and_non_destructive_outputs(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    rng = np.random.default_rng(42)
    Image.fromarray(rng.integers(0, 255, (32, 64, 3), dtype=np.uint8)).save(source / "scan.png")
    Image.new("RGB", (32, 32), "white").save(source / "unselected.png")
    settings = {
        "sources": ["scan.png"],
        "max_crop_side": 32,
        "resolution": 16,
        "blank_std_threshold": 12,
        "jpeg_quality": 95,
        "caption": "test style",
    }
    output = tmp_path / "dataset"
    rows = prepare_dataset(source, output, settings)
    assert len(rows) == 3
    assert len(validate_dataset(output)) == 3
    assert Image.open(output / rows[0]["file_name"]).size == (16, 16)
    with pytest.raises(FileExistsError):
        prepare_dataset(source, output, settings)
    (output / rows[0]["file_name"]).unlink()
    with pytest.raises(ValueError):
        validate_dataset(output)


def test_color_and_tile_direction(tmp_path):
    image = Image.new("RGB", (64, 16), "red")
    image.paste(Image.new("RGB", (32, 16), "blue"), (32, 0))
    export_tiles(image, tmp_path, ["east", "west"])
    assert Image.open(tmp_path / "00_east.jpg").getpixel((10, 10))[2] > 240
    assert Image.open(tmp_path / "01_west.jpg").getpixel((10, 10))[0] > 240
    result = vivid(np.asarray(image))
    assert result.shape == (16, 64, 3)


def test_comparison_handles_flat_images_and_rejects_mismatched_sizes(tmp_path):
    assert seam_scores(np.zeros((8, 16, 3), dtype=np.uint8), 8)["mean"] is None
    before = tmp_path / "before.png"
    after = tmp_path / "after.png"
    Image.new("RGB", (32, 16), "white").save(before)
    Image.new("RGB", (32, 16), "white").save(after)
    destination = require_new_directory(tmp_path / "comparison")
    result = compare_images(before, after, destination, segment_width=16)
    assert result["pixel_mae"] == 0
    assert (destination / "comparison.png").exists()
    Image.new("RGB", (16, 16)).save(after)
    with pytest.raises(ValueError, match="matching image dimensions"):
        compare_images(before, after, destination)


def test_training_preview_preserves_settings_and_resume_path(tmp_path):
    config, paths = load_config(ROOT / "configs/baseline.json")
    checkpoint = tmp_path / "checkpoint-400"
    command = training_command(config, paths, trainer="trainer.py", output=tmp_path, resume=checkpoint)
    for argument in [
        "--rank=32",
        "--seed=42",
        "--max_train_steps=1200",
        "--gradient_accumulation_steps=4",
        "--use_8bit_adam",
    ]:
        assert argument in command
    assert f"--resume_from_checkpoint={checkpoint}" in command
    assert not any("push_to_hub" in argument for argument in command)


def test_cli_model_previews_import_no_torch_and_create_no_output(tmp_path):
    for command in ["train", "render"]:
        output = tmp_path / command
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/qingming.py"),
                command,
                "--config",
                str(ROOT / "configs/baseline.json"),
                "--output",
                str(output),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "Preview only" in result.stdout
        assert not output.exists()


def test_historical_story_layout_and_color_parity(tmp_path):
    notebook = ROOT / "notebooks/original/cs280a_qingming_scroll_v6.ipynb"
    if not notebook.exists():
        pytest.skip("Private historical snapshot is not part of the public distribution.")
    from qingming.layout import build_control

    cells = json.loads(notebook.read_text())["cells"]
    story_source = "".join(cells[7]["source"]).split("print(f'{N} segments")[0]
    namespace = {"ROOT": ROOT}
    exec(compile(story_source, "historical-story-cell", "exec"), namespace)
    story = build_story(ROOT / "configs/story.json")
    for old, new in zip(namespace["PLACED"], story["placed"], strict=True):
        assert old["name"] == new["name"]
        assert old["x_px"] == pytest.approx(new["x_px"], abs=1e-10)
        assert old["base"] == pytest.approx(new["base"], abs=1e-10)
    assert [s["prompt"] for s in namespace["SEGMENTS"]] == [s["prompt"] for s in story["segments"]]
    from PIL import ImageEnhance, ImageOps

    namespace.update(Image=Image, pathlib=__import__("pathlib"))
    layout_source = "".join(cells[14]["source"]).split("Image.fromarray(control).save")[0]
    exec(compile(layout_source, "historical-layout-cell", "exec"), namespace)
    _, paths = load_config(ROOT / "configs/baseline.json")
    actual = build_control(story, paths)
    np.testing.assert_array_equal(actual, namespace["control"])
    array = np.random.default_rng(280).integers(0, 255, (32, 64, 3), dtype=np.uint8)
    expected = np.asarray(
        ImageEnhance.Color(
            ImageEnhance.Contrast(ImageOps.autocontrast(Image.fromarray(array), cutoff=0.5)).enhance(1.15)
        ).enhance(1.5)
    )
    np.testing.assert_array_equal(vivid(array), expected)
