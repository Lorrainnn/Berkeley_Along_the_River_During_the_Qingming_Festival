"""Compatibility entry point. Original source is in notebooks/original/upscale.py."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from qingming.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["upscale", *sys.argv[1:]]))
