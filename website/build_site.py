"""Build the preserved static website using the portable presentation module."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qingming.presentation import build_site
from qingming.config import require_new_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", nargs="?", default=".")
    parser.add_argument("--output", required=True, help="New build directory; existing sites are protected.")
    args = parser.parse_args()
    root = Path(args.workspace).resolve()
    destination = require_new_directory(args.output)
    build_site(root / "out/tiles", root / "out/tiles_2x", Path(__file__).resolve().parent, destination)


if __name__ == "__main__":
    main()
