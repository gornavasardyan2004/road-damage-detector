"""Fine-tune a YOLO model on RDD2022.

Run this from a Kaggle/Colab notebook (free GPU) or locally:

    python src/train.py --config configs/train.yaml

The notebook should stay thin: clone the repo, install requirements, call
this script. All training settings live in the config file so runs are
reproducible.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def load_config(config_path: Path) -> dict:
    with config_path.open() as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override epochs from the config (use a small number for a smoke test).",
    )
    args = parser.parse_args()

    config = load_config(Path(args.config))
    if args.epochs is not None:
        config["epochs"] = args.epochs

    # Imported here so --help and config loading work without torch installed.
    from ultralytics import YOLO

    model = YOLO(config.pop("model"))
    model.train(**config)


if __name__ == "__main__":
    main()
