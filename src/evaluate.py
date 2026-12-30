"""Evaluate trained weights on the test split.

    python src/evaluate.py --weights runs/rdd2022_yolo11n/weights/best.pt

Reports overall mAP@0.5 and mAP@0.5:0.95. Per-class AP and failure examples
get added to docs/ after the first real training run — only measured numbers
go in the README.
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="Path to trained .pt weights")
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    metrics = model.val(data=args.data, split=args.split)
    print(f"mAP@0.5:      {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"Precision:    {metrics.box.mp:.4f}")
    print(f"Recall:       {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()
