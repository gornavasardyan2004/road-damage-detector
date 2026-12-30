"""Draw YOLO label boxes on sample images for a visual sanity check.

Picks random images that have at least one label, draws each box with its
class name, and saves the annotated copies to an output folder. Open a
few and confirm the boxes actually sit on the damage.

Example:
    python src/visualize_labels.py --data data/rdd2022_sample/data --count 10
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw

CLASS_NAMES = ["D00 longitudinal", "D10 transverse", "D20 alligator", "D40 pothole"]
COLORS = ["red", "blue", "orange", "magenta"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="Folder containing images/train and labels/train")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("examples/label_check"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    images_dir = args.data / "images" / "train"
    labels_dir = args.data / "labels" / "train"

    labeled = []
    for label_path in labels_dir.rglob("*.txt"):
        if label_path.read_text().strip():
            image_path = images_dir / label_path.relative_to(labels_dir).with_suffix(".jpg")
            if image_path.exists():
                labeled.append((image_path, label_path))

    if not labeled:
        raise SystemExit(f"No labeled images found under {args.data}")

    random.Random(args.seed).shuffle(labeled)
    args.out.mkdir(parents=True, exist_ok=True)

    for image_path, label_path in labeled[: args.count]:
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        width, height = image.size
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            class_id = int(parts[0])
            cx, cy, w, h = (float(v) for v in parts[1:])
            x0, y0 = (cx - w / 2) * width, (cy - h / 2) * height
            x1, y1 = (cx + w / 2) * width, (cy + h / 2) * height
            color = COLORS[class_id] if 0 <= class_id < len(COLORS) else "yellow"
            draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
            name = CLASS_NAMES[class_id] if 0 <= class_id < len(CLASS_NAMES) else str(class_id)
            draw.text((x0 + 2, max(0, y0 - 14)), name, fill=color)
        out_path = args.out / image_path.name
        image.save(out_path)
        print(f"saved {out_path} ({width}x{height})")

    print(f"Done: {min(args.count, len(labeled))} annotated images in {args.out}")


if __name__ == "__main__":
    main()
