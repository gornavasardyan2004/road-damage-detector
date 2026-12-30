"""Split the downloaded sample into train/val/test folders for YOLO.

Decisions (from docs/eda.md):
- 80/10/10 split, shuffled with a fixed seed so it is reproducible.
- Empty images (no damage labels) are 60.7% of the sample; keep only
  a fraction of them (--empty-ratio, default 0.25 of the labeled count)
  so positives are not drowned, while still teaching the model that
  clean roads have no damage.
- Only image/label pairs where both files exist are used (the India
  download was partial, so some labels may lack images or vice versa).

Output layout (what Ultralytics expects):
    <out>/images/{train,val,test}/*.jpg
    <out>/labels/{train,val,test}/*.txt
    <out>/data.yaml

Example:
    python src/prepare_dataset.py --data data/rdd2022_sample/data --out data/prepared
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

CLASS_NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]


def collect_pairs(data_dir: Path) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    """Return (labeled_pairs, empty_pairs) of (image, label) paths."""
    images_dir = data_dir / "images" / "train"
    labels_dir = data_dir / "labels" / "train"
    labeled, empty = [], []
    for label_path in sorted(labels_dir.rglob("*.txt")):
        image_path = images_dir / label_path.relative_to(labels_dir).with_suffix(".jpg")
        if not image_path.exists():
            continue
        if label_path.read_text().strip():
            labeled.append((image_path, label_path))
        else:
            empty.append((image_path, label_path))
    return labeled, empty


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="Folder containing images/train and labels/train")
    parser.add_argument("--out", type=Path, default=Path("data/prepared"))
    parser.add_argument("--empty-ratio", type=float, default=0.25,
                        help="Empty images to keep, as a fraction of labeled count")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    labeled, empty = collect_pairs(args.data)
    if not labeled:
        raise SystemExit(f"No labeled image/label pairs found under {args.data}")

    rng = random.Random(args.seed)
    rng.shuffle(labeled)
    rng.shuffle(empty)
    keep_empty = empty[: int(len(labeled) * args.empty_ratio)]
    pairs = labeled + keep_empty
    rng.shuffle(pairs)

    n = len(pairs)
    n_train, n_val = int(n * 0.8), int(n * 0.1)
    splits = {
        "train": pairs[:n_train],
        "val": pairs[n_train:n_train + n_val],
        "test": pairs[n_train + n_val:],
    }

    for split, split_pairs in splits.items():
        (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for image_path, label_path in split_pairs:
            shutil.copy2(image_path, args.out / "images" / split / image_path.name)
            shutil.copy2(label_path, args.out / "labels" / split / label_path.name)
        print(f"{split}: {len(split_pairs)} images")

    yaml_text = (
        f"path: {args.out.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"nc: {len(CLASS_NAMES)}\n"
        "names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASS_NAMES))
    )
    (args.out / "data.yaml").write_text(yaml_text)
    print(f"Labeled: {len(labeled)}, empty kept: {len(keep_empty)} "
          f"of {len(empty)} available")
    print(f"Wrote {args.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
