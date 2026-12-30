"""Explore the RDD2022 annotations before training.

Point this at a folder of Pascal VOC XML files (the format RDD2022 ships)
and it prints the numbers milestone 1 needs for docs/eda.md:

- how many annotation files / images there are
- how many boxes of each damage class (and how imbalanced they are)
- image sizes
- boxes per image, including images with no damage labels

Example:
    python src/eda.py --annotations data/RDD2022/train/annotations/xmls

Nothing here downloads data or trains anything; it only reads XML files.
"""

from __future__ import annotations

import argparse
import json
import statistics
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

CLASS_NAMES = {
    "D00": "longitudinal crack",
    "D10": "transverse crack",
    "D20": "alligator crack",
    "D40": "pothole",
}


def summarize_annotations(xml_dir: Path) -> dict:
    """Return EDA statistics for every VOC XML file in a folder."""
    xml_files = sorted(xml_dir.glob("*.xml"))
    class_counts: Counter = Counter()
    unknown_classes: Counter = Counter()
    image_sizes: Counter = Counter()
    boxes_per_image: list[int] = []
    empty_images = 0

    for xml_path in xml_files:
        root = ET.parse(xml_path).getroot()
        width = root.findtext("./size/width", "?")
        height = root.findtext("./size/height", "?")
        image_sizes[f"{width}x{height}"] += 1

        boxes = 0
        for obj in root.findall("object"):
            name = obj.findtext("name", "").strip()
            if name in CLASS_NAMES:
                class_counts[name] += 1
                boxes += 1
            else:
                unknown_classes[name] += 1
        boxes_per_image.append(boxes)
        if boxes == 0:
            empty_images += 1

    total_boxes = sum(class_counts.values())
    return {
        "annotation_files": len(xml_files),
        "total_boxes": total_boxes,
        "class_counts": {
            code: {
                "name": CLASS_NAMES[code],
                "count": class_counts.get(code, 0),
                "share_pct": round(100 * class_counts.get(code, 0) / total_boxes, 1)
                if total_boxes
                else 0.0,
            }
            for code in CLASS_NAMES
        },
        "unknown_classes": dict(unknown_classes),
        "image_sizes": dict(image_sizes.most_common()),
        "boxes_per_image": {
            "min": min(boxes_per_image, default=0),
            "max": max(boxes_per_image, default=0),
            "mean": round(statistics.mean(boxes_per_image), 2)
            if boxes_per_image
            else 0.0,
            "median": statistics.median(boxes_per_image) if boxes_per_image else 0,
        },
        "images_with_no_damage_labels": empty_images,
    }


YOLO_ID_TO_CODE = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}


def summarize_yolo_labels(label_dir: Path) -> dict:
    """Return EDA statistics for YOLO .txt label files (searched recursively).

    Used for the Hugging Face sample download, which ships YOLO labels
    instead of the official Pascal VOC XML.
    """
    label_files = sorted(label_dir.rglob("*.txt"))
    class_counts: Counter = Counter()
    unknown_classes: Counter = Counter()
    boxes_per_image: list[int] = []
    empty_images = 0

    for label_path in label_files:
        boxes = 0
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            try:
                class_id = int(parts[0])
            except ValueError:
                unknown_classes[parts[0]] += 1
                continue
            code = YOLO_ID_TO_CODE.get(class_id)
            if code is None:
                unknown_classes[str(class_id)] += 1
                continue
            class_counts[code] += 1
            boxes += 1
        boxes_per_image.append(boxes)
        if boxes == 0:
            empty_images += 1

    total_boxes = sum(class_counts.values())
    return {
        "annotation_files": len(label_files),
        "total_boxes": total_boxes,
        "class_counts": {
            code: {
                "name": CLASS_NAMES[code],
                "count": class_counts.get(code, 0),
                "share_pct": round(100 * class_counts.get(code, 0) / total_boxes, 1)
                if total_boxes
                else 0.0,
            }
            for code in CLASS_NAMES
        },
        "unknown_classes": dict(unknown_classes),
        "image_sizes": {},
        "boxes_per_image": {
            "min": min(boxes_per_image, default=0),
            "max": max(boxes_per_image, default=0),
            "mean": round(statistics.mean(boxes_per_image), 2)
            if boxes_per_image
            else 0.0,
            "median": statistics.median(boxes_per_image) if boxes_per_image else 0,
        },
        "images_with_no_damage_labels": empty_images,
    }


def format_report(stats: dict) -> str:
    """Render the statistics as a short Markdown report for docs/eda.md."""
    lines = [
        f"- Annotation files: {stats['annotation_files']}",
        f"- Total damage boxes: {stats['total_boxes']}",
        "- Class counts:",
    ]
    for code, info in stats["class_counts"].items():
        lines.append(
            f"  - {code} ({info['name']}): {info['count']} ({info['share_pct']}%)"
        )
    if stats["unknown_classes"]:
        lines.append(f"- Non-damage classes ignored: {stats['unknown_classes']}")
    sizes = ", ".join(
        f"{size} x{count}" for size, count in stats["image_sizes"].items()
    )
    lines.append(f"- Image sizes: {sizes or 'none found'}")
    bpi = stats["boxes_per_image"]
    lines.append(
        f"- Boxes per image: min {bpi['min']}, median {bpi['median']}, "
        f"mean {bpi['mean']}, max {bpi['max']}"
    )
    lines.append(
        f"- Images with no damage labels: {stats['images_with_no_damage_labels']}"
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations",
        type=Path,
        help="Folder containing RDD2022 Pascal VOC .xml annotation files",
    )
    parser.add_argument(
        "--yolo-labels",
        type=Path,
        help="Folder containing YOLO .txt label files (searched recursively)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print raw JSON instead of the Markdown report",
    )
    args = parser.parse_args()

    if bool(args.annotations) == bool(args.yolo_labels):
        raise SystemExit("Pass exactly one of --annotations or --yolo-labels.")
    folder = args.annotations or args.yolo_labels
    if not folder.is_dir():
        raise SystemExit(f"Not a folder: {folder}")

    stats = (
        summarize_annotations(folder)
        if args.annotations
        else summarize_yolo_labels(folder)
    )
    if stats["annotation_files"] == 0:
        raise SystemExit(f"No label files found under {folder}.")
    print(json.dumps(stats, indent=2) if args.json else format_report(stats))


if __name__ == "__main__":
    main()
