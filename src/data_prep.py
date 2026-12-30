"""Prepare RDD2022 annotations for YOLO training.

RDD2022 ships Pascal VOC XML annotations. YOLO wants one .txt label file per
image, with one line per object:

    class_id x_center y_center width height

where the four coordinates are normalized to [0, 1] by image size.

This module converts XML annotations to YOLO labels, counts classes for EDA,
and splits images into train/val/test. The dataset itself is never committed
to Git; point this script at your local/Kaggle copy.
"""

from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

# RDD2022 damage codes mapped to YOLO class ids (see configs/data.yaml).
CLASS_TO_ID = {
    "D00": 0,  # longitudinal crack
    "D10": 1,  # transverse crack
    "D20": 2,  # alligator crack
    "D40": 3,  # pothole
}


def voc_box_to_yolo(
    xmin: float, ymin: float, xmax: float, ymax: float,
    img_width: int, img_height: int,
) -> tuple[float, float, float, float]:
    """Convert a pixel bounding box to normalized YOLO center format."""
    x_center = ((xmin + xmax) / 2) / img_width
    y_center = ((ymin + ymax) / 2) / img_height
    width = (xmax - xmin) / img_width
    height = (ymax - ymin) / img_height
    return x_center, y_center, width, height


def parse_voc_xml(xml_path: Path) -> tuple[int, int, list[tuple[int, tuple[float, ...]]]]:
    """Return (image_width, image_height, [(class_id, yolo_box), ...]).

    Objects whose class is not one of the four RDD2022 damage codes are
    skipped, so the label file only contains classes the model will learn.
    """
    root = ET.parse(xml_path).getroot()
    img_width = int(root.findtext("./size/width", "0"))
    img_height = int(root.findtext("./size/height", "0"))
    if img_width <= 0 or img_height <= 0:
        raise ValueError(f"{xml_path}: missing or invalid image size")

    objects = []
    for obj in root.findall("object"):
        name = obj.findtext("name", "").strip()
        if name not in CLASS_TO_ID:
            continue
        box = obj.find("bndbox")
        if box is None:
            continue
        xmin = float(box.findtext("xmin", "0"))
        ymin = float(box.findtext("ymin", "0"))
        xmax = float(box.findtext("xmax", "0"))
        ymax = float(box.findtext("ymax", "0"))
        yolo_box = voc_box_to_yolo(xmin, ymin, xmax, ymax, img_width, img_height)
        objects.append((CLASS_TO_ID[name], yolo_box))
    return img_width, img_height, objects


def count_classes(xml_dir: Path) -> Counter:
    """Count annotations per class id across a folder of VOC XML files."""
    counts: Counter = Counter()
    for xml_path in sorted(xml_dir.glob("*.xml")):
        _, _, objects = parse_voc_xml(xml_path)
        counts.update(class_id for class_id, _ in objects)
    return counts


def split_names(
    names: list[str], val_ratio: float = 0.15, test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Shuffle image names with a fixed seed and split train/val/test.

    A fixed seed makes the split reproducible, and splitting by image name
    (not by annotation) keeps the same image out of two splits.
    """
    shuffled = sorted(names)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    return {
        "test": shuffled[:n_test],
        "val": shuffled[n_test:n_test + n_val],
        "train": shuffled[n_test + n_val:],
    }
