"""Run inference on one image.

    python src/predict.py --weights runs/rdd2022_yolo11n/weights/best.pt \
        --image examples/sample.jpg --out examples/sample_annotated.jpg

Prints the detections as JSON and saves an annotated copy of the image.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def format_detections(boxes, class_names: dict) -> list[dict]:
    """Turn YOLO box results into plain dicts that JSON can serialize."""
    detections = []
    for box in boxes:
        class_id = int(box.cls[0])
        detections.append({
            "class_id": class_id,
            "class_name": class_names[class_id],
            "confidence": round(float(box.conf[0]), 4),
            "xyxy": [round(float(v), 1) for v in box.xyxy[0].tolist()],
        })
    return detections


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="Path to trained .pt weights")
    parser.add_argument("--image", required=True, help="Image to run detection on")
    parser.add_argument("--out", default=None, help="Where to save the annotated image")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    result = model.predict(args.image, conf=args.conf, verbose=False)[0]

    print(json.dumps(format_detections(result.boxes, model.names), indent=2))

    if args.out:
        annotated = result.plot()  # numpy array in BGR order
        from PIL import Image
        Image.fromarray(annotated[:, :, ::-1]).save(Path(args.out))


if __name__ == "__main__":
    main()
