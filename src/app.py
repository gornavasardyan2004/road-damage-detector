"""Gradio demo: upload a road photo, see detected damage.

    python src/app.py --weights runs/rdd2022_yolo11n/weights/best.pt

Deployed version will run on Hugging Face Spaces once the first model is
trained (milestone 4).
"""

from __future__ import annotations

import argparse


def build_demo(weights: str):
    import gradio as gr
    from ultralytics import YOLO

    model = YOLO(weights)

    def detect(image):
        if image is None:
            return None, "Upload an image to run detection."
        result = model.predict(image, conf=0.25, verbose=False)[0]
        annotated = result.plot()[:, :, ::-1]  # BGR -> RGB for display
        if len(result.boxes) == 0:
            summary = "No road damage detected above the confidence threshold."
        else:
            lines = [
                f"- {model.names[int(box.cls[0])]} "
                f"({float(box.conf[0]):.0%} confidence)"
                for box in result.boxes
            ]
            summary = "Detected:\n" + "\n".join(lines)
        return annotated, summary

    return gr.Interface(
        fn=detect,
        inputs=gr.Image(type="numpy", label="Road photo"),
        outputs=[
            gr.Image(label="Detections"),
            gr.Markdown(label="Summary"),
        ],
        title="Road Damage Detector",
        description="YOLO fine-tuned on the public RDD2022 dataset. "
                    "Detects longitudinal, transverse, and alligator cracks, and potholes.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="Path to trained .pt weights")
    args = parser.parse_args()
    build_demo(args.weights).launch()
