# Road Damage Detector

Detecting and classifying road damage in photos with a YOLO model fine-tuned
on the public [RDD2022](https://github.com/sekilab/RoadDamageDetector) dataset.

**Status: in development.** Milestone 1 (repo setup and dataset exploration)
is in progress; training results and a live demo will be added as they are
completed. See [PROJECT_SPEC.md](PROJECT_SPEC.md) for the full plan.

## Damage classes

| Code | Damage |
|---|---|
| D00 | Longitudinal crack |
| D10 | Transverse crack |
| D20 | Alligator crack |
| D40 | Pothole |

## Planned pipeline

1. `src/data_prep.py` — convert RDD2022 annotations to YOLO format and split
   into train/val/test with no leakage.
2. `src/train.py` — fine-tune a small pretrained YOLO model (training runs on
   Kaggle/Colab free GPUs; the notebook only calls this code).
3. `src/evaluate.py` — mAP@0.5, per-class AP, precision/recall, failure examples.
4. `src/predict.py` — inference CLI: image in, annotated image + JSON detections out.
5. `src/app.py` — Gradio demo for uploading an image in the browser.

## Data credit

RDD2022: Arya et al., "RDD2022: A multi-national image dataset for automatic
Road Damage Detection" (arXiv:2209.08538). This is a personal project using
public data only. Dataset files are not included in this repository; follow
the license of the source you download from and credit the authors.

## Author

Gor Navasardyan — Computer Science senior at CSUN (Class of 2027), focused on
machine learning and computer vision.
[LinkedIn](https://www.linkedin.com/in/gor-navasardyan)
