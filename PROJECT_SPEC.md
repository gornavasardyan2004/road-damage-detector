# Project spec: Road Damage Detector

A public, end-to-end computer-vision project by Gor Navasardyan. This is a fresh personal project using public data only — no CSUN research code or data.

## Goal

Detect and classify road damage in a photo, show the annotated result in a live demo, and report honest evaluation metrics.

## Dataset

- **RDD2022** (multi-national road damage dataset), 4 classes:
  - D00 — longitudinal crack
  - D10 — transverse crack
  - D20 — alligator crack
  - D40 — pothole
- Credit the dataset authors in the README and follow the license of the exact source you download from (check it at download time; sources list CC BY 4.0 / CC BY-SA 4.0).
- Never commit the dataset itself to GitHub. Commit a download/preparation script and a small sample of example images only if the license allows.

## Stack

- Python, PyTorch
- Ultralytics YOLO (fine-tune a small pretrained model, e.g. nano/small) — note Ultralytics is AGPL-3.0, so license the repo accordingly if you publish code/weights
- Gradio for the demo (deployable free on Hugging Face Spaces), or FastAPI if you want an API-first design
- Training on a free GPU: Gor chose Colab/Kaggle (2026-12-29). Kaggle is the default recommendation for longer runs because sessions and datasets are more persistent; Colab is fine for quick experiments. Save checkpoints outside the session (Kaggle output / Google Drive / Hugging Face) so a disconnect does not lose the run, and design training to resume from the last checkpoint.

## MVP scope

1. Data preparation script: download, convert annotations to YOLO format if needed, train/val/test split with no leakage.
2. Training script with a config file (model size, epochs, image size, augmentation) — reproducible, not notebook-only.
3. Evaluation: mAP@0.5, per-class AP, precision/recall, and a short failure analysis with example images where the model misses.
4. Inference: CLI that takes an image and outputs an annotated image plus a JSON list of detections (class, confidence, box).
5. Demo: upload an image in the browser, see boxes drawn and a damage summary. A simple severity heuristic (for example based on box size/count) is allowed only if clearly labeled as a heuristic, not ground truth.
6. Tests: at least a few unit tests (label conversion, inference output format, API/demo handler).
7. README: demo link/GIF at the top, results table, architecture/decisions, how to run, dataset credit, limitations.

## Repo structure

```text
road-damage-detector/
  README.md
  requirements.txt
  configs/          training + data configs
  src/
    data_prep.py
    train.py
    evaluate.py
    predict.py
    app.py          demo
  tests/
  examples/         a few sample input/output images
  .gitignore        data/, weights, runs/ excluded
```

## Milestones (commit at each one)

1. Repo setup, spec, data download + EDA (class counts, sample images).
2. Baseline: short training run on a subset to verify the pipeline end to end.
3. Full training run + evaluation + failure analysis.
4. Demo app working locally, then deployed.
5. README polish, screenshots/GIF, pin the repo.

## Training plan on Colab/Kaggle

1. **Smoke test first:** small subset (about 1,000–2,000 images), few epochs, confirm data loading, labels, and evaluation all work before spending GPU hours.
2. **Baseline run:** nano/small model, image size 640, a stratified subset if the full dataset is too slow for a free session; record mAP@0.5 and per-class AP.
3. **Main run:** scale up data/epochs only after the baseline works. Use mixed precision, a sensible batch size for the available GPU, and checkpoint every epoch with resume support.
4. **Keep the notebook thin:** the notebook should clone the repo, install requirements, and call `src/train.py` with a config — the real code lives in GitHub, not only in Colab/Kaggle.
5. **Export artifacts:** save `best.pt`, training curves, evaluation output, and example predictions; publish weights via a GitHub release or Hugging Face, not as a large file committed to the repo.

## Working rules with AI assistance

- Build in small steps; review every diff before committing.
- Ask the AI to explain any code you could not rewrite yourself.
- Run tests after each change; never publish metrics you did not measure.
- Keep commits meaningful and spread across the build, not one giant dump.

## Starter prompt for Claude Code

Copy this into Claude Code from inside the empty project folder:

```text
I'm building a portfolio project: a road-damage detector using the public
RDD2022 dataset (4 classes: longitudinal crack, transverse crack, alligator
crack, pothole), fine-tuning a small Ultralytics YOLO model, with a Gradio
demo. The full spec is in PROJECT_SPEC.md in this folder.

Work in small steps and explain your plan before each one. First step only:
set up the repo structure, .gitignore, requirements, and a data-prep script
skeleton. Don't download the full dataset or start any training run without
asking me first. After each step, summarize what changed and what I should
review, and suggest a commit message.
```
