# Dataset EDA — RDD2022

Every number in this file comes from running `src/eda.py` on downloaded
data. Nothing here is a guess.

## Source

- Official source: sekilab/RoadDamageDetector on GitHub
  (https://github.com/sekilab/RoadDamageDetector), which links the
  CRDDC'2022 release. The per-country zips on the challenge S3 bucket
  returned 403 Forbidden when checked on 2026-12-29; the same release
  is mirrored on Figshare (doi:10.6084/m9.figshare.21431547) as a
  single 13.3 GB zip.
- License: dataset images are CC BY-SA 4.0 (Creative Commons
  Attribution-ShareAlike 4.0 International), per the official repo.
  Credit the RDD2022 authors (Arya et al.) wherever data or derived
  examples are shown; do not commit the dataset to this repo.
- Structure: official train split has .jpg images + Pascal VOC .xml
  annotations; the official test split has images only (no labels),
  so evaluation uses a held-out slice of the train split.
- Download used for the Czech numbers below: Czech train images/labels
  from the public YOLO-format redistribution `dronefreak/RDD2022` on
  Hugging Face (same CC BY-SA 4.0 license), fetched 2026-12-29 with
  `src/download_sample.py`. Class order verified against its
  `data.yaml`: 0 longitudinal, 1 transverse, 2 alligator, 3 pothole.

## Czech sample results (2026-12-29)

Command: `python src/eda.py --yolo-labels data/rdd2022_sample/data/labels/train`

- Annotation files: 1962
- Total damage boxes: 1083
- Class counts:
  - D00 (longitudinal crack): 682 (63.0%)
  - D10 (transverse crack): 275 (25.4%)
  - D20 (alligator crack): 126 (11.6%)
  - D40 (pothole): 0 (0.0%)
- Boxes per image: min 0, median 0.0, mean 0.55, max 6
- Images with no damage labels: 1253 (63.9% of the sample)

## Findings so far

1. **The Czech subset alone cannot train the 4-class model**: it has
   zero pothole (D40) examples. Training data must combine countries
   (India/Japan subsets are known to contain potholes) or use the full
   release.
2. **Strong class imbalance**: longitudinal cracks are 63% of boxes;
   alligator cracks only 11.6%. Expect per-class AP to vary a lot;
   report per-class metrics, not just overall mAP.
3. **Most images are empty**: 63.9% have no damage labels. Keeping
   some empty images teaches the model not to hallucinate damage on
   clean roads, but this many will drown the positive examples;
   subsample empties for training and keep the ratio deliberate.

## Still to answer

- Image sizes — consistent or varied? Training resize decision: TODO
- Visual label check: done 2026-12-29 with `src/visualize_labels.py`
  on 10 random labeled images. Boxes overall sit on the damage;
  some individual labels are imperfect (expected label noise in
  RDD2022), no systematic misalignment.
- Same EDA on a pothole-containing subset (India) before training.

## Decisions from EDA

- Split strategy: 80/10/10 train/val/test, fixed seed 42
  (`src/prepare_dataset.py`). Empty images subsampled to 25% of the
  labeled count so positives are not drowned.
- Subset size for the smoke test and baseline run: Czech sample is
  enough for a pipeline smoke test (3 classes present); baseline
  training needs a multi-country mix including D40.
- Anything that affects training (class weighting, augmentation,
  image size): TODO

## Combined Czech + partial India results (2026-12-29)

The India download hit Hugging Face's anonymous rate limit partway
(~9,000 of ~10,000 files fetched). EDA on what landed, same command:

- Annotation files: 6127
- Total damage boxes: 3835
- Class counts:
  - D00 (longitudinal crack): 1565 (40.8%)
  - D10 (transverse crack): 321 (8.4%)
  - D20 (alligator crack): 1216 (31.7%)
  - D40 (pothole): 733 (19.1%)
- Boxes per image: min 0, median 0, mean 0.63, max 7
- Images with no damage labels: 3719 (60.7%)

All four classes are now present with usable counts. Transverse
cracks (D10) are the rarest class in this mix at 8.4% — worth
watching its per-class AP. The partial India download is enough for
EDA, the visual label check, and the smoke-test training run; a full
multi-country download (with a Hugging Face account) comes before
the real baseline run.
