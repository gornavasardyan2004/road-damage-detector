# Dataset EDA — RDD2022

Status: to be filled in during milestone 1, from the actual downloaded data.
Nothing in this file should be a guess; every number comes from running
`src/data_prep.py` helpers (for example `count_classes`) on the real dataset.

## Source

- Official source: sekilab/RoadDamageDetector on GitHub
  (https://github.com/sekilab/RoadDamageDetector), which links the
  CRDDC'2022 release: full `RDD2022.zip` or per-country zips
  (Japan 1022.9 MB, India 502.3 MB, Czech 245.2 MB, plus Norway,
  United States, China) hosted on the challenge S3 bucket. The same
  release is mirrored on Figshare (doi:10.6084/m9.figshare.21431547).
- License: dataset images are CC BY-SA 4.0 (Creative Commons
  Attribution-ShareAlike 4.0 International), per the official repo.
  Credit the RDD2022 authors (Arya et al.) wherever data or derived
  examples are shown; do not commit the dataset to this repo.
- Structure: train split has .jpg images + Pascal VOC .xml
  annotations; the official test split has images only (no labels),
  so evaluation uses a held-out slice of the train split.
- Exact download used for the numbers below: TODO (country/full,
  date, file size) once downloaded.

## Questions to answer

1. Total images and total annotations: TODO
2. Class counts (D00 longitudinal, D10 transverse, D20 alligator, D40 pothole)
   and how imbalanced they are: TODO
3. Image sizes — consistent or varied? Training resize decision: TODO
4. Boxes per image distribution; images with no damage labels: TODO
5. Visual label check on 10 random images — do boxes match the damage?
   Any obviously wrong labels? TODO (save examples in `examples/`)

## Decisions from EDA

- Split strategy and ratios: TODO
- Subset size for the smoke test and baseline run: TODO
- Anything that affects training (class weighting, augmentation, image size): TODO
