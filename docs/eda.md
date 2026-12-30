# Dataset EDA — RDD2022

Status: to be filled in during milestone 1, from the actual downloaded data.
Nothing in this file should be a guess; every number comes from running
`src/data_prep.py` helpers (for example `count_classes`) on the real dataset.

## Source

- Exact download source and date: TODO
- License of that source: TODO (credit the RDD2022 authors in the README)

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
