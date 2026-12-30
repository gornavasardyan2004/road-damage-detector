"""Download a small RDD2022 sample for local EDA and smoke tests.

The official CRDDC'2022 S3 links currently return 403, and the official
Figshare archive is a single 13.3 GB zip. For a first local slice this
script pulls only the Czech images/labels from a public YOLO-format
redistribution of RDD2022 on Hugging Face (same CC BY-SA 4.0 license,
original authors credited in docs/eda.md). Full training data should
come from the official Figshare archive or a Kaggle copy.

Example:
    python src/download_sample.py
    python src/download_sample.py --country India --out data/rdd2022_sample
"""

from __future__ import annotations

import argparse
from pathlib import Path

DATASET_REPO = "dronefreak/RDD2022"


def download_country_sample(country: str, out_dir: Path) -> Path:
    """Download one country's train images/labels into out_dir."""
    from huggingface_hub import snapshot_download

    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        local_dir=out_dir,
        allow_patterns=[
            f"data/images/train/**/{country}_*.jpg",
            f"data/labels/train/**/{country}_*.txt",
            "data/data.yaml",
        ],
    )
    return out_dir


def count_downloaded(out_dir: Path, country: str) -> tuple[int, int]:
    images = list(out_dir.glob(f"data/images/train/**/{country}_*.jpg"))
    labels = list(out_dir.glob(f"data/labels/train/**/{country}_*.txt"))
    return len(images), len(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--country", default="Czech",
                        help="Country prefix to download (default: Czech)")
    parser.add_argument("--out", type=Path, default=Path("data/rdd2022_sample"),
                        help="Folder to download into")
    args = parser.parse_args()

    print(f"Downloading {args.country} sample from {DATASET_REPO} ...")
    download_country_sample(args.country, args.out)
    n_images, n_labels = count_downloaded(args.out, args.country)
    print(f"Done: {n_images} images, {n_labels} label files in {args.out}")
    if n_images == 0:
        raise SystemExit(
            "No images matched. Check the country name spelling "
            "(e.g. Czech, India, Japan, Norway, United_States, China)."
        )


if __name__ == "__main__":
    main()
