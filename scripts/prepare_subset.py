"""
Copy the 422 evaluation images out of a Roboflow VisDrone export.

Download the Roboflow Universe dataset "visdrone-zzrsu" version 5 in YOLOv8
format (https://universe.roboflow.com/datasets-7vdpa/visdrone-zzrsu/dataset/5),
unzip it, and point --roboflow-dir at the unzipped folder (the one containing
data.yaml and train/). All 422 images come from its train split.

Images are copied to data/visdrone_subset/images/ and checked against the
SHA-256 hashes in data/visdrone_subset/manifest.csv.

Usage (from the repository root):
    python scripts/prepare_subset.py --roboflow-dir /path/to/visdrone-zzrsu-5
"""

import argparse
import csv
import hashlib
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SUBSET = REPO / "data" / "visdrone_subset"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roboflow-dir", required=True, type=Path)
    ap.add_argument("--out-dir", type=Path, default=SUBSET / "images")
    args = ap.parse_args()

    with open(SUBSET / "manifest.csv") as f:
        manifest = list(csv.DictReader(f))

    search_dirs = [args.roboflow_dir / split / "images" for split in ("train", "valid", "test")]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    missing, mismatched = [], []
    for row in manifest:
        src = next((d / row["image"] for d in search_dirs if (d / row["image"]).exists()), None)
        if src is None:
            missing.append(row["image"])
            continue
        dst = args.out_dir / row["image"]
        shutil.copy2(src, dst)
        if hashlib.sha256(dst.read_bytes()).hexdigest() != row["sha256"]:
            mismatched.append(row["image"])

    print(f"Copied {len(manifest) - len(missing)}/{len(manifest)} images to {args.out_dir}")
    if mismatched:
        print(f"WARNING: {len(mismatched)} images differ from the hashes in manifest.csv "
              f"(e.g. {mismatched[0]}); results may not match the paper exactly.")
    if missing:
        print(f"ERROR: {len(missing)} images not found under {args.roboflow_dir} "
              f"(e.g. {missing[0]}). Is this the v5 YOLOv8 export?")
        sys.exit(1)


if __name__ == "__main__":
    main()
