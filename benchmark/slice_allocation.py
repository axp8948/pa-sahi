"""
Slice allocation per image third (far / mid / near) for every sliced method.

Uses the exact tiling code of visDrone_benchmark.py on the same 422 images, so
the totals reproduce the Slices column of the benchmark (full-frame pass
included). No detector is run: slice counts depend only on image geometry.

Tiles of the uniform methods that span two thirds are split between them in
proportion to their vertical overlap. PA-SAHI tiles never cross a strip, and
the strips coincide with the evaluation thirds.

Usage (from the repository root):
    python benchmark/slice_allocation.py
Writes results/reproduced/slice_allocation.csv.
"""

import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image
from sahi.slicing import get_slice_bboxes

import visDrone_benchmark as vb

DETECTOR_INPUT = 640  # COCO weights; magnification scales by 1.5 for the 960 px fine-tuned weights
OUT_CSV = vb._REPO / "results" / "reproduced" / "slice_allocation.csv"


def sahi_rects(W, H, cfg):
    return [tuple(b) for b in get_slice_bboxes(
        image_height=H, image_width=W,
        slice_height=cfg["slice_size"], slice_width=cfg["slice_size"],
        auto_slice_resolution=False,
        overlap_height_ratio=cfg["overlap"], overlap_width_ratio=cfg["overlap"],
    )]


def asahi_rects(W, H, restrict_size, overlap):
    """Same grid as vb.run_asahi."""
    l = overlap
    p, _ = vb.compute_asahi_slice_size(W, H, restrict_size, l)
    stride = p * (1 - l)
    a = max(1, math.ceil((W - p * l) / (p * (1 - l))))
    b = max(1, math.ceil((H - p * l) / (p * (1 - l))))
    xs = [int(i * stride) for i in range(a)]
    ys = [int(j * stride) for j in range(b)]
    xs[-1] = max(0, W - p)
    ys[-1] = max(0, H - p)
    xs = list(dict.fromkeys(xs))
    ys = list(dict.fromkeys(ys))
    rects = []
    for sy in ys:
        for sx in xs:
            sy2 = min(sy + p, H); sy1 = max(0, sy2 - p)
            sx2 = min(sx + p, W); sx1 = max(0, sx2 - p)
            rects.append((sx1, sy1, sx2, sy2))
    return rects


def adaptive_rects(W, H, cfg):
    scaled = vb.scale_adaptive_config(cfg, W, H)
    frame = np.zeros((H, W, 3), np.uint8)
    slices = vb.generate_adaptive_slices(frame, vb.build_strips(H, scaled["strips"]))
    return [(x, y, x + tw, y + th) for (_, x, y, tw, th, _) in slices]


def allocate(rects, H):
    bounds = [0, H / 3, 2 * H / 3, H]
    counts = np.zeros(3)
    zooms = [[], [], []]
    for (x1, y1, x2, y2) in rects:
        h = y2 - y1
        for r in range(3):
            counts[r] += max(0, min(y2, bounds[r + 1]) - max(y1, bounds[r])) / h
        cy = (y1 + y2) / 2
        region = 0 if cy < bounds[1] else (1 if cy < bounds[2] else 2)
        zooms[region].append(DETECTOR_INPUT / max(x2 - x1, y2 - y1))
    return counts, zooms


def main():
    img_dir, ann_dir = Path(vb.IMAGE_DIR), Path(vb.ANNOTATION_DIR)
    images = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    images = [p for p in images if (ann_dir / (p.stem + ".txt")).exists()]

    methods = ([c["name"] for c in vb.SAHI_CONFIGS] + ["ASAHI"]
               + [c["name"] for c in vb.ADAPTIVE_CONFIGS])
    counts = {m: np.zeros(3) for m in methods}
    zooms = {m: [[], [], []] for m in methods}

    for path in images:
        W, H = Image.open(path).size
        rects = {c["name"]: sahi_rects(W, H, c) for c in vb.SAHI_CONFIGS}
        asahi_cfg = vb.ASAHI_CONFIGS[0]
        rects["ASAHI"] = asahi_rects(W, H, asahi_cfg["restrict_size"], asahi_cfg["overlap"])
        for c in vb.ADAPTIVE_CONFIGS:
            rects[c["name"]] = adaptive_rects(W, H, c)
        for m in methods:
            c, z = allocate(rects[m], H)
            counts[m] += c
            for r in range(3):
                zooms[m][r] += z[r]

    n = len(images)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "far", "mid", "near", "total_with_full_frame",
                    "far_share", "zoom_far", "zoom_mid", "zoom_near"])
        print(f"{n} images")
        print(f"{'method':12s}  far   mid  near  total  far%  zoom far/mid/near")
        for m in methods:
            far, mid, near = counts[m] / n
            total = far + mid + near + 1
            share = far / (far + mid + near)
            z = [float(np.mean(v)) for v in zooms[m]]
            w.writerow([m, f"{far:.1f}", f"{mid:.1f}", f"{near:.1f}", f"{total:.1f}",
                        f"{share:.2f}", f"{z[0]:.2f}", f"{z[1]:.2f}", f"{z[2]:.2f}"])
            print(f"{m:12s} {far:5.1f} {mid:5.1f} {near:5.1f} {total:6.1f}  {100*share:3.0f}%"
                  f"  {z[0]:.2f}/{z[1]:.2f}/{z[2]:.2f}")
    print(f"wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
