"""
Geometry checks for the v2 tiling, run on the native resolution of every
benchmark image (no detector inference):

  1. Every PA-SAHI configuration covers 100% of each strip, and every tile
     lies inside its strip.
  2. The uniform grid used by the "ios_nms" SAHI baseline is identical to the
     grid produced by SAHI's own get_slice_bboxes.
  3. ASAHI tiles cover the whole frame.

Also prints mean slices per image (including the full-frame pass) next to the
counts recorded in the published COCO results (results/paper/coco).

Usage (from the repository root):
    python benchmark/verify_tiling.py
"""
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from sahi.slicing import get_slice_bboxes

import visDrone_benchmark as vb

ORIGINAL_RESULTS = vb._REPO / "results" / "paper" / "coco" / "visdrone_results.json"


def image_sizes():
    img_dir = Path(vb.IMAGE_DIR)
    ann_dir = Path(vb.ANNOTATION_DIR)
    sizes = {}
    for p in sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png")):
        if not (ann_dir / (p.stem + ".txt")).exists():
            continue
        h, w = cv2.imread(str(p)).shape[:2]
        sizes[p.name] = w, h
    return sizes


def adaptive_rects(w, h, strips):
    frame = np.zeros((h, w, 1), np.uint8)
    out = []
    for _, x0, y0, tw, th, k in vb.generate_adaptive_slices(frame, vb.build_strips(h, strips)):
        x1, y1 = min(x0 + tw, w), min(y0 + th, h)
        out.append((x0, y0, x1, y1, k))
    return out


def main():
    sizes = image_sizes()
    print(f"{len(sizes)} images; resolutions: "
          + ", ".join(f"{w}x{h} ({n})" for (w, h), n in Counter(sizes.values()).most_common()))

    failures = []
    slice_counts = {}

    for cfg in vb.ADAPTIVE_CONFIGS:
        counts = []
        for name, (w, h) in sizes.items():
            strips = vb.scale_adaptive_config(cfg, w, h)["strips"]
            rects = adaptive_rects(w, h, strips)
            counts.append(len(rects) + 1)
            for k, (ys, ye, _, _) in enumerate(vb.build_strips(h, strips)):
                mask = np.zeros((ye - ys, w), bool)
                for x0, y0, x1, y1, kk in rects:
                    if kk != k:
                        continue
                    if y0 < ys or y1 > ye or x0 < 0 or x1 > w:
                        failures.append(f"{cfg['name']} {name}: tile outside strip {k}")
                    mask[y0 - ys:y1 - ys, x0:x1] = True
                if not mask.all():
                    failures.append(f"{cfg['name']} {name}: strip {k} "
                                    f"{100 * (1 - mask.mean()):.2f}% uncovered")
        slice_counts[cfg["name"]] = counts

    for cfg in vb.SAHI_CONFIGS:
        s, o = cfg["slice_size"], cfg["overlap"]
        counts = []
        for name, (w, h) in sizes.items():
            ours = sorted((x0, y0, x1, y1) for x0, y0, x1, y1, _ in
                          adaptive_rects(w, h, [(0.0, 1.0, s, o)]))
            lib = sorted(tuple(b) for b in get_slice_bboxes(
                image_height=h, image_width=w, slice_height=s, slice_width=s,
                auto_slice_resolution=False, overlap_height_ratio=o, overlap_width_ratio=o))
            if ours != lib:
                failures.append(f"{cfg['name']} {name}: ios_nms grid differs from SAHI library grid")
            counts.append(len(lib) + 1)
        slice_counts[cfg["name"]] = counts

    for cfg in vb.ASAHI_CONFIGS:
        for name, (w, h) in sizes.items():
            p, _ = vb.compute_asahi_slice_size(w, h, cfg["restrict_size"], cfg["overlap"])
            stride = p * (1 - cfg["overlap"])
            a = max(1, int(np.ceil((w - p * cfg["overlap"]) / stride)))
            b = max(1, int(np.ceil((h - p * cfg["overlap"]) / stride)))
            xs = [int(i * stride) for i in range(a)]
            ys = [int(j * stride) for j in range(b)]
            xs[-1], ys[-1] = max(0, w - p), max(0, h - p)
            mask = np.zeros((h, w), bool)
            for y in ys:
                for x in xs:
                    mask[y:y + p, x:x + p] = True
            if not mask.all():
                failures.append(f"{cfg['name']} {name}: {100 * (1 - mask.mean()):.2f}% uncovered")

    original = {}
    if ORIGINAL_RESULTS.exists():
        for r in json.load(open(ORIGINAL_RESULTS))["results"]:
            original.setdefault(r["method"], []).append(r["num_slices"])

    print("\nMean slices per image (incl. full-frame pass):")
    print(f"  {'Method':<12} {'published':>9} {'computed':>9}")
    for m, c in slice_counts.items():
        o = original.get(m)
        print(f"  {m:<12} {np.mean(o) if o else float('nan'):>9.1f} {np.mean(c):>9.1f}")

    if failures:
        print(f"\nFAILED: {len(failures)} problems")
        for f in failures[:20]:
            print("  " + f)
        raise SystemExit(1)
    print("\nAll checks passed: full strip coverage, tiles inside strips, "
          "SAHI ios_nms grid == SAHI library grid, ASAHI full coverage.")


if __name__ == "__main__":
    main()
