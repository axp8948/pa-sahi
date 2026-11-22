"""
Unsliced full-image baseline for the VisDrone v2 benchmark.

One forward pass of YOLOv8s on each frame, at the same confidence used by
visDrone_benchmark.py. The detector's own NMS is the only suppression: there
are no tiles and no extra IoS merge. Slice count is 1.

Results are written under <output-root>/<weights>/.

Usage (from the repository root):
    python benchmark/run_full_inference.py --output-root results/reproduced/full_image
"""

import argparse
import csv
import json
import time
from pathlib import Path

import ultralytics
from ultralytics import YOLO

import visDrone_benchmark as bench

_REPO = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = _REPO / "results" / "reproduced" / "full_image"
RUNS = [
    ("coco", "yolov8s.pt"),
    ("finetuned", _REPO / "weights" / "yolov8s_visdrone_ft.pt"),
]
METHOD = "Full-image"


def predict_full_image(model, frame):
    """Same call the sliced runners use for their full-frame pass, alone."""
    t_start = time.time()
    results = model(frame, conf=bench.CONFIDENCE, verbose=False)
    dets = []
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            if cls_name not in bench.YOLO_VEHICLE_CLASSES:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            dets.append({
                "class": cls_name,
                "confidence": round(float(box.conf[0]), 3),
                "bbox": {
                    "x1": int(x1), "y1": int(y1),
                    "x2": int(x2), "y2": int(y2),
                },
            })
    return dets, time.time() - t_start


def discover_pairs():
    img_dir = Path(bench.IMAGE_DIR)
    ann_dir = Path(bench.ANNOTATION_DIR)
    image_files = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    pairs = []
    for img_path in image_files:
        ann_path = ann_dir / (img_path.stem + ".txt")
        if ann_path.exists():
            pairs.append((img_path, ann_path))
    return pairs


def summarize(runs, map_metrics):
    n = len(runs)
    return {
        "method": METHOD,
        "avg_detections": round(sum(r["final_detections"] for r in runs) / n, 1),
        "avg_gt": round(sum(r["gt_total"] for r in runs) / n, 1),
        "avg_slices": round(sum(r["num_slices"] for r in runs) / n, 1),
        "avg_time_sec": round(sum(r["time_sec"] for r in runs) / n, 2),
        "avg_far": round(sum(r["far_count"] for r in runs) / n, 1),
        "avg_mid": round(sum(r["mid_count"] for r in runs) / n, 1),
        "avg_near": round(sum(r["near_count"] for r in runs) / n, 1),
        "avg_confidence": round(sum(r["avg_confidence"] for r in runs) / n, 3),
        "avg_precision": round(sum(r["precision"] for r in runs) / n, 3),
        "avg_recall": round(sum(r["recall"] for r in runs) / n, 3),
        "avg_f1": round(sum(r["f1"] for r in runs) / n, 3),
        "avg_far_recall": round(sum(r["far_recall"] for r in runs) / n, 3),
        "avg_mid_recall": round(sum(r["mid_recall"] for r in runs) / n, 3),
        "avg_near_recall": round(sum(r["near_recall"] for r in runs) / n, 3),
        "mAP50": map_metrics["mAP50"],
        "mAP50_95": map_metrics["mAP50_95"],
    }


def write_outputs(out_dir, model_path, pairs, all_results, summary):
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "benchmark_version": "v2",
        "method": METHOD,
        "description": (
            "Unsliced full-image inference. One YOLOv8s forward pass per frame, "
            "confidence 0.25, detector NMS only, no tiles, slice count 1."
        ),
        "model": str(model_path),
        "confidence": bench.CONFIDENCE,
        "match_iou_threshold": bench.MATCH_IOU_THRESHOLD,
        "num_images": len(pairs),
        "postprocess": "detector NMS only",
        "versions": {"ultralytics": ultralytics.__version__},
    }
    with open(out_dir / "visdrone_results.json", "w") as f:
        json.dump({"config": config, "results": all_results, "summary": [summary]}, f, indent=2)

    with open(out_dir / "visdrone_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    fieldnames = list(all_results[0].keys())
    with open(out_dir / "visdrone_per_image.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    with open(out_dir / "visdrone_report.txt", "w") as f:
        f.write("VisDrone — unsliced full-image baseline\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Model: {model_path}\n")
        f.write(f"Method: {METHOD}\n")
        f.write("Post-processing: detector NMS only (no tiles, no IoS merge)\n")
        f.write(f"Confidence: {bench.CONFIDENCE}\n")
        f.write(f"Match IoU threshold: {bench.MATCH_IOU_THRESHOLD}\n")
        f.write(f"Images tested: {len(pairs)}\n\n")
        row = summary
        f.write(f"{'Method':<16} {'Dets':>5} {'GT':>5} {'Slc':>5} {'Time':>6} "
                f"{'Prec':>6} {'Rec':>6} {'F1':>6} {'mAP50':>7} {'mAP50-95':>9}\n")
        f.write("-" * 90 + "\n")
        f.write(f"{row['method']:<16} {row['avg_detections']:>5} "
                f"{row['avg_gt']:>5} {row['avg_slices']:>5} "
                f"{row['avg_time_sec']:>6} "
                f"{row['avg_precision']:>6.3f} {row['avg_recall']:>6.3f} "
                f"{row['avg_f1']:>6.3f} {row['mAP50']:>7.4f} "
                f"{row['mAP50_95']:>9.4f}\n")
        f.write(f"\nFar/Mid/Near recall: {row['avg_far_recall']} / "
                f"{row['avg_mid_recall']} / {row['avg_near_recall']}\n")


def run_one(label, model_path, pairs):
    print("=" * 70)
    print(f"FULL-IMAGE BASELINE  weights={label}  model={model_path}")
    print("=" * 70)
    model = YOLO(str(model_path))
    all_results = []
    dets_by_image = {}
    gts_by_image = {}

    for img_idx, (img_path, ann_path) in enumerate(pairs):
        frame = bench.load_frame(str(img_path))
        img_h, img_w = frame.shape[:2]
        gt_boxes, gt_counts = bench.parse_visdrone_annotations(ann_path, img_h, img_w)
        gt_far, gt_mid, gt_near, gt_total = gt_counts

        dets, elapsed = predict_full_image(model, frame)
        far, mid, near = bench.count_by_region(dets, img_h)
        pr = bench.match_detections_by_region(
            dets, gt_boxes, img_h, bench.MATCH_IOU_THRESHOLD
        )
        dets_by_image[img_path.name] = dets
        gts_by_image[img_path.name] = gt_boxes
        all_results.append({
            "image": img_path.name,
            "method": METHOD,
            "weights": label,
            "type": "full_image",
            "slice_size": "full",
            "num_slices": 1,
            "final_detections": len(dets),
            "gt_total": gt_total,
            "far_count": far, "gt_far": gt_far,
            "mid_count": mid, "gt_mid": gt_mid,
            "near_count": near, "gt_near": gt_near,
            "avg_confidence": bench.avg_confidence(dets),
            "time_sec": round(elapsed, 2),
            "precision": pr["overall"]["precision"],
            "recall": pr["overall"]["recall"],
            "f1": pr["overall"]["f1"],
            "far_precision": pr["far"]["precision"],
            "far_recall": pr["far"]["recall"],
            "mid_precision": pr["mid"]["precision"],
            "mid_recall": pr["mid"]["recall"],
            "near_precision": pr["near"]["precision"],
            "near_recall": pr["near"]["recall"],
        })
        if (img_idx + 1) % 25 == 0 or img_idx == 0:
            print(f"  [{img_idx + 1}/{len(pairs)}] {img_path.name}  "
                  f"{img_w}x{img_h}  dets={len(dets)}  "
                  f"P={pr['overall']['precision']:.3f} "
                  f"R={pr['overall']['recall']:.3f}  {elapsed:.2f}s")

    print("Computing mAP...")
    map_metrics = bench.compute_map_metrics(dets_by_image, gts_by_image)
    summary = summarize(all_results, map_metrics)
    summary["weights"] = label
    out_dir = OUTPUT_ROOT / label
    write_outputs(out_dir, model_path, pairs, all_results, summary)
    print(f"  {label}: P={summary['avg_precision']} R={summary['avg_recall']} "
          f"F1={summary['avg_f1']} mAP50={summary['mAP50']} "
          f"mAP50-95={summary['mAP50_95']} "
          f"far/mid/near R={summary['avg_far_recall']}/"
          f"{summary['avg_mid_recall']}/{summary['avg_near_recall']}")
    print(f"Saved: {out_dir}")
    return summary


def main():
    global OUTPUT_ROOT
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-root", default=str(OUTPUT_ROOT))
    ap.add_argument("--image-dir", default=bench.IMAGE_DIR)
    ap.add_argument("--annotation-dir", default=bench.ANNOTATION_DIR)
    args = ap.parse_args()
    OUTPUT_ROOT = Path(args.output_root)
    bench.IMAGE_DIR = args.image_dir
    bench.ANNOTATION_DIR = args.annotation_dir

    pairs = discover_pairs()
    if not pairs:
        raise SystemExit("No image/annotation pairs found.")
    print(f"Found {len(pairs)} image/annotation pairs")
    summaries = [run_one(label, path, pairs) for label, path in RUNS]

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    fieldnames = list(summaries[0].keys())
    with open(OUTPUT_ROOT / "visdrone_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)
    print(f"Saved: {OUTPUT_ROOT / 'visdrone_summary.csv'}")


if __name__ == "__main__":
    main()
