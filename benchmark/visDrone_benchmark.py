"""
VisDrone benchmark: full-image, uniform SAHI, ASAHI and PA-SAHI
================================================================
Runs every method on the 422-image VisDrone subset and scores it against the
YOLO-format ground truth: precision, recall and F1 (per image, then averaged),
per-region (far/mid/near thirds) precision and recall, and dataset-level
mAP50 / mAP50-95.

Implementation notes:
  1. Tile positions follow p_i = i*delta, i = 0..ceil((L-s)/delta), with the
     last position set to L - s. This is the same rule SAHI uses, so PA-SAHI
     and uniform SAHI share one tiler.
  2. Strip boundaries are exact thirds (1/3, 2/3), so the PA-SAHI strips
     coincide with the far/mid/near evaluation regions.
  3. Resolution scaling (paper Eq. 4) is applied to every image.
  4. Tile height is capped at the strip height.
  5. Defaults match the paper protocol at threshold 0.5: SAHI library greedy
     non-maximum merging with IoS, ASAHI class-wise Cluster-DIoU-NMS, and
     PA-SAHI class-agnostic greedy IoS NMS. --published-baselines forces the
     same settings (kept for compatibility). --matched-shared-nms switches to
     a shared IoS NMS ablation at 0.2 (not used for the paper tables).
  6. SAHI slice counts come from SAHI's own get_slice_bboxes.

YOLO annotation format (per line, space-separated):
  <class_id> <x_center_norm> <y_center_norm> <width_norm> <height_norm>

Class mapping (from data.yaml):
  0=awning-tricycle, 1=bicycle, 2=bus, 3=car, 4=motor,
  5=pedestrian, 6=people, 7=tricycle, 8=truck, 9=van

Expected folder structure (see data/visdrone_subset/README.md):
  data/visdrone_subset/
    images/  *.jpg   (images)
    labels/  *.txt   (annotations, same stem as image)

Usage (from the repository root):
    python benchmark/visDrone_benchmark.py --model yolov8s.pt \
        --no-visualization --output-dir results/reproduced/coco
    (see scripts/run_paper_benchmarks.sh for every run in the paper)
"""

from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent

# ============================================================
# CONFIGURATION (paths, model, SAHI post-processing and output
# directory can be overridden from the command line)
# ============================================================

IMAGE_DIR = str(_REPO / "data" / "visdrone_subset" / "images")
ANNOTATION_DIR = str(_REPO / "data" / "visdrone_subset" / "labels")

# How many images to benchmark (None = all images found)
MAX_IMAGES = None

# COCO-pretrained YOLOv8s; Ultralytics downloads it on first use.
MODEL_PATH = "yolov8s.pt"
# None picks cuda, then mps, then cpu.
DEVICE = None
CONFIDENCE = 0.25

# YOLO-format class IDs that count as vehicles (from data.yaml)
# 0=awning-tricycle, 1=bicycle, 2=bus, 3=car, 4=motor,
# 5=pedestrian, 6=people, 7=tricycle, 8=truck, 9=van
VISDRONE_VEHICLE_CATS = {2, 3, 4, 8, 9}  # bus, car, motor, truck, van
# Detector names that count as vehicles. COCO calls a motorcycle
# "motorcycle"; the VisDrone fine-tune calls it "motor" and also emits "van".
YOLO_VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "motor", "van"}

# ---- Reference resolution for configs (configs are tuned for this size) ----
REF_WIDTH = 1920
REF_HEIGHT = 1080

# REF_WIDTH = 4032
# REF_HEIGHT = 3024

# ---- Standard SAHI configurations (base sizes for 1920x1080) ----
SAHI_CONFIGS = [
    {"name": "SAHI-320",  "slice_size": 320,  "overlap": 0.2},
    {"name": "SAHI-480",  "slice_size": 480,  "overlap": 0.2},
]

# ---- PA-SAHI configs (Table 2 of the paper), defined at 1920x1080 ----
# Strip boundaries are exact thirds so that the PA-SAHI strips coincide with
# the far/mid/near evaluation regions (which use H/3 and 2H/3).
_T1, _T2 = 1.0 / 3.0, 2.0 / 3.0
ADAPTIVE_CONFIGS = [
    {
        "name": "Adaptive-A",
        "strips": [
            (0.0, _T1, 320, 0.20),
            (_T1, _T2, 480, 0.15),
            (_T2, 1.0, 620, 0.10),
        ],
    },
    {
        "name": "Adaptive-B",
        "strips": [
            (0.0, _T1, 480, 0.20),
            (_T1, _T2, 580, 0.15),
            (_T2, 1.0, 720, 0.10),
        ],
    },
    {
        "name": "Adaptive-C",
        "strips": [
            (0.0, _T1, 520, 0.20),
            (_T1, _T2, 640, 0.15),
            (_T2, 1.0, 760, 0.10),
        ],
    },
]

# ---- ASAHI configs (Zhang et al., 2023) ----
# ASAHI computes slice size adaptively to hit a fixed patch count (6 or 12)
# based on image resolution. No manual size tuning needed — resolution-driven.
# restrict_size controls the LS threshold that switches between 6 and 12 patches.
ASAHI_CONFIGS = [
    {"name": "ASAHI-paper",  "restrict_size": 512, "overlap": 0.2},  # paper defaults
]

# ---- NMS ----
# Defaults match the paper protocol (τ = 0.5, published merges).
# --matched-shared-nms switches to a shared IoS ablation at 0.2.
NMS_THRESHOLD = 0.5
USE_IOS = True
SAHI_MATCH_THRESHOLD = 0.5
ASAHI_NMS = "cluster_diou"
PA_SAHI_NMS_THRESHOLD = 0.5

# ---- Post-processing for the uniform SAHI baselines ----
#   "greedynmm": reference SAHI library (get_sliced_prediction), class-wise
#                greedy non-maximum merging with IoS (paper default at 0.5).
#   "ios_nms":   uniform tiling through the same in-house pipeline as PA-SAHI
#                and ASAHI (vehicle-class filter, then class-agnostic greedy
#                IoS NMS), so every method shares identical post-processing.
SAHI_POSTPROCESS = "greedynmm"

# ---- IoU threshold for matching detections to ground truth ----
MATCH_IOU_THRESHOLD = 0.5

# ---- Output ----
SAVE_SIDE_BY_SIDE = True
DRAW_SLICES = True
OUTPUT_DIR = "visdrone_results"

# Strip colors for slice visualization (BGR)
STRIP_COLORS = [
    (0, 0, 200),       # strip 0 (far)   — red
    (0, 165, 255),     # strip 1 (mid)   — orange
    (255, 200, 0),     # strip 2 (near)  — cyan
    (200, 0, 200),     # strip 3 (extra) — magenta
]

# ============================================================
# CODE
# ============================================================

import argparse
import cv2
import csv
import json
import math
import time
from collections import defaultdict
import numpy as np
import sahi
import ultralytics
from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from sahi.slicing import get_slice_bboxes


# -----------------------
# AUTO-SCALING FOR MIXED RESOLUTIONS
# -----------------------
def _resolution_scale(img_w, img_h):
    """
    Scale factor based on the smaller of width/height ratios.

    Uses the formula s' = s * min(W', H') / min(W_ref, H_ref) (paper methodology).
    Choosing the smaller dimension's ratio prevents over-scaling on tall/narrow
    or wide/short images and keeps tiles within the frame.
    """
    return min(img_w, img_h) / min(REF_WIDTH, REF_HEIGHT)


def scale_sahi_config(cfg, img_w, img_h):
    """
    Standard SAHI uses a globally-fixed slice size regardless of image
    resolution — that uniform tiling is the baseline we are comparing against.
    This function is intentionally a no-op; kept for call-site symmetry with
    scale_adaptive_config.
    """
    del img_w, img_h
    return cfg


def scale_adaptive_config(cfg, img_w, img_h):
    """Scale an adaptive config's slice sizes by the resolution ratio."""
    ratio = _resolution_scale(img_w, img_h)
    scaled_strips = [
        (fs, fe, max(64, int(ss * ratio)), ov)
        for (fs, fe, ss, ov) in cfg["strips"]
    ]
    return {**cfg, "strips": scaled_strips}


# -----------------------
# VISDRONE ANNOTATION PARSER
# -----------------------
def parse_visdrone_annotations(ann_path, img_h, img_w, vehicle_cats=None):
    """
    Parse a YOLO-format annotation file and return vehicle bounding boxes
    with per-region (far/mid/near) ground truth counts.

    YOLO format: <class_id> <x_center_norm> <y_center_norm> <w_norm> <h_norm>

    Returns:
        gt_boxes: list of {"x1", "y1", "x2", "y2", "category"}
        gt_counts: (far, mid, near, total)
    """
    if vehicle_cats is None:
        vehicle_cats = VISDRONE_VEHICLE_CATS

    gt_boxes = []
    with open(ann_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue

            category = int(parts[0])
            if category not in vehicle_cats:
                continue

            xc = float(parts[1]) * img_w
            yc = float(parts[2]) * img_h
            w = float(parts[3]) * img_w
            h = float(parts[4]) * img_h

            gt_boxes.append({
                "x1": int(xc - w / 2),
                "y1": int(yc - h / 2),
                "x2": int(xc + w / 2),
                "y2": int(yc + h / 2),
                "category": category,
            })

    # Count by region (vertical thirds)
    t1 = img_h / 3
    t2 = 2 * img_h / 3
    far, mid, near = 0, 0, 0
    for box in gt_boxes:
        cy = (box["y1"] + box["y2"]) / 2
        if cy < t1:
            far += 1
        elif cy < t2:
            mid += 1
        else:
            near += 1

    return gt_boxes, (far, mid, near, len(gt_boxes))


# -----------------------
# PRECISION / RECALL via IoU MATCHING
# -----------------------
def compute_iou(box_a, box_b):
    """Compute IoU between two boxes (each a dict with x1,y1,x2,y2)."""
    x1 = max(box_a["x1"], box_b["x1"])
    y1 = max(box_a["y1"], box_b["y1"])
    x2 = min(box_a["x2"], box_b["x2"])
    y2 = min(box_a["y2"], box_b["y2"])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = (box_a["x2"] - box_a["x1"]) * (box_a["y2"] - box_a["y1"])
    area_b = (box_b["x2"] - box_b["x1"]) * (box_b["y2"] - box_b["y1"])
    return inter / (area_a + area_b - inter)


def match_detections_to_gt(detections, gt_boxes, iou_threshold=0.5):
    """
    Greedy matching of detections to ground truth boxes.
    Returns (true_positives, false_positives, false_negatives).
    Also returns per-region (far/mid/near) TP/FP/FN if img_h is inferrable.
    """
    # Sort detections by confidence (highest first)
    sorted_dets = sorted(detections, key=lambda d: d["confidence"], reverse=True)

    matched_gt = set()
    tp = 0
    fp = 0

    for det in sorted_dets:
        best_iou = 0.0
        best_gt_idx = -1

        for gi, gt in enumerate(gt_boxes):
            if gi in matched_gt:
                continue
            iou = compute_iou(det["bbox"], gt)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gi

        if best_iou >= iou_threshold and best_gt_idx >= 0:
            tp += 1
            matched_gt.add(best_gt_idx)
        else:
            fp += 1

    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn


def match_detections_by_region(detections, gt_boxes, img_h, iou_threshold=0.5):
    """
    Compute TP/FP/FN per region (far/mid/near) by splitting both
    detections and GT into regions first, then matching within each.
    """
    t1 = img_h / 3
    t2 = 2 * img_h / 3

    def region_of(box):
        cy = (box["y1"] + box["y2"]) / 2
        if cy < t1:
            return "far"
        elif cy < t2:
            return "mid"
        return "near"

    # Split detections by region
    det_by_region = {"far": [], "mid": [], "near": []}
    for d in detections:
        det_by_region[region_of(d["bbox"])].append(d)

    # Split GT by region
    gt_by_region = {"far": [], "mid": [], "near": []}
    for g in gt_boxes:
        gt_by_region[region_of(g)].append(g)

    results = {}
    for region in ["far", "mid", "near"]:
        tp, fp, fn = match_detections_to_gt(
            det_by_region[region], gt_by_region[region], iou_threshold
        )
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        results[region] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "gt_count": len(gt_by_region[region]),
            "det_count": len(det_by_region[region]),
        }

    # Overall
    total_tp = sum(results[r]["tp"] for r in results)
    total_fp = sum(results[r]["fp"] for r in results)
    total_fn = sum(results[r]["fn"] for r in results)
    total_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    total_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    total_f1 = 2 * total_p * total_r / (total_p + total_r) if (total_p + total_r) > 0 else 0.0
    results["overall"] = {
        "tp": total_tp, "fp": total_fp, "fn": total_fn,
        "precision": round(total_p, 3),
        "recall": round(total_r, 3),
        "f1": round(total_f1, 3),
        "gt_count": len(gt_boxes),
        "det_count": len(detections),
    }

    return results


# -----------------------
# mAP COMPUTATION
# -----------------------
def compute_ap_at_iou(dets_by_image, gts_by_image, iou_threshold):
    """
    Compute Average Precision at a single IoU threshold using COCO-style
    101-point interpolation across all images.

    dets_by_image : {image_name: [{"confidence": float, "bbox": {x1,y1,x2,y2}}, ...]}
    gts_by_image  : {image_name: [{"x1","y1","x2","y2"}, ...]}

    Detections are sorted globally by confidence (descending), then matched
    greedily to GT boxes per image. Each GT box can be matched at most once.
    """
    # Flatten all detections across images
    all_dets = []
    for img_name, dets in dets_by_image.items():
        for det in dets:
            all_dets.append({
                "img_name": img_name,
                "confidence": det["confidence"],
                "bbox": det["bbox"],
            })

    total_gt = sum(len(gts) for gts in gts_by_image.values())
    if total_gt == 0 or not all_dets:
        return 0.0

    all_dets.sort(key=lambda d: d["confidence"], reverse=True)

    matched_gt = {img_name: set() for img_name in gts_by_image}
    tp_arr = []
    fp_arr = []

    for det in all_dets:
        img_name = det["img_name"]
        gt_boxes = gts_by_image.get(img_name, [])

        best_iou = 0.0
        best_gt_idx = -1
        for gi, gt in enumerate(gt_boxes):
            if gi in matched_gt[img_name]:
                continue
            iou = compute_iou(det["bbox"], gt)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gi

        if best_iou >= iou_threshold and best_gt_idx >= 0:
            matched_gt[img_name].add(best_gt_idx)
            tp_arr.append(1)
            fp_arr.append(0)
        else:
            tp_arr.append(0)
            fp_arr.append(1)

    tp_cum = np.cumsum(tp_arr).astype(float)
    fp_cum = np.cumsum(fp_arr).astype(float)
    recalls = tp_cum / total_gt
    precisions = tp_cum / (tp_cum + fp_cum)

    # 101-point interpolation (COCO standard)
    ap = 0.0
    for t in np.linspace(0.0, 1.0, 101):
        mask = recalls >= t
        p = float(np.max(precisions[mask])) if mask.any() else 0.0
        ap += p / 101.0

    return round(ap, 4)


def compute_map_metrics(dets_by_image, gts_by_image):
    """
    Compute mAP50 and mAP50-95 for the vehicle class across all images.

    mAP50    — AP at IoU threshold 0.50
    mAP50-95 — mean AP across IoU thresholds 0.50, 0.55, ..., 0.95 (10 values)
    """
    ap50 = compute_ap_at_iou(dets_by_image, gts_by_image, 0.50)
    aps = [
        compute_ap_at_iou(dets_by_image, gts_by_image, round(t, 2))
        for t in np.arange(0.50, 1.00, 0.05)
    ]
    return {
        "mAP50": ap50,
        "mAP50_95": round(float(np.mean(aps)), 4),
    }


# -----------------------
# SHARED UTILITIES
# -----------------------
def load_frame(path):
    path = Path(path)
    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError(f"Failed to load: {path}")
    return frame


def compute_overlap(box_a, box_b, use_ios=False):
    x1 = max(box_a["x1"], box_b["x1"])
    y1 = max(box_a["y1"], box_b["y1"])
    x2 = min(box_a["x2"], box_b["x2"])
    y2 = min(box_a["y2"], box_b["y2"])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = (box_a["x2"] - box_a["x1"]) * (box_a["y2"] - box_a["y1"])
    area_b = (box_b["x2"] - box_b["x1"]) * (box_b["y2"] - box_b["y1"])
    if use_ios:
        return inter / min(area_a, area_b)
    return inter / (area_a + area_b - inter)


def nms_filter(detections, threshold, use_ios=False):
    sorted_dets = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    keep = []
    for det in sorted_dets:
        is_dup = False
        for kept in keep:
            if compute_overlap(det["bbox"], kept["bbox"], use_ios) >= threshold:
                is_dup = True
                break
        if not is_dup:
            keep.append(det)
    return keep


def _pairwise_diou(boxes):
    """DIoU = IoU - (center distance)^2 / (enclosing-box diagonal)^2."""
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    xx1 = np.maximum(x1[:, None], x1[None, :])
    yy1 = np.maximum(y1[:, None], y1[None, :])
    xx2 = np.minimum(x2[:, None], x2[None, :])
    yy2 = np.minimum(y2[:, None], y2[None, :])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    union = areas[:, None] + areas[None, :] - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    rho2 = (cx[:, None] - cx[None, :]) ** 2 + (cy[:, None] - cy[None, :]) ** 2
    ex1 = np.minimum(x1[:, None], x1[None, :])
    ey1 = np.minimum(y1[:, None], y1[None, :])
    ex2 = np.maximum(x2[:, None], x2[None, :])
    ey2 = np.maximum(y2[:, None], y2[None, :])
    c2 = np.maximum((ex2 - ex1) ** 2 + (ey2 - ey1) ** 2, 1e-7)
    return iou - rho2 / c2


def _cluster_diou_one(dets, threshold):
    """Zheng et al. Cluster-DIoU-NMS. A box is kept when its best DIoU with a
    higher-scoring box is <= threshold. A suppressed box does not suppress others.
    """
    n = len(dets)
    if n <= 1:
        return list(dets)
    order = sorted(range(n), key=lambda i: dets[i]["confidence"], reverse=True)
    boxes = np.array(
        [[dets[i]["bbox"]["x1"], dets[i]["bbox"]["y1"],
          dets[i]["bbox"]["x2"], dets[i]["bbox"]["y2"]] for i in order],
        dtype=np.float64,
    )
    diou = np.triu(_pairwise_diou(boxes), k=1)
    updated = diou.copy()
    max_with_higher = np.zeros(n, dtype=np.float64)
    for _ in range(200):
        previous = updated
        max_with_higher = previous.max(axis=0)
        row_keep = (max_with_higher <= threshold).astype(np.float64)[:, None]
        updated = diou * row_keep
        if np.array_equal(previous, updated):
            break
    return [dets[order[i]] for i in range(n) if max_with_higher[i] <= threshold]


def cluster_diou_nms(dets, threshold=0.5, class_wise=True):
    """ASAHI's published merge: class-wise Cluster-DIoU-NMS at 0.5."""
    if not class_wise:
        return _cluster_diou_one(dets, threshold)
    groups = defaultdict(list)
    for det in dets:
        groups[det["class"]].append(det)
    kept = []
    for group in groups.values():
        kept.extend(_cluster_diou_one(group, threshold))
    return kept


def count_by_region(detections, img_h):
    far, mid, near = 0, 0, 0
    t1 = img_h / 3
    t2 = 2 * img_h / 3
    for d in detections:
        cy = (d["bbox"]["y1"] + d["bbox"]["y2"]) / 2
        if cy < t1:
            far += 1
        elif cy < t2:
            mid += 1
        else:
            near += 1
    return far, mid, near


def avg_confidence(detections):
    if not detections:
        return 0.0
    return round(sum(d["confidence"] for d in detections) / len(detections), 3)


# -----------------------
# TILE POSITIONS (shared by PA-SAHI, SAHI-ios_nms)
# -----------------------
def compute_stride(slice_size, overlap):
    """delta = floor(s * (1 - o)); the epsilon guards against float round-down."""
    return max(1, int(slice_size * (1.0 - overlap) + 1e-9))


def generate_positions(total_length, slice_size, stride):
    """
    Tile start positions along one axis of length L for tile size s, stride delta:

        p_i = i * delta,  i = 0, ..., ceil((L - s) / delta),

    with the last position replaced by L - s so the final tile ends exactly
    at the boundary. Consecutive positions differ by at most delta <= s, so the
    axis is covered without gaps or padding. This is the same rule SAHI's
    get_slice_bboxes uses for its uniform grid.
    """
    if slice_size >= total_length:
        return [0]
    last = total_length - slice_size
    n_steps = -(-last // stride)  # ceil((L - s) / delta)
    return [i * stride for i in range(n_steps)] + [last]


# -----------------------
# STANDARD SAHI RUNNER
# -----------------------
def _vehicle_dets_from_sahi(result):
    detections = []
    for p in result.object_prediction_list:
        if p.category.name in YOLO_VEHICLE_CLASSES:
            detections.append({
                "class": p.category.name,
                "confidence": round(p.score.value, 3),
                "bbox": {
                    "x1": int(p.bbox.minx),
                    "y1": int(p.bbox.miny),
                    "x2": int(p.bbox.maxx),
                    "y2": int(p.bbox.maxy),
                },
            })
    return detections


def run_standard_sahi(sahi_model, yolo_model, frame, slice_size, overlap,
                      postprocess=None):
    """
    Uniform SAHI baseline.

    postprocess="greedynmm": reference SAHI library, class-wise greedy NMM.
    postprocess="ios_nms":   same uniform grid, run through the PA-SAHI
                             pipeline as a single full-height strip, so the
                             detector calls, vehicle filter and IoS NMS are
                             identical to PA-SAHI and ASAHI.
    """
    postprocess = postprocess or SAHI_POSTPROCESS
    img_h, img_w = frame.shape[:2]

    if postprocess == "ios_nms":
        dets, num_slices, t_elapsed, _, slice_rects = run_adaptive(
            yolo_model, frame, [(0.0, 1.0, slice_size, overlap)]
        )
        slice_rects = [(x1, y1, x2, y2, 0) for (x1, y1, x2, y2, _) in slice_rects]
        return dets, num_slices, t_elapsed, slice_rects

    if postprocess != "greedynmm":
        raise ValueError(f"Unknown SAHI post-processing: {postprocess}")

    # Exact tile grid used by the library (for slice counts / visualization).
    bboxes = get_slice_bboxes(
        image_height=img_h, image_width=img_w,
        slice_height=slice_size, slice_width=slice_size,
        auto_slice_resolution=False,
        overlap_height_ratio=overlap, overlap_width_ratio=overlap,
    )
    slice_rects = [(x1, y1, x2, y2, 0) for (x1, y1, x2, y2) in bboxes]

    # SAHI expects RGB numpy input. Passing the decoded frame directly avoids
    # the lossy JPEG re-encode of the original implementation.
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    t_start = time.time()
    result = get_sliced_prediction(
        rgb,
        sahi_model,
        slice_height=slice_size,
        slice_width=slice_size,
        overlap_height_ratio=overlap,
        overlap_width_ratio=overlap,
        perform_standard_pred=True,
        postprocess_type="GREEDYNMM",
        postprocess_match_metric="IOS" if USE_IOS else "IOU",
        postprocess_match_threshold=(
            NMS_THRESHOLD if SAHI_MATCH_THRESHOLD is None else SAHI_MATCH_THRESHOLD
        ),
        verbose=0,
    )
    t_elapsed = time.time() - t_start

    return _vehicle_dets_from_sahi(result), len(bboxes) + 1, t_elapsed, slice_rects


# -----------------------
# ADAPTIVE SAHI RUNNER
# -----------------------
def build_strips(img_h, strip_fracs):
    return [
        (int(fs * img_h), int(fe * img_h), ss, ov)
        for (fs, fe, ss, ov) in strip_fracs
    ]


def generate_adaptive_slices(frame, strips):
    """
    Tile each strip such that every tile lies entirely within its strip.

    Tile width  = slice_size (the configured size for the strip).
    Tile height = min(slice_size, strip_h) — capped at the strip so tiles never
    spill into a neighbouring strip. When slice_size > strip_h the tile is a
    wide rectangle; YOLO handles non-square crops via letterboxing.
    """
    img_h, img_w = frame.shape[:2]
    slices = []
    for strip_idx, (y_start, y_end, slice_size, overlap) in enumerate(strips):
        strip_h = y_end - y_start
        if strip_h <= 0:
            continue

        tile_w = slice_size
        tile_h = min(slice_size, strip_h)
        stride_x = compute_stride(tile_w, overlap)
        stride_y = compute_stride(tile_h, overlap)

        if tile_h >= strip_h:
            y_positions_local = [0]
        else:
            y_positions_local = generate_positions(strip_h, tile_h, stride_y)
        x_positions = generate_positions(img_w, tile_w, stride_x)

        for py in y_positions_local:
            sy1 = y_start + py
            sy2 = min(sy1 + tile_h, y_end)
            sy1 = max(y_start, sy2 - tile_h)
            for sx in x_positions:
                sx2 = min(sx + tile_w, img_w)
                sx1 = max(0, sx2 - tile_w)
                crop = frame[sy1:sy2, sx1:sx2]
                slices.append((crop, sx1, sy1, tile_w, tile_h, strip_idx))
    return slices


def run_adaptive(yolo_model, frame, strip_fracs):
    img_h, img_w = frame.shape[:2]
    strips = build_strips(img_h, strip_fracs)
    slices = generate_adaptive_slices(frame, strips)
    num_slices = len(slices)

    t_start = time.time()

    slice_rects = [
        (x_off, y_off, x_off + tw, y_off + th, strip_idx)
        for (_, x_off, y_off, tw, th, strip_idx) in slices
    ]

    raw_dets = []
    for i, (crop, x_off, y_off, tile_w, tile_h, strip_idx) in enumerate(slices):
        results = yolo_model(crop, conf=CONFIDENCE, verbose=False)
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                cls_name = yolo_model.names[cls_id]
                if cls_name not in YOLO_VEHICLE_CLASSES:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                raw_dets.append({
                    "class": cls_name,
                    "confidence": round(float(box.conf[0]), 3),
                    "bbox": {
                        "x1": int(x1 + x_off),
                        "y1": int(y1 + y_off),
                        "x2": int(x2 + x_off),
                        "y2": int(y2 + y_off),
                    },
                })

    # Full-frame detections
    results = yolo_model(frame, conf=CONFIDENCE, verbose=False)
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            cls_name = yolo_model.names[cls_id]
            if cls_name not in YOLO_VEHICLE_CLASSES:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            raw_dets.append({
                "class": cls_name,
                "confidence": round(float(box.conf[0]), 3),
                "bbox": {
                    "x1": int(x1), "y1": int(y1),
                    "x2": int(x2), "y2": int(y2),
                },
            })

    raw_count = len(raw_dets)
    pa_thr = NMS_THRESHOLD if PA_SAHI_NMS_THRESHOLD is None else PA_SAHI_NMS_THRESHOLD
    final_dets = nms_filter(raw_dets, pa_thr, use_ios=USE_IOS)
    t_elapsed = time.time() - t_start

    return final_dets, num_slices + 1, t_elapsed, raw_count, slice_rects


# -----------------------
# ASAHI RUNNER (Zhang et al., 2023)
# -----------------------
def compute_asahi_slice_size(img_w, img_h, restrict_size, overlap):
    """
    Compute ASAHI adaptive slice size p (Equations 1-2 from Zhang et al., 2023).

    ASAHI fixes the number of patches (6 or 12) and back-computes the square
    slice size p from the image resolution:
      - max(W, H) <= LS  →  6 patches  (3 cols × 2 rows)
      - max(W, H)  > LS  →  12 patches (4 cols × 3 rows)

    LS = restrict_size * (4 - 3*l) + 1  (Equation 1)

    Returns (p, target_patch_count).
    """
    import math
    l = overlap
    LS = restrict_size * (4 - 3 * l) + 1

    if max(img_w, img_h) <= LS:
        # 6 patches: a=3 horizontal, b=2 vertical
        # Need p*(3-2l) >= W  and  p*(2-l) >= H
        p = max(
            math.ceil(img_w / (3 - 2 * l)),
            math.ceil(img_h / (2 - l)),
        )
        target = 6
    else:
        # 12 patches: a=4 horizontal, b=3 vertical
        # Need p*(4-3l) >= W  and  p*(3-2l) >= H
        p = max(
            math.ceil(img_w / (4 - 3 * l)),
            math.ceil(img_h / (3 - 2 * l)),
        )
        target = 12

    return p, target


def run_asahi(yolo_model, frame, restrict_size=512, overlap=0.15):
    """
    Run ASAHI (Zhang et al., 2023) uniform adaptive slicing inference.

    Computes a square slice size that tiles the image into exactly 6 or 12
    patches (depending on resolution), runs YOLO on each patch plus a
    full-frame pass (FI), then merges with NMS.
    """
    import math
    img_h, img_w = frame.shape[:2]
    l = overlap

    p, target_patches = compute_asahi_slice_size(img_w, img_h, restrict_size, l)
    stride = p * (1 - l)

    # Actual grid dimensions (Equations 3-4)
    a = max(1, math.ceil((img_w - p * l) / (p * (1 - l))))  # columns
    b = max(1, math.ceil((img_h - p * l) / (p * (1 - l))))  # rows

    # Slice start positions — uniform grid, last position snapped to image edge
    x_positions = [int(i * stride) for i in range(a)]
    y_positions = [int(j * stride) for j in range(b)]

    if x_positions:
        x_positions[-1] = max(0, img_w - p)
    if y_positions:
        y_positions[-1] = max(0, img_h - p)

    # Deduplicate (can happen when p >= image dimension)
    x_positions = list(dict.fromkeys(x_positions))
    y_positions = list(dict.fromkeys(y_positions))

    num_slices = len(x_positions) * len(y_positions)

    t_start = time.time()

    raw_dets = []
    slice_rects = []

    # Sliced inference
    for sy in y_positions:
        for sx in x_positions:
            sy2 = min(sy + p, img_h)
            sy1 = max(0, sy2 - p)
            sx2 = min(sx + p, img_w)
            sx1 = max(0, sx2 - p)
            crop = frame[sy1:sy2, sx1:sx2]
            if crop.size == 0:
                continue
            slice_rects.append((sx1, sy1, sx2, sy2, 0))
            results = yolo_model(crop, conf=CONFIDENCE, verbose=False)
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    cls_name = yolo_model.names[cls_id]
                    if cls_name not in YOLO_VEHICLE_CLASSES:
                        continue
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    raw_dets.append({
                        "class": cls_name,
                        "confidence": round(float(box.conf[0]), 3),
                        "bbox": {
                            "x1": int(x1 + sx1),
                            "y1": int(y1 + sy1),
                            "x2": int(x2 + sx1),
                            "y2": int(y2 + sy1),
                        },
                    })

    # Full-frame pass (FI) — catches large objects that span multiple patches
    results = yolo_model(frame, conf=CONFIDENCE, verbose=False)
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            cls_name = yolo_model.names[cls_id]
            if cls_name not in YOLO_VEHICLE_CLASSES:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            raw_dets.append({
                "class": cls_name,
                "confidence": round(float(box.conf[0]), 3),
                "bbox": {
                    "x1": int(x1), "y1": int(y1),
                    "x2": int(x2), "y2": int(y2),
                },
            })

    raw_count = len(raw_dets)
    if ASAHI_NMS == "cluster_diou":
        final_dets = cluster_diou_nms(raw_dets, 0.5, class_wise=True)
    else:
        final_dets = nms_filter(raw_dets, NMS_THRESHOLD, use_ios=USE_IOS)
    t_elapsed = time.time() - t_start

    return final_dets, num_slices + 1, t_elapsed, raw_count, p, target_patches, slice_rects


# -----------------------
# VISUALIZATION
# -----------------------
def draw_detections_on_frame(frame, detections, gt_boxes=None, title="",
                             region_lines=None, slice_rects=None):
    img = frame.copy()
    img_h, img_w = img.shape[:2]

    # Draw slice tiles first so detection/GT boxes sit on top.
    if slice_rects:
        for rect in slice_rects:
            sx1, sy1, sx2, sy2, strip_idx = rect
            color = STRIP_COLORS[strip_idx % len(STRIP_COLORS)]
            cv2.rectangle(img, (sx1, sy1), (sx2, sy2), color, 1)

    if region_lines is not None:
        for y_line, label in region_lines:
            cv2.line(img, (0, y_line), (img_w, y_line), (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(img, label, (img_w - 200, y_line - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

    # Draw GT boxes in blue (thin)
    if gt_boxes:
        for g in gt_boxes:
            cv2.rectangle(img, (g["x1"], g["y1"]), (g["x2"], g["y2"]), (255, 150, 0), 1)

    # Draw detections in green
    for d in detections:
        b = d["bbox"]
        cv2.rectangle(img, (b["x1"], b["y1"]), (b["x2"], b["y2"]), (0, 255, 0), 2)

    n_slices_label = f" | {len(slice_rects)} slices" if slice_rects else ""
    cv2.putText(img, f"{title} ({len(detections)} det{n_slices_label})",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return img


def make_side_by_side(frame, results_list, output_path, gt_boxes=None):
    img_h = frame.shape[0]
    t1 = int(img_h / 3)
    t2 = int(2 * img_h / 3)
    region_lines = [(t1, "far/mid"), (t2, "mid/near")]

    panels = []
    for entry in results_list:
        if len(entry) == 3:
            name, dets, slice_rects = entry
        else:
            name, dets = entry
            slice_rects = None
        rects_to_draw = slice_rects if DRAW_SLICES else None
        panel = draw_detections_on_frame(
            frame, dets, gt_boxes, name, region_lines, rects_to_draw
        )
        panels.append(panel)

    target_h = 800
    resized = []
    for p in panels:
        scale = target_h / p.shape[0]
        resized.append(cv2.resize(p, None, fx=scale, fy=scale))

    combined = np.hstack(resized)
    cv2.imwrite(str(output_path), combined)


# -----------------------
# MAIN BENCHMARK
# -----------------------
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODEL_PATH, help="YOLO weights (.pt)")
    ap.add_argument("--sahi-postprocess", choices=["greedynmm", "ios_nms"],
                    default=SAHI_POSTPROCESS,
                    help="post-processing used for the uniform SAHI baselines")
    ap.add_argument("--output-dir", default=OUTPUT_DIR)
    ap.add_argument("--image-dir", default=IMAGE_DIR)
    ap.add_argument("--annotation-dir", default=ANNOTATION_DIR)
    ap.add_argument("--max-images", type=int, default=MAX_IMAGES)
    ap.add_argument("--device", default=DEVICE, help="device for the SAHI library model")
    ap.add_argument("--no-visualization", action="store_true",
                    help="skip the side-by-side comparison images")
    ap.add_argument("--published-baselines", action="store_true",
                    help="force paper protocol (default): SAHI library merge "
                         "at IoS 0.5; ASAHI Cluster-DIoU at 0.5; PA-SAHI IoS at 0.5")
    ap.add_argument("--matched-shared-nms", action="store_true",
                    help="shared IoS NMS at 0.2 for all methods "
                         "(experimental ablation; not used for paper tables)")
    return ap.parse_args()


def _default_device():
    import torch
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def apply_args(args):
    global MODEL_PATH, SAHI_POSTPROCESS, OUTPUT_DIR, IMAGE_DIR, ANNOTATION_DIR
    global MAX_IMAGES, DEVICE, SAVE_SIDE_BY_SIDE, NMS_THRESHOLD
    global SAHI_MATCH_THRESHOLD, ASAHI_NMS, PA_SAHI_NMS_THRESHOLD
    MODEL_PATH = args.model
    SAHI_POSTPROCESS = args.sahi_postprocess
    if args.matched_shared_nms and args.published_baselines:
        raise SystemExit(
            "Pass only one of --matched-shared-nms or --published-baselines."
        )
    if args.matched_shared_nms:
        # Experimental matched-postprocess ablation (not paper tables).
        NMS_THRESHOLD = 0.2
        SAHI_POSTPROCESS = "ios_nms"
        SAHI_MATCH_THRESHOLD = 0.2
        ASAHI_NMS = "ios"
        PA_SAHI_NMS_THRESHOLD = 0.2
    elif args.published_baselines:
        # Same as module defaults; kept for compatibility with older docs/scripts.
        SAHI_POSTPROCESS = "greedynmm"
        SAHI_MATCH_THRESHOLD = 0.5
        ASAHI_NMS = "cluster_diou"
        PA_SAHI_NMS_THRESHOLD = 0.5
    OUTPUT_DIR = args.output_dir
    IMAGE_DIR = args.image_dir
    ANNOTATION_DIR = args.annotation_dir
    MAX_IMAGES = args.max_images
    DEVICE = args.device or _default_device()
    if args.no_visualization:
        SAVE_SIDE_BY_SIDE = False


def main():
    apply_args(parse_args())
    print("=" * 70)
    print("VISDRONE BENCHMARK: SAHI vs Perspective-Aware Adaptive Slicing (v2)")
    sahi_thr = NMS_THRESHOLD if SAHI_MATCH_THRESHOLD is None else SAHI_MATCH_THRESHOLD
    pa_thr = NMS_THRESHOLD if PA_SAHI_NMS_THRESHOLD is None else PA_SAHI_NMS_THRESHOLD
    print(f"  model={MODEL_PATH}  sahi_postprocess={SAHI_POSTPROCESS} "
          f"sahi_thr={sahi_thr}  asahi_nms={ASAHI_NMS}  pa_sahi_thr={pa_thr}  "
          f"out={OUTPUT_DIR}")
    print("=" * 70)

    img_dir = Path(IMAGE_DIR)
    ann_dir = Path(ANNOTATION_DIR)
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Discover image/annotation pairs
    image_files = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    if MAX_IMAGES:
        image_files = image_files[:MAX_IMAGES]

    # Filter to images that have matching annotations
    pairs = []
    for img_path in image_files:
        ann_path = ann_dir / (img_path.stem + ".txt")
        if ann_path.exists():
            pairs.append((img_path, ann_path))

    if not pairs:
        print(f"Error: No image/annotation pairs found.")
        print(f"  IMAGE_DIR: {img_dir.resolve()}")
        print(f"  ANNOTATION_DIR: {ann_dir.resolve()}")
        return

    print(f"Found {len(pairs)} image/annotation pairs")

    # Load models
    print(f"Loading YOLO model: {MODEL_PATH}")
    yolo_model = YOLO(MODEL_PATH)

    print("Loading SAHI model...")
    sahi_model = AutoDetectionModel.from_pretrained(
        model_type="yolov8",
        model_path=MODEL_PATH,
        confidence_threshold=CONFIDENCE,
        device=DEVICE,
    )

    all_results = []
    # {method_name: {"dets_by_image": {img_name: [dets]}, "gts_by_image": {img_name: [gts]}}}
    map_data = {}

    for img_idx, (img_path, ann_path) in enumerate(pairs):
        print(f"\n{'─'*70}")
        print(f"[{img_idx+1}/{len(pairs)}] {img_path.name}")
        print(f"{'─'*70}")

        try:
            frame = load_frame(str(img_path))
        except ValueError as e:
            print(f"  WARNING: Skipping — {e}")
            continue
        img_h, img_w = frame.shape[:2]
        stem = img_path.stem
        scale_ratio = _resolution_scale(img_w, img_h)
        print(f"  Resolution: {img_w}x{img_h}"
              f"{'' if abs(scale_ratio - 1.0) < 0.05 else f' (scale={scale_ratio:.2f}x)'}")

        # Parse ground truth
        try:
            gt_boxes, gt_counts = parse_visdrone_annotations(ann_path, img_h, img_w)
        except Exception as e:
            print(f"  WARNING: Skipping — failed to parse annotations: {e}")
            continue
        gt_far, gt_mid, gt_near, gt_total = gt_counts
        print(f"  Ground Truth: {gt_total} vehicles "
              f"(far={gt_far}, mid={gt_mid}, near={gt_near})")

        image_results = []

        # --- Run Standard SAHI configs ---
        for base_cfg in SAHI_CONFIGS:
            cfg = scale_sahi_config(base_cfg, img_w, img_h)
            print(f"  Running {cfg['name']} (slice={cfg['slice_size']})...", end="", flush=True)
            try:
                dets, num_slices, elapsed, slice_rects = run_standard_sahi(
                    sahi_model, yolo_model, frame, cfg["slice_size"], cfg["overlap"]
                )
            except Exception as e:
                print(f" WARNING: Skipping {cfg['name']} — {e}")
                continue
            far, mid, near = count_by_region(dets, img_h)

            # Precision/Recall
            pr = match_detections_by_region(dets, gt_boxes, img_h, MATCH_IOU_THRESHOLD)

            # Collect for mAP
            _m = cfg["name"]
            if _m not in map_data:
                map_data[_m] = {"dets_by_image": {}, "gts_by_image": {}}
            map_data[_m]["dets_by_image"][img_path.name] = dets
            map_data[_m]["gts_by_image"][img_path.name] = gt_boxes

            result = {
                "image": img_path.name,
                "method": cfg["name"],
                "type": "standard_sahi",
                "slice_size": str(cfg["slice_size"]),
                "num_slices": num_slices,
                "final_detections": len(dets),
                "gt_total": gt_total,
                "far_count": far, "gt_far": gt_far,
                "mid_count": mid, "gt_mid": gt_mid,
                "near_count": near, "gt_near": gt_near,
                "avg_confidence": avg_confidence(dets),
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
            }
            all_results.append(result)
            image_results.append((cfg["name"], dets, slice_rects))
            print(f" {len(dets)} det | P={pr['overall']['precision']:.3f} "
                  f"R={pr['overall']['recall']:.3f} F1={pr['overall']['f1']:.3f} | {elapsed:.2f}s")

        # --- Run Adaptive configs ---
        for base_cfg in ADAPTIVE_CONFIGS:
            cfg = scale_adaptive_config(base_cfg, img_w, img_h)
            sizes = "/".join(str(s[2]) for s in cfg["strips"])
            print(f"  Running {cfg['name']} ({sizes})...", end="", flush=True)
            try:
                dets, num_slices, elapsed, raw_count, slice_rects = run_adaptive(
                    yolo_model, frame, cfg["strips"]
                )
            except Exception as e:
                print(f" WARNING: Skipping {cfg['name']} — {e}")
                continue
            far, mid, near = count_by_region(dets, img_h)
            dups_removed = raw_count - len(dets)

            # Precision/Recall
            pr = match_detections_by_region(dets, gt_boxes, img_h, MATCH_IOU_THRESHOLD)

            # Collect for mAP
            _m = cfg["name"]
            if _m not in map_data:
                map_data[_m] = {"dets_by_image": {}, "gts_by_image": {}}
            map_data[_m]["dets_by_image"][img_path.name] = dets
            map_data[_m]["gts_by_image"][img_path.name] = gt_boxes

            strips = build_strips(img_h, cfg["strips"])
            slice_sizes = "/".join(str(s[2]) for s in strips)

            result = {
                "image": img_path.name,
                "method": cfg["name"],
                "type": "adaptive",
                "slice_size": slice_sizes,
                "num_slices": num_slices,
                "raw_detections": raw_count,
                "final_detections": len(dets),
                "duplicates_removed": dups_removed,
                "gt_total": gt_total,
                "far_count": far, "gt_far": gt_far,
                "mid_count": mid, "gt_mid": gt_mid,
                "near_count": near, "gt_near": gt_near,
                "avg_confidence": avg_confidence(dets),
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
            }
            all_results.append(result)
            image_results.append((cfg["name"], dets, slice_rects))
            print(f" {len(dets)} det ({raw_count} raw) | P={pr['overall']['precision']:.3f} "
                  f"R={pr['overall']['recall']:.3f} F1={pr['overall']['f1']:.3f} | {elapsed:.2f}s")

        # --- Run ASAHI configs (Zhang et al., 2023) ---
        for cfg in ASAHI_CONFIGS:
            print(f"  Running {cfg['name']} (restrict={cfg['restrict_size']}, ov={cfg['overlap']})...", end="", flush=True)
            try:
                dets, num_slices, elapsed, raw_count, slice_p, target_patches, slice_rects = run_asahi(
                    yolo_model, frame, cfg["restrict_size"], cfg["overlap"]
                )
            except Exception as e:
                print(f" WARNING: Skipping {cfg['name']} — {e}")
                continue
            far, mid, near = count_by_region(dets, img_h)
            dups_removed = raw_count - len(dets)
            pr = match_detections_by_region(dets, gt_boxes, img_h, MATCH_IOU_THRESHOLD)

            # Collect for mAP
            _m = cfg["name"]
            if _m not in map_data:
                map_data[_m] = {"dets_by_image": {}, "gts_by_image": {}}
            map_data[_m]["dets_by_image"][img_path.name] = dets
            map_data[_m]["gts_by_image"][img_path.name] = gt_boxes

            result = {
                "image": img_path.name,
                "method": cfg["name"],
                "type": "asahi",
                "slice_size": str(slice_p),
                "target_patches": target_patches,
                "num_slices": num_slices,
                "raw_detections": raw_count,
                "final_detections": len(dets),
                "duplicates_removed": dups_removed,
                "gt_total": gt_total,
                "far_count": far, "gt_far": gt_far,
                "mid_count": mid, "gt_mid": gt_mid,
                "near_count": near, "gt_near": gt_near,
                "avg_confidence": avg_confidence(dets),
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
            }
            all_results.append(result)
            image_results.append((cfg["name"], dets, slice_rects))
            print(f" p={slice_p}px ({target_patches} patches) | {len(dets)} det ({raw_count} raw) | "
                  f"P={pr['overall']['precision']:.3f} R={pr['overall']['recall']:.3f} "
                  f"F1={pr['overall']['f1']:.3f} | {elapsed:.2f}s")

        # Side-by-side visualization
        if SAVE_SIDE_BY_SIDE and image_results:
            sbs_path = out_dir / f"compare_{stem}.jpg"
            try:
                make_side_by_side(frame, image_results, sbs_path, gt_boxes)
                print(f"  Saved: {sbs_path}")
            except Exception as e:
                print(f"  WARNING: Could not save visualization — {e}")

    # ============================
    # AGGREGATE RESULTS
    # ============================
    print(f"\n{'='*70}")
    print("AGGREGATE RESULTS")
    print(f"{'='*70}")

    methods = {}
    for r in all_results:
        m = r["method"]
        if m not in methods:
            methods[m] = []
        methods[m].append(r)

    # Compute mAP50 and mAP50-95 per method across all images
    print("\nComputing mAP metrics (this may take a moment)...")
    map_results = {}
    for method_name, data in map_data.items():
        map_results[method_name] = compute_map_metrics(
            data["dets_by_image"], data["gts_by_image"]
        )

    summary_rows = []
    for method_name, runs in methods.items():
        n = len(runs)
        map_m = map_results.get(method_name, {"mAP50": 0.0, "mAP50_95": 0.0})
        row = {
            "method": method_name,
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
            "mAP50": map_m["mAP50"],
            "mAP50_95": map_m["mAP50_95"],
        }
        summary_rows.append(row)

        print(f"\n  {method_name}:")
        print(f"    Avg detections : {row['avg_detections']} (GT: {row['avg_gt']})")
        print(f"    Avg slices     : {row['avg_slices']}")
        print(f"    Avg time       : {row['avg_time_sec']}s")
        print(f"    Precision      : {row['avg_precision']}")
        print(f"    Recall         : {row['avg_recall']}")
        print(f"    F1             : {row['avg_f1']}")
        print(f"    mAP50          : {row['mAP50']}")
        print(f"    mAP50-95       : {row['mAP50_95']}")
        print(f"    Far/Mid/Near R : {row['avg_far_recall']} / {row['avg_mid_recall']} / {row['avg_near_recall']}")
        print(f"    Avg confidence : {row['avg_confidence']}")

    # ============================
    # SAVE OUTPUTS
    # ============================

    # 1. Raw JSON
    json_path = out_dir / "visdrone_results.json"
    with open(json_path, "w") as f:
        json.dump({
            "config": {
                "benchmark_version": "v2",
                "model": MODEL_PATH,
                "confidence": CONFIDENCE,
                "nms_threshold": NMS_THRESHOLD,
                "use_ios": USE_IOS,
                "sahi_postprocess": SAHI_POSTPROCESS,
                "sahi_match_threshold": (
                    NMS_THRESHOLD if SAHI_MATCH_THRESHOLD is None else SAHI_MATCH_THRESHOLD
                ),
                "pa_sahi_nms_threshold": (
                    NMS_THRESHOLD if PA_SAHI_NMS_THRESHOLD is None else PA_SAHI_NMS_THRESHOLD
                ),
                "asahi_nms": ASAHI_NMS,
                "match_iou_threshold": MATCH_IOU_THRESHOLD,
                "num_images": len(pairs),
                "sahi_configs": SAHI_CONFIGS,
                "adaptive_configs": ADAPTIVE_CONFIGS,
                "asahi_configs": ASAHI_CONFIGS,
                "versions": {"ultralytics": ultralytics.__version__,
                             "sahi": sahi.__version__},
            },
            "results": all_results,
            "summary": summary_rows,
        }, f, indent=2)
    print(f"\nSaved: {json_path}")

    # 2. CSV summary
    csv_path = out_dir / "visdrone_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved: {csv_path}")

    # 3. Per-image CSV
    detail_csv_path = out_dir / "visdrone_per_image.csv"
    if all_results:
        all_keys = set()
        for r in all_results:
            all_keys.update(r.keys())
        fieldnames = sorted(all_keys)
        with open(detail_csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_results)
        print(f"Saved: {detail_csv_path}")

    # 4. Human-readable report
    report_path = out_dir / "visdrone_report.txt"
    with open(report_path, "w") as f:
        f.write("VisDrone — SAHI vs Adaptive SAHI Benchmark Report\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Model: {MODEL_PATH}\n")
        f.write(f"SAHI baseline post-processing: {SAHI_POSTPROCESS}\n")
        sahi_thr = NMS_THRESHOLD if SAHI_MATCH_THRESHOLD is None else SAHI_MATCH_THRESHOLD
        f.write(f"SAHI match threshold: {sahi_thr}\n")
        f.write(f"ASAHI post-processing: {ASAHI_NMS}\n")
        f.write(f"Confidence: {CONFIDENCE}\n")
        pa_thr = NMS_THRESHOLD if PA_SAHI_NMS_THRESHOLD is None else PA_SAHI_NMS_THRESHOLD
        f.write(f"PA-SAHI NMS threshold: {pa_thr} ({'IoS' if USE_IOS else 'IoU'})\n")
        f.write(f"Match IoU threshold: {MATCH_IOU_THRESHOLD}\n")
        f.write(f"Images tested: {len(pairs)}\n\n")

        # Per-image results
        results_by_image = {}
        for r in all_results:
            img = r["image"]
            if img not in results_by_image:
                results_by_image[img] = []
            results_by_image[img].append(r)

        for img_name, img_runs in results_by_image.items():
            gt_t = img_runs[0]["gt_total"]
            gt_f = img_runs[0]["gt_far"]
            gt_m = img_runs[0]["gt_mid"]
            gt_n = img_runs[0]["gt_near"]
            f.write(f"{img_name}\n")
            f.write(f"Ground Truth: Far={gt_f}  Mid={gt_m}  Near={gt_n}  Total={gt_t}\n")
            f.write("-" * 95 + "\n")
            f.write(f"{'Method':<16} {'Dets':>5} {'Slc':>5} {'Time':>6} "
                    f"{'Far':>4} {'Mid':>4} {'Near':>4} "
                    f"{'Prec':>6} {'Rec':>6} {'F1':>6} {'Conf':>6}\n")
            f.write("-" * 95 + "\n")
            for r in img_runs:
                f.write(f"{r['method']:<16} {r['final_detections']:>5} "
                        f"{r['num_slices']:>5} {r['time_sec']:>6} "
                        f"{r['far_count']:>4} {r['mid_count']:>4} {r['near_count']:>4} "
                        f"{r['precision']:>6.3f} {r['recall']:>6.3f} {r['f1']:>6.3f} "
                        f"{r['avg_confidence']:>6.3f}\n")
            f.write("\n\n")

        # Aggregate summary
        f.write("=" * 95 + "\n")
        f.write("AGGREGATE SUMMARY (averaged across all images)\n")
        f.write("=" * 95 + "\n\n")
        f.write(f"{'Method':<16} {'Dets':>5} {'GT':>5} {'Slc':>5} {'Time':>6} "
                f"{'Far':>4} {'Mid':>4} {'Near':>4} "
                f"{'Prec':>6} {'Rec':>6} {'F1':>6} {'mAP50':>7} {'mAP50-95':>9} {'Conf':>6}\n")
        f.write("-" * 110 + "\n")
        for row in summary_rows:
            f.write(f"{row['method']:<16} {row['avg_detections']:>5} "
                    f"{row['avg_gt']:>5} {row['avg_slices']:>5} "
                    f"{row['avg_time_sec']:>6} "
                    f"{row['avg_far']:>4} {row['avg_mid']:>4} {row['avg_near']:>4} "
                    f"{row['avg_precision']:>6.3f} {row['avg_recall']:>6.3f} "
                    f"{row['avg_f1']:>6.3f} {row['mAP50']:>7.4f} "
                    f"{row['mAP50_95']:>9.4f} {row['avg_confidence']:>6.3f}\n")

        # Per-region recall table
        f.write("\n\n" + "=" * 60 + "\n")
        f.write("PER-REGION RECALL (averaged across all images)\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"{'Method':<16} {'Far R':>8} {'Mid R':>8} {'Near R':>8}\n")
        f.write("-" * 44 + "\n")
        for row in summary_rows:
            f.write(f"{row['method']:<16} {row['avg_far_recall']:>8.3f} "
                    f"{row['avg_mid_recall']:>8.3f} {row['avg_near_recall']:>8.3f}\n")

    print(f"Saved: {report_path}")
    print(f"\n{'='*70}")
    print("BENCHMARK COMPLETE")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()