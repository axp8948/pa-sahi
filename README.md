# PA-SAHI: Perspective-Aware Adaptive Slicing

Code, data annotations, model weights, and benchmark outputs for the paper

> **Perspective-Aware Adaptive Slicing for Small-Object Detection in Elevated-Camera Surveillance**
> Anmol Pandey and Chenxi Wang, The University of Texas at Arlington.

Elevated fixed cameras see a scene obliquely: vehicles near the camera span hundreds of pixels while distant vehicles span only tens. Uniform slicing (SAHI) and its adaptive variant ASAHI use a single slice size across the whole frame. PA-SAHI instead divides the frame into horizontal depth strips, gives each strip its own slice size and overlap (small, densely overlapping tiles for the far strip, large tiles for the near strip), scales those sizes with image resolution, and merges the detections from all strips and a full-frame pass with class-agnostic greedy Intersection-over-Smaller (IoS) NMS.

![PA-SAHI pipeline](figures/fig_architecture.png)

## Results

All numbers are means over the 422-image VisDrone subset (precision, recall, and F1 per image, then averaged; mAP at dataset level). Slices include the full-frame pass. No significance testing was performed, so very small differences in mean F1 should be read as ties.

**COCO-pretrained YOLOv8s (640 px)**

| Method | Slices | P | R | F1 | mAP50 | mAP50-95 | Far R | Mid R | Near R |
|---|---|---|---|---|---|---|---|---|---|
| Full-image | 1.0 | 0.833 | 0.319 | 0.441 | 0.266 | 0.183 | 0.137 | 0.538 | 0.738 |
| SAHI-320 | 32.4 | 0.698 | 0.615 | 0.636 | 0.543 | 0.332 | 0.476 | 0.732 | 0.794 |
| SAHI-480 | 15.2 | 0.748 | 0.586 | 0.641 | 0.521 | 0.327 | 0.431 | 0.728 | 0.807 |
| ASAHI | 10.3 | 0.679 | 0.587 | 0.611 | 0.469 | 0.312 | 0.416 | 0.745 | 0.814 |
| PA-SAHI Adaptive-A | 22.8 | 0.751 | 0.585 | 0.642 | 0.503 | 0.305 | 0.468 | 0.686 | 0.762 |
| PA-SAHI Adaptive-B | 11.9 | 0.785 | 0.565 | 0.642 | 0.485 | 0.302 | 0.432 | 0.689 | 0.773 |
| PA-SAHI Adaptive-C | 11.4 | 0.790 | 0.561 | 0.640 | 0.479 | 0.300 | 0.427 | 0.684 | 0.781 |

**VisDrone-fine-tuned YOLOv8s (960 px)**

| Method | Slices | P | R | F1 | mAP50 | mAP50-95 | Far R | Mid R | Near R |
|---|---|---|---|---|---|---|---|---|---|
| Full-image | 1.0 | 0.789 | 0.760 | 0.763 | 0.714 | 0.465 | 0.605 | 0.869 | 0.939 |
| SAHI-320 | 32.4 | 0.563 | 0.758 | 0.635 | 0.644 | 0.394 | 0.625 | 0.855 | 0.929 |
| SAHI-480 | 15.2 | 0.662 | 0.802 | 0.715 | 0.729 | 0.444 | 0.683 | 0.877 | 0.929 |
| ASAHI | 10.3 | 0.608 | 0.857 | 0.701 | 0.761 | 0.500 | 0.743 | 0.913 | 0.941 |
| PA-SAHI Adaptive-A | 22.8 | 0.759 | 0.766 | 0.751 | 0.712 | 0.458 | 0.621 | 0.869 | 0.923 |
| PA-SAHI Adaptive-B | 11.9 | 0.771 | 0.798 | 0.773 | 0.751 | 0.485 | 0.671 | 0.873 | 0.927 |
| PA-SAHI Adaptive-C | 11.4 | 0.774 | 0.807 | 0.779 | 0.761 | 0.490 | 0.684 | 0.876 | 0.934 |

`python benchmark/make_tables.py` regenerates both tables (plus detections, mean confidence, relative cost, and per-region precision) from the CSVs in `results/paper/`.

## Repository layout

```
benchmark/
  visDrone_benchmark.py   all methods (full-image, SAHI, ASAHI, PA-SAHI) and evaluation
  run_full_inference.py   unsliced full-image baseline
  verify_tiling.py        geometry checks: strip coverage, SAHI grid equivalence
  slice_allocation.py     slices per image third (far/mid/near)
  make_tables.py          paper tables from benchmark CSVs
scripts/
  prepare_subset.py       copy the 422 evaluation images from a Roboflow download
  run_paper_benchmarks.sh reproduce every result in the paper
training/
  finetune_visdrone_kaggle.py  fine-tuning notebook (Kaggle, single T4)
  train_args.yaml              exact training arguments stored in the checkpoint
data/visdrone_subset/
  test_stems.txt          the 422 evaluation images
  manifest.csv            size, ground-truth counts per region, and SHA-256 per image
  labels/                 YOLO-format annotations for the 422 images
weights/
  yolov8s_visdrone_ft.pt  VisDrone-fine-tuned YOLOv8s used in the paper
results/paper/
  coco/, finetuned/       sliced methods (summary, per-image CSV, report, raw detections)
  full_image/             full-image baseline for both weights
  slice_allocation.csv    slice allocation per image third
figures/                  pipeline figure (TikZ source, PDF, PNG)
```

## Installation

Python 3.10 with the pinned versions used for the paper:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The COCO-pretrained `yolov8s.pt` is downloaded automatically by Ultralytics on first use. The device is picked automatically (CUDA, then Apple MPS, then CPU); pass `--device cpu` (or set `DEVICE=cpu` for the run script) to override.

## Data

The evaluation set is 422 elevated-perspective images from the VisDrone2019-DET training split, taken from the Roboflow Universe export [`visdrone-zzrsu` v5](https://universe.roboflow.com/datasets-7vdpa/visdrone-zzrsu/dataset/5) (CC BY 4.0). The annotations are included in `data/visdrone_subset/labels/`; the images are not stored in this repository. To fetch them:

1. Download `visdrone-zzrsu` version 5 in **YOLOv8** format from Roboflow Universe and unzip it.
2. Copy the 422 images into place and check their hashes:

```bash
python scripts/prepare_subset.py --roboflow-dir /path/to/visdrone-zzrsu-5
```

See [`data/visdrone_subset/README.md`](data/visdrone_subset/README.md) for details on selection, classes, and licensing.

## Reproducing the paper

```bash
bash scripts/run_paper_benchmarks.sh
```

This runs the tiling checks, every sliced method with both sets of weights, the full-image baseline, and the slice-allocation analysis, then prints the paper tables. Outputs go to `results/reproduced/`, next to the published outputs in `results/paper/`. Individual runs:

```bash
# Sliced methods, COCO weights (paper Table 3)
python benchmark/visDrone_benchmark.py --model yolov8s.pt \
    --no-visualization --output-dir results/reproduced/coco

# Sliced methods, fine-tuned weights (paper Table 4)
python benchmark/visDrone_benchmark.py --model weights/yolov8s_visdrone_ft.pt \
    --no-visualization --output-dir results/reproduced/finetuned

# Full-image baseline, both weights
python benchmark/run_full_inference.py --output-root results/reproduced/full_image
```

By default the benchmark uses the paper protocol at threshold 0.5: the SAHI library's greedy non-maximum merging with IoS for uniform SAHI, class-wise Cluster-DIoU-NMS for ASAHI, and class-agnostic greedy IoS NMS for PA-SAHI. `--published-baselines` forces the same settings (kept for compatibility). For a shared IoS-NMS ablation at 0.2, pass `--matched-shared-nms` (not used for the paper tables). Drop `--no-visualization` to also save side-by-side images with tiles and detections.

Slice counts, tiling, and the full-image baseline are deterministic. Detections can vary slightly across hardware and PyTorch backends; the published results were produced on Apple-silicon (MPS) hardware.

## PA-SAHI configurations

Slice size $s_k$ in pixels and overlap ratio $o_k$ per strip, defined at 1920×1080 and scaled by $\min(W, H)/1080$ for other resolutions. Strips are the top, middle, and bottom thirds of the frame.

| Config | Far $s_1$ | Mid $s_2$ | Near $s_3$ | $o_1$ | $o_2$ | $o_3$ |
|---|---|---|---|---|---|---|
| Adaptive-A | 320 | 480 | 620 | 0.20 | 0.15 | 0.10 |
| Adaptive-B | 480 | 580 | 720 | 0.20 | 0.15 | 0.10 |
| Adaptive-C | 520 | 640 | 760 | 0.20 | 0.15 | 0.10 |

Uniform SAHI uses 320 or 480 px tiles with 0.2 overlap; ASAHI uses the published restrict size of 512 with 0.2 overlap. All methods use confidence 0.25 and a full-frame pass.

## Running PA-SAHI on your own images

```python
import sys
sys.path.insert(0, "benchmark")

from ultralytics import YOLO
import visDrone_benchmark as vb

# Defaults already use paper τ=0.5; override only if needed:
# vb.PA_SAHI_NMS_THRESHOLD = 0.5

model = YOLO("weights/yolov8s_visdrone_ft.pt")
frame = vb.load_frame("frame.jpg")       # BGR array
h, w = frame.shape[:2]
cfg = vb.scale_adaptive_config(vb.ADAPTIVE_CONFIGS[2], w, h)   # Adaptive-C

detections, n_slices, seconds, n_raw, tiles = vb.run_adaptive(model, frame, cfg["strips"])
# detections: [{"class": "car", "confidence": 0.81, "bbox": {"x1": ..., "y1": ..., "x2": ..., "y2": ...}}, ...]
```

Only vehicle classes (`vb.YOLO_VEHICLE_CLASSES`) are kept. For a camera whose horizon or depth layout differs from VisDrone, edit the strip boundaries and slice sizes in a config dictionary of the same form.

## Fine-tuned weights

`weights/yolov8s_visdrone_ft.pt` is YOLOv8s fine-tuned from COCO weights on the Roboflow VisDrone v5 training split, with the 422 evaluation images removed, for 30 epochs at 960 px (batch 4, initial learning rate 1e-3, 3 warm-up epochs, mosaic throughout, horizontal flip 0.5, copy-paste 0.1) on a single NVIDIA T4. The training notebook is `training/finetune_visdrone_kaggle.py`, and the exact arguments are in `training/train_args.yaml`. See [`weights/README.md`](weights/README.md).

## Citation

If you use this code or benchmark, please cite the paper (see [`CITATION.cff`](CITATION.cff)). Please also cite SAHI (Akyon et al., 2022), ASAHI (Zhang et al., 2023), and VisDrone (Zhu et al., 2021).

## License

The code and the fine-tuned weights are released under the GNU Affero General Public License v3.0 ([`LICENSE`](LICENSE)), matching Ultralytics YOLOv8, on which both depend. The annotations in `data/visdrone_subset/labels/` come from the Roboflow VisDrone export and remain under CC BY 4.0; VisDrone images are subject to the VisDrone dataset terms.
