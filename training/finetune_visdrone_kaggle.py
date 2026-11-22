# ============================================================
# YOLOv8s Fine-Tuning on VisDrone — Kaggle Notebook
# ============================================================
# Produces weights/yolov8s_visdrone_ft.pt (paper Section 5).
# The released checkpoint was trained with Ultralytics 8.4.46 on a single
# NVIDIA T4; its full training arguments are in training/train_args.yaml.
#
# Copy each cell block into a Kaggle notebook cell in order.
# Select a GPU T4 accelerator before running.
# ============================================================


# ── CELL 1: Install dependencies ────────────────────────────
# !pip install ultralytics==8.4.46 roboflow -q


# ── CELL 2: Download VisDrone dataset from Roboflow ─────────
# Roboflow Universe export "visdrone-zzrsu" v5 (YOLOv8 format, CC BY 4.0):
#   https://universe.roboflow.com/datasets-7vdpa/visdrone-zzrsu/dataset/5
# A free Roboflow API key is required for the download.

from roboflow import Roboflow

ROBOFLOW_API_KEY  = "YOUR_API_KEY_HERE"
ROBOFLOW_WORKSPACE = "datasets-7vdpa"
ROBOFLOW_PROJECT   = "visdrone-zzrsu"
ROBOFLOW_VERSION   = 5

rf = Roboflow(api_key=ROBOFLOW_API_KEY)
project = rf.workspace(ROBOFLOW_WORKSPACE).project(ROBOFLOW_PROJECT)
version = project.version(ROBOFLOW_VERSION)
dataset = version.download("yolov8")

DATASET_PATH = dataset.location
print(f"Dataset downloaded to: {DATASET_PATH}")


# ── CELL 3: Upload test_stems.txt ───────────────────────────
# The 422 evaluation images are excluded from training. Upload
# data/visdrone_subset/test_stems.txt via the Kaggle sidebar:
#   Add Data > Upload > test_stems.txt
# Then update the path below.

TEST_STEMS_FILE = "/kaggle/input/test-stems/test_stems.txt"  # update if needed


# ── CELL 4: Build clean training set (copy, not delete) ─────
# Kaggle input is read-only — copy allowed images to /kaggle/working/
import shutil
from pathlib import Path

test_stems = set(Path(TEST_STEMS_FILE).read_text().strip().splitlines())
print(f"Test images to exclude : {len(test_stems)}")

src_img_dir = Path(DATASET_PATH) / "train" / "images"
src_lbl_dir = Path(DATASET_PATH) / "train" / "labels"

dst_img_dir = Path("/kaggle/working/dataset/train/images")
dst_lbl_dir = Path("/kaggle/working/dataset/train/labels")
dst_img_dir.mkdir(parents=True, exist_ok=True)
dst_lbl_dir.mkdir(parents=True, exist_ok=True)

# Also copy val set as-is (no exclusions needed)
for split in ["valid", "val"]:
    src_val = Path(DATASET_PATH) / split
    if src_val.exists():
        shutil.copytree(src_val, Path(f"/kaggle/working/dataset/{split}"), dirs_exist_ok=True)
        print(f"Copied {split} set")
        break

copied, skipped = 0, 0
for img_path in sorted(src_img_dir.glob("*.jpg")):
    if img_path.stem in test_stems:
        skipped += 1
        continue
    shutil.copy2(img_path, dst_img_dir / img_path.name)
    lbl = src_lbl_dir / (img_path.stem + ".txt")
    if lbl.exists():
        shutil.copy2(lbl, dst_lbl_dir / lbl.name)
    copied += 1

print(f"Copied  : {copied} train images")
print(f"Skipped : {skipped} test images")

# Update DATASET_PATH to point at the clean working copy
DATASET_PATH = "/kaggle/working/dataset"
print(f"\nClean dataset at: {DATASET_PATH}")


# ── CELL 5: Verify GPU ──────────────────────────────────────
import torch
print(f"CUDA available : {torch.cuda.is_available()}")
print(f"GPU            : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
print(f"VRAM           : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB" if torch.cuda.is_available() else "")


# ── CELL 6: Fine-tune ───────────────────────────────────────
from ultralytics import YOLO
import yaml
import torch

torch.cuda.empty_cache()

model = YOLO("yolov8s.pt")  # starts from COCO pretrained weights

# Read original data.yaml to get class names
orig_yaml = Path(dataset.location) / "data.yaml"
with open(orig_yaml) as f:
    orig = yaml.safe_load(f)

# Write a fresh YAML pointing at the clean working copy
clean_yaml = Path("/kaggle/working/dataset/data.yaml")
clean_yaml.write_text(
    f"path: /kaggle/working/dataset\n"
    f"train: train/images\n"
    f"val: valid/images\n"
    f"nc: {orig['nc']}\n"
    f"names: {orig['names']}\n"
)
yaml_path = str(clean_yaml)
print(f"Training with: {yaml_path}")
print(f"GPU memory free: {torch.cuda.mem_get_info()[0] / 1e9:.1f} GB")

model.train(
    data=yaml_path,
    epochs=30,          # 30 epochs sufficient for fine-tuning pretrained model
    imgsz=960,          # reduced from 1280 — still 50% larger than default 640
    batch=4,            # safe for T4 at imgsz=960 with dense VisDrone labels
    device=0,
    lr0=0.001,
    lrf=0.01,
    warmup_epochs=3,
    close_mosaic=0,     # keep mosaic throughout (helps small objects)
    degrees=0.0,        # no rotation — aerial, vehicles always upright
    flipud=0.0,         # no vertical flip — perspective matters
    fliplr=0.5,
    copy_paste=0.1,     # copy-paste small instances (helps rare far vehicles)
    patience=10,
    save_period=5,      # checkpoint every 5 epochs in case session times out
    name="visdrone_finetuned",
    exist_ok=True,
    save=True,
    plots=True,
)


# ── CELL 7: Check results and save best weights ─────────────
best = Path("runs/detect/visdrone_finetuned/weights/best.pt")
print(f"Best weights: {best}")
print(f"File size   : {best.stat().st_size / 1e6:.1f} MB")

# Copy to Kaggle output so you can download it
shutil.copy(best, "/kaggle/working/best.pt")
print("Saved to /kaggle/working/best.pt — download from Kaggle output panel")


# ── CELL 8: Quick validation ────────────────────────────────
metrics = model.val()
print(f"\nmAP50      : {metrics.box.map50:.3f}")
print(f"mAP50-95   : {metrics.box.map:.3f}")
print(f"Precision  : {metrics.box.mp:.3f}")
print(f"Recall     : {metrics.box.mr:.3f}")
