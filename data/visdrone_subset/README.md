# VisDrone elevated-perspective subset (422 images)

The evaluation set used in the paper: 422 images from the VisDrone2019-DET training split whose viewpoint resembles an elevated fixed camera (an oblique view with a clear far-to-near scale gradient) rather than a top-down drone view.

## Source

The images and annotations come from the Roboflow Universe export of VisDrone:

- Dataset: [`datasets-7vdpa/visdrone-zzrsu`, version 5](https://universe.roboflow.com/datasets-7vdpa/visdrone-zzrsu/dataset/5), YOLOv8 format
- License: CC BY 4.0
- All 422 images are in the export's `train` split. The Roboflow file names keep the original VisDrone image ID before `_jpg.rf.` (for example `0000006_00159_d_0000001`); `manifest.csv` lists both.

## Files

| File | Contents |
|---|---|
| `test_stems.txt` | File stems of the 422 images, one per line |
| `labels/` | YOLO-format annotations for those images, unchanged from the Roboflow export |
| `manifest.csv` | Image name, VisDrone ID, width, height, ground-truth vehicles in the far/mid/near thirds and in total, and the SHA-256 of the image file |
| `images/` | Not tracked. Created by `scripts/prepare_subset.py` |

Get the images with:

```bash
python scripts/prepare_subset.py --roboflow-dir /path/to/visdrone-zzrsu-5
```

The script copies the 422 images into `images/` and checks them against the hashes in `manifest.csv`.

## Annotations

Each label line is `<class_id> <x_center> <y_center> <width> <height>`, normalised to the image size. Class IDs:

| ID | Class | ID | Class |
|---|---|---|---|
| 0 | awning-tricycle | 5 | pedestrian |
| 1 | bicycle | 6 | people |
| 2 | **bus** | 7 | tricycle |
| 3 | **car** | 8 | **truck** |
| 4 | **motor** | 9 | **van** |

The benchmark counts the classes in bold as vehicles (59.5 per image on average). The far, mid, and near regions are the top, middle, and bottom thirds of the image, and a box is assigned to the region containing its centre.

## Resolutions

| Resolution | Images |
|---|---|
| 2000×1500 | 128 |
| 1920×1080 | 101 |
| 1400×1050 | 87 |
| 1360×765 | 64 |
| 960×540 | 23 |
| 1400×788 | 7 |
| 1398×1048 | 7 |
| 1916×1078 | 5 |

## Training exclusion

These 422 images were removed from the training data before fine-tuning `weights/yolov8s_visdrone_ft.pt` (see `training/`).

## Attribution

VisDrone: P. Zhu, L. Wen, D. Du, X. Bian, H. Fan, Q. Hu, and H. Ling, "Detection and Tracking Meet Drones Challenge," *IEEE TPAMI*, 44(11):7380–7399, 2021. Roboflow export by Roboflow Universe user `datasets-7vdpa`, CC BY 4.0.
