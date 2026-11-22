# Weights

## `yolov8s_visdrone_ft.pt`

The VisDrone-fine-tuned YOLOv8s used for the fine-tuned results in the paper (Ultralytics `best.pt` checkpoint).

| | |
|---|---|
| Base model | COCO-pretrained `yolov8s.pt` |
| Training data | Roboflow `visdrone-zzrsu` v5 train split, minus the 422 evaluation images |
| Validation data | Roboflow `visdrone-zzrsu` v5 valid split |
| Classes | 10 VisDrone classes (awning-tricycle, bicycle, bus, car, motor, pedestrian, people, tricycle, truck, van) |
| Schedule | 30 epochs, image size 960, batch 4, lr0 1e-3, lrf 0.01, 3 warm-up epochs, early-stopping patience 10 |
| Augmentation | mosaic throughout (close_mosaic 0), fliplr 0.5, flipud 0, degrees 0, copy_paste 0.1 |
| Hardware / software | single NVIDIA T4 (Kaggle), Ultralytics 8.4.46 |
| Size | 22.6 MB |
| SHA-256 | `61612602796fb71cd1ca73437bcdd9c3d851414ab8e0faaa5ac262a677887984` |

The checkpoint stores its training image size, so Ultralytics runs it at 960 px with no extra arguments. Full training arguments: `training/train_args.yaml`. Training notebook: `training/finetune_visdrone_kaggle.py`.

The COCO-pretrained `yolov8s.pt` is not included; Ultralytics downloads it automatically.

License: AGPL-3.0, inherited from Ultralytics YOLOv8.
