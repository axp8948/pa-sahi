#!/usr/bin/env bash
# Reproduce every result in the paper on the 422-image VisDrone subset.
# Outputs go to results/reproduced/; the published outputs are in results/paper/.
#   1. tiling geometry checks (no detector)
#   2. sliced methods with COCO-pretrained and VisDrone-fine-tuned YOLOv8s
#   3. unsliced full-image baseline for both weights
#   4. slice allocation per image third
#   5. paper tables rebuilt from the reproduced CSVs
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python}"
OUT=results/reproduced
COCO=yolov8s.pt
FINETUNED=weights/yolov8s_visdrone_ft.pt
DEVICE_ARGS=()
[ -n "${DEVICE:-}" ] && DEVICE_ARGS=(--device "$DEVICE")

n_images=0
if [ -d data/visdrone_subset/images ]; then
  n_images=$(find -L data/visdrone_subset/images -name '*.jpg' | wc -l | tr -d ' ')
fi
if [ "$n_images" != 422 ]; then
  echo "Expected 422 images in data/visdrone_subset/images, found $n_images." >&2
  echo "Run scripts/prepare_subset.py first (see data/visdrone_subset/README.md)." >&2
  exit 1
fi

mkdir -p "$OUT"

"$PY" benchmark/verify_tiling.py

for weights in coco finetuned; do
  model=$COCO
  [ "$weights" = finetuned ] && model=$FINETUNED
  # --published-baselines is optional (paper protocol is now the default) but kept for clarity.
  "$PY" benchmark/visDrone_benchmark.py --model "$model" --published-baselines \
    --no-visualization --output-dir "$OUT/$weights" ${DEVICE_ARGS[@]+"${DEVICE_ARGS[@]}"} \
    2>&1 | tee "$OUT/$weights.log"
done

"$PY" benchmark/run_full_inference.py --output-root "$OUT/full_image"
"$PY" benchmark/slice_allocation.py
"$PY" benchmark/make_tables.py --results "$OUT"
