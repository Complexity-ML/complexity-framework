#!/bin/bash
set -euo pipefail

# TR-HASH v8 nano detector from scratch on Open Images V7, Mosaic-heavy.
# Same random-init recipe as vast_train_detector_open_images_v08_nano.sh, but:
#   - Mosaic, flip, color, scale/translate, MixUp run batched on the GPUs
#     (--augmentation-device gpu): workers decode each image once instead of
#     16 times per 4x4 Mosaic sample;
#   - every epoch is a full pass (PACKED_EPOCHS=1) and the run is longer, to get
#     closer to the sample budget of YOLO-style Open Images training.
# Prepare downscaled data on the instance first (no upload from home):
#   python scripts/prepare_open_images_shards.py --split validation --max-side 1024
#   python scripts/prepare_open_images_shards.py --split train --max-side 1024
# Then, e.g. on 4x RTX 5090:
#   NPROC_PER_NODE=4 bash scripts/vast_train_detector_open_images_gpu_mosaic.sh
REPO_ROOT="${REPO_ROOT:-/workspace/complexity-framework}"

export OUTPUT="${OUTPUT:-artifacts/detector_open_images_v08_nano_gpu_mosaic}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
export BATCH_SIZE_PER_GPU="${BATCH_SIZE_PER_GPU:-16}"
export NOMINAL_BATCH_SIZE="${NOMINAL_BATCH_SIZE:-64}"
export AUGMENTATION_DEVICE="${AUGMENTATION_DEVICE:-gpu}"
# Earlier batches kept as Mosaic sources: 16 images/GPU x 3 batches = 48-image
# pool, so all 16 tiles of a canvas are distinct images.
export GPU_MOSAIC_POOL_BATCHES="${GPU_MOSAIC_POOL_BATCHES:-2}"
export MOSAIC="${MOSAIC:-1.0}"
export MOSAIC_TILES="${MOSAIC_TILES:-16}"
export MOSAIC_CANVAS_SIZE="${MOSAIC_CANVAS_SIZE:-1280}"
export PACKED_EPOCHS="${PACKED_EPOCHS:-1}"
export EPOCHS="${EPOCHS:-50}"
export CLOSE_MOSAIC_EPOCHS="${CLOSE_MOSAIC_EPOCHS:-3}"
export COPY_PASTE="${COPY_PASTE:-0.0}"
export WORKERS="${WORKERS:-8}"

if (( NPROC_PER_NODE * BATCH_SIZE_PER_GPU > NOMINAL_BATCH_SIZE )); then
  echo "[warn] global batch $((NPROC_PER_NODE * BATCH_SIZE_PER_GPU)) exceeds" \
    "NOMINAL_BATCH_SIZE=$NOMINAL_BATCH_SIZE: lower BATCH_SIZE_PER_GPU or retune the LR" >&2
fi

exec "$REPO_ROOT/scripts/vast_train_detector_open_images_v08_nano.sh"
