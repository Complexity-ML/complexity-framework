#!/bin/bash
set -euo pipefail

# TR-HASH v8 nano detector trained from scratch on Open Images V7 (600+ boxable
# classes; annotations CC BY 4.0, images listed as CC BY 2.0: commercial use
# with attribution). Prepare the data first, shard by shard (resumable):
#   python scripts/prepare_open_images_shards.py --split validation
#   python scripts/prepare_open_images_shards.py --split train
# Training reads OI_ROOT/<split>/annotations.json, which covers every completed shard.
REPO_ROOT="${REPO_ROOT:-/workspace/complexity-framework}"
OI_ROOT="${OI_ROOT:-artifacts/OpenImagesV7}"

export OUTPUT="${OUTPUT:-artifacts/detector_open_images_v08_nano}"
export PROVENANCE_DATASET="${PROVENANCE_DATASET:-open-images-v7}"
export DATA_FORMAT=coco-json
export TRAIN_ANNOTATIONS="${TRAIN_ANNOTATIONS:-$OI_ROOT/train/annotations.json}"
export TRAIN_IMAGES="${TRAIN_IMAGES:-$OI_ROOT/train}"
export VALIDATION_ANNOTATIONS="${VALIDATION_ANNOTATIONS:-$OI_ROOT/validation/annotations.json}"
export VALIDATION_IMAGES="${VALIDATION_IMAGES:-$OI_ROOT/validation}"

# 16 tiles on a 1280 canvas -> a 640 crop sees ~4 source images, so Mosaic
# epochs are packed by 4. Open Images epochs are ~14x COCO, hence 2 final
# Mosaic-free epochs instead of 10 and a shorter warmup.
export MOSAIC_TILES="${MOSAIC_TILES:-16}"
export MOSAIC_CANVAS_SIZE="${MOSAIC_CANVAS_SIZE:-1280}"
export PACKED_EPOCHS="${PACKED_EPOCHS:-4}"
export CLOSE_MOSAIC_EPOCHS="${CLOSE_MOSAIC_EPOCHS:-2}"
export WARMUP_EPOCHS="${WARMUP_EPOCHS:-1.0}"
export EPOCHS="${EPOCHS:-20}"
export NVFP4="${NVFP4:-1}"

# Transformer Engine needs cuDNN >= 9.12; Vast images ship an older system
# cuDNN, so point TE at the pip wheel's copy when it is installed.
# CUDNN_HOME alone is not enough: the runtime library must also win the
# dynamic-loader search, or torch loads the system cuDNN first.
PIP_CUDNN="${PIP_CUDNN:-/venv/main/lib/python3.12/site-packages/nvidia/cudnn}"
if [[ -z "${CUDNN_HOME:-}" && -d "$PIP_CUDNN/lib" ]]; then
  export CUDNN_HOME="$PIP_CUDNN"
fi
if [[ -n "${CUDNN_HOME:-}" && -d "$CUDNN_HOME/lib" && ":${LD_LIBRARY_PATH:-}:" != *":$CUDNN_HOME/lib:"* ]]; then
  export LD_LIBRARY_PATH="$CUDNN_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

for path in "$TRAIN_ANNOTATIONS" "$VALIDATION_ANNOTATIONS"; do
  if [[ ! -f "$REPO_ROOT/$path" && ! -f "$path" ]]; then
    echo "[error] missing $path; run scripts/prepare_open_images_shards.py first" >&2
    exit 2
  fi
done

exec "$REPO_ROOT/scripts/vast_train_detector_coco_v08_nano.sh"
