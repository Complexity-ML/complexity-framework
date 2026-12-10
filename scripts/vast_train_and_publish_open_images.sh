#!/bin/bash
set -euo pipefail

# Train the TR-HASH v8 nano detector on Open Images V7, then publish the
# result as a PUBLIC Hugging Face model. Publishing only happens when training
# exits 0; a failed run exits non-zero and publishes nothing.
#
# Requires `hf auth login` (or HF_TOKEN) on this machine with write access to
# the target organisation. Every training knob of
# vast_train_detector_open_images_v08_nano.sh passes through the environment.
#
# Optional crash backup, in a second tmux window while training runs, to a
# PUBLIC checkpoints repo (this project never creates private repos). It only
# prunes step_* checkpoints already uploaded;
# `best`, `best_nms_free` and `final` are never deleted locally, so the publish
# step below always finds them:
#   python scripts/sync_checkpoints_to_hf.py \
#     --checkpoint-dir "$OUTPUT" \
#     --repo-id "${HF_REPO_ID:-AETHORIA-AI/TR-HASH-Vision-v8-2M-OpenImages}-checkpoints" \
#     --no-private --keep-local 2 --poll-interval 300
# (it reads HF_TOKEN or --hf-token-file; export HF_TOKEN="$(cat ~/.cache/huggingface/token)"
# in that window, never on the command line).
#
# Fail-safe, in a third window, so a crash never leaves the box billing idle:
#   scripts/vast_watchdog.sh /workspace/train.log 20
REPO_ROOT="${REPO_ROOT:-/workspace/complexity-framework}"
OI_ROOT="${OI_ROOT:-artifacts/OpenImagesV7}"
export OUTPUT="${OUTPUT:-artifacts/detector_open_images_v08_nano}"
HF_REPO_ID="${HF_REPO_ID:-AETHORIA-AI/TR-HASH-Vision-v8-2M-OpenImages}"
PYTHON="${PYTHON:-python}"

cd "$REPO_ROOT"
if ! OI_ROOT="$OI_ROOT" REPO_ROOT="$REPO_ROOT" \
  "$REPO_ROOT/scripts/vast_train_detector_open_images_v08_nano.sh"; then
  echo "[error] training failed; nothing was published" >&2
  exit 1
fi

# Release candidate: the checkpoint selected by validation (mAP50, or official
# COCO mAP50-95 when available) in $OUTPUT/best, else the last step_* written
# at the end of training.
CHECKPOINT="$OUTPUT/best"
if [[ ! -f "$CHECKPOINT/config.json" ]]; then
  CHECKPOINT="$(ls -d "$OUTPUT"/step_* 2>/dev/null | sort | tail -n 1 || true)"
fi
if [[ -z "$CHECKPOINT" || ! -f "$CHECKPOINT/config.json" ]]; then
  echo "[error] no best or final checkpoint found in $OUTPUT; nothing was published" >&2
  exit 1
fi
echo "[publish] $CHECKPOINT -> https://huggingface.co/$HF_REPO_ID"

"$PYTHON" scripts/publish_tr_hash_vision_hf.py \
  --dataset openimages \
  --class-names-from "$OI_ROOT/validation/annotations.json" \
  --repo-id "$HF_REPO_ID" \
  --checkpoint "$CHECKPOINT" \
  --output "artifacts/hf/$(basename "$HF_REPO_ID" | tr '[:upper:]' '[:lower:]')" \
  --push \
  --public
echo "[publish] done: https://huggingface.co/$HF_REPO_ID"
