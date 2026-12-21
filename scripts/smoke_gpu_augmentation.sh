#!/bin/bash
# Short local check of --augmentation-device gpu, no dataset download.
#
# Builds a tiny synthetic YOLO dataset, runs the augmentation tests, measures
# augmentation throughput on the device, then trains the v8 nano detector for
# a few hundred steps twice (CPU recipe vs device recipe) and prints images/s.
#
#   bash scripts/smoke_gpu_augmentation.sh                 # auto: mps > cuda > cpu
#   DEVICE=cuda IMAGES=2000 bash scripts/smoke_gpu_augmentation.sh
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
DEVICE="${DEVICE:-$("$PYTHON" -c 'import torch; print("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")')}"
IMAGES="${IMAGES:-512}"
IMAGE_SIZE="${IMAGE_SIZE:-320}"
BATCH_SIZE="${BATCH_SIZE:-16}"
WORKERS="${WORKERS:-4}"
EPOCHS="${EPOCHS:-2}"
ROOT="${SMOKE_ROOT:-artifacts/smoke_gpu_augmentation}"

echo "[smoke] python=$("$PYTHON" -c 'import sys; print(sys.executable)') device=$DEVICE images=$IMAGES size=$IMAGE_SIZE"

"$PYTHON" - "$ROOT" "$IMAGES" <<'PY'
import random, sys
from pathlib import Path
from PIL import Image, ImageDraw

root, count = Path(sys.argv[1]), int(sys.argv[2])
colors = [(230, 60, 60), (60, 200, 90), (70, 110, 240), (240, 200, 40), (200, 80, 220)]
for split, n in (("train", count), ("val", max(count // 8, 16))):
    images, labels = root / split / "images", root / split / "labels"
    if images.is_dir() and len(list(images.glob("*.jpg"))) == n:
        continue
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0 if split == "train" else 1)
    for index in range(n):
        width, height = rng.randint(400, 1000), rng.randint(300, 800)
        image = Image.new("RGB", (width, height), tuple(rng.randint(30, 140) for _ in range(3)))
        draw, rows = ImageDraw.Draw(image), []
        for _ in range(rng.randint(1, 6)):
            cls = rng.randrange(len(colors))
            w, h = rng.randint(30, width // 2), rng.randint(30, height // 2)
            x, y = rng.randint(0, width - w), rng.randint(0, height - h)
            (draw.rectangle if cls % 2 else draw.ellipse)((x, y, x + w, y + h), fill=colors[cls])
            rows.append(f"{cls} {(x + w / 2) / width} {(y + h / 2) / height} {w / width} {h / height}")
        image.save(images / f"{index:06d}.jpg", quality=90)
        (labels / f"{index:06d}.txt").write_text("\n".join(rows))
print(f"[smoke] dataset ready in {root}")
PY

echo "[smoke] unit tests"
"$PYTHON" -m pytest -q -p no:cacheprovider tests/test_detector_gpu_augmentations.py

echo "[smoke] augmentation throughput"
"$PYTHON" scripts/check_gpu_augmentation_throughput.py --device "$DEVICE" \
  --image-size "$IMAGE_SIZE" --batch-size "$BATCH_SIZE" \
  --mosaic-canvas-size $((IMAGE_SIZE * 2)) --steps 10

run() {
  local mode="$1"
  local output="$ROOT/run_$mode"
  local log="$ROOT/run_$mode.log"
  local started=$SECONDS
  "$PYTHON" -m complexity.vision.detection.training \
    --optimizer musgd \
    --yolo-images "$ROOT/train/images" --yolo-labels "$ROOT/train/labels" \
    --validation-yolo-images "$ROOT/val/images" --validation-yolo-labels "$ROOT/val/labels" \
    --device "$DEVICE" --no-amp \
    --image-size "$IMAGE_SIZE" --patch-size 8 \
    --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --nominal-batch-size "$BATCH_SIZE" \
    --workers "$WORKERS" --image-backend pillow \
    --augmentation strong --augmentation-device "$mode" \
    --mosaic 1.0 --mosaic-tiles 16 --mosaic-canvas-size $((IMAGE_SIZE * 2)) \
    --mixup 0.012 --close-mosaic-epochs 1 \
    --gpu-mosaic-pool-batches 2 \
    --eval-every "$EPOCHS" \
    --output "$output" >"$log" 2>&1
  local status=$?
  local elapsed=$((SECONDS - started))
  local samples=$((IMAGES * EPOCHS))
  echo "[smoke] augmentation=$mode exit=$status ${elapsed}s (~$((samples / (elapsed > 0 ? elapsed : 1))) img/s incl. startup+eval) log=$log"
  grep -E "validation epoch|Training complete" "$log" | tail -2 || true
  return $status
}

run cpu
run gpu
echo "[smoke] done"
