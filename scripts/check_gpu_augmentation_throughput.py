"""Measure batched device augmentation throughput (no dataset or model needed).

Example (Apple Silicon)::

    python scripts/check_gpu_augmentation_throughput.py --device mps
    python scripts/check_gpu_augmentation_throughput.py --device cuda --batch-size 64
"""

from __future__ import annotations

import argparse
import time

import torch

from complexity.vision.detection.gpu_augmentations import GPUDetectionAugmenter


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--mosaic-tiles", type=int, default=16)
    parser.add_argument("--mosaic-canvas-size", type=int, default=1280)
    parser.add_argument("--boxes-per-image", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()

    device = torch.device(args.device)
    augmenter = GPUDetectionAugmenter(
        args.image_size,
        mode="strong",
        seed=0,
        mosaic_probability=1.0,
        mixup_probability=0.012,
        random_erasing_probability=0.0,
        total_epochs=0,
        close_mosaic_epochs=0,
        mosaic_tiles=args.mosaic_tiles,
        mosaic_canvas_size=args.mosaic_canvas_size,
        mosaic_chunk_size=args.chunk_size,
    )
    images = torch.randint(
        0, 256, (args.batch_size, 3, args.image_size, args.image_size), dtype=torch.uint8
    ).to(device)
    targets = []
    for _ in range(args.batch_size):
        centers = torch.rand(args.boxes_per_image, 2) * 0.6 + 0.2
        sizes = torch.rand(args.boxes_per_image, 2) * 0.2 + 0.05
        classes = torch.randint(0, 80, (args.boxes_per_image, 1)).float()
        targets.append(torch.cat((centers, sizes, classes), dim=1).to(device))

    for step in range(3):
        augmenter(images, targets, batch_index=step)
    synchronize(device)
    start = time.perf_counter()
    for step in range(args.steps):
        augmenter(images, targets, batch_index=step)
    synchronize(device)
    elapsed = time.perf_counter() - start
    samples = args.steps * args.batch_size
    print(
        f"device={device} batch={args.batch_size} size={args.image_size} "
        f"tiles={args.mosaic_tiles} canvas={args.mosaic_canvas_size}: "
        f"{samples / elapsed:.1f} augmented images/s "
        f"({1000 * elapsed / args.steps:.1f} ms/batch); "
        f"CPU workers now decode 1 image per sample instead of {args.mosaic_tiles}"
    )


if __name__ == "__main__":
    main()
