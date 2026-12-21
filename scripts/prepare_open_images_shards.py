"""Download Open Images V7 boxes in resumable shards and write COCO JSON.

Open Images annotations are CC BY 4.0 and images are listed as CC BY 2.0
(commercial use with attribution; Google does not verify each Flickr license).

Each shard holds ``--shard-size`` images and is written atomically::

    OUT/<split>/shard-00000/images/<ImageID>.jpg
    OUT/<split>/shard-00000/annotations.json   (COCO, category ids 1..600)
    OUT/<split>/shard-00000/.done

Completed shards are skipped on restart, like the cached token shards. After
each shard, ``OUT/<split>/annotations.json`` is rewritten to cover every
completed shard, with ``file_name`` relative to ``OUT/<split>``, so training can
start on the first shards with ``--annotations OUT/train/annotations.json
--images OUT/train`` while later shards keep downloading.

The bbox CSVs are sorted by ImageID, so they are streamed once with constant
memory: the 2.3 GB train CSV is never held in RAM.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import io
import json
import os
import shutil
import sys
import time
import urllib.request
from itertools import groupby
from pathlib import Path
from typing import Iterator

from PIL import Image

CLASSES_URL = "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv"
BOX_URLS = {
    "train": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
    "validation": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
}
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"
LICENSE_NOTE = (
    "Open Images V7: annotations CC BY 4.0 (Google LLC); images listed as CC BY 2.0 "
    "by their Flickr authors. Attribution required."
)


def fetch(url: str, target: Path) -> Path:
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    # Per-process partial name: concurrent --num-procs runs may fetch the same file.
    partial = target.with_suffix(f"{target.suffix}.{os.getpid()}.part")
    print(f"[download] {url}", flush=True)
    with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as handle:
        shutil.copyfileobj(response, handle, length=1 << 22)
    partial.replace(target)
    return target


def load_classes(path: Path) -> list[tuple[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [(row["LabelName"], row["DisplayName"]) for row in rows]


def iter_images(path: Path) -> Iterator[tuple[str, list[dict[str, str]]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        previous = ""
        for image_id, rows in groupby(csv.DictReader(handle), key=lambda row: row["ImageID"]):
            if image_id < previous:
                raise ValueError("bbox CSV must be sorted by ImageID")
            previous = image_id
            yield image_id, list(rows)


def chunks(images, size):
    batch = []
    for item in images:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def shrink_jpeg(payload: bytes, max_side: int, quality: int) -> tuple[bytes, int, int]:
    """Downscale so the longest side is at most ``max_side``; smaller images are kept as-is.

    Boxes stay correct because annotations are rebuilt from the stored size:
    Open Images coordinates are normalized, and COCO pixel boxes derive from them.
    """

    with Image.open(io.BytesIO(payload)) as image:
        width, height = image.size
        if not max_side or max(width, height) <= max_side:
            return payload, width, height
        scale = max_side / max(width, height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        # JPEG draft mode decodes at 1/2, 1/4 or 1/8 scale first: much faster.
        image.draft("RGB", size)
        image = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=quality, optimize=False)
        return output.getvalue(), size[0], size[1]


def download_image(
    split: str,
    image_id: str,
    target: Path,
    retries: int,
    max_side: int = 0,
    quality: int = 90,
) -> tuple[int, int]:
    url = IMAGE_URL.format(split=split, image_id=image_id)
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                payload = response.read()
            payload, width, height = shrink_jpeg(payload, max_side, quality)
            # Write then rename: a killed process never leaves a truncated .jpg.
            partial = target.with_suffix(".jpg.part")
            partial.write_bytes(payload)
            partial.replace(target)
            return width, height
        except Exception:
            if attempt == retries:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def complete_image_size(path: Path) -> tuple[int, int] | None:
    """Size of an already-downloaded JPEG, or None if it is truncated/corrupt."""
    try:
        with path.open("rb") as handle:
            handle.seek(-2, os.SEEK_END)
            complete = handle.read(2) == b"\xff\xd9"
        with Image.open(path) as image:
            if not complete:
                # Some originals carry padding after the EOI marker: only a
                # full decode tells them apart from a truncated download.
                image.load()
            return image.size
    except (OSError, ValueError):
        return None


def coco_annotations(rows, width, height, image_index, next_id, label_to_id, keep_groups):
    annotations = []
    for row in rows:
        if row.get("IsGroupOf") == "1" and not keep_groups:
            continue
        category = label_to_id.get(row["LabelName"])
        if category is None:
            continue
        x1, x2 = float(row["XMin"]) * width, float(row["XMax"]) * width
        y1, y2 = float(row["YMin"]) * height, float(row["YMax"]) * height
        if x2 <= x1 or y2 <= y1:
            continue
        annotations.append(
            {
                "id": next_id + len(annotations),
                "image_id": image_index,
                "category_id": category,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1),
                "iscrowd": int(row.get("IsGroupOf") == "1"),
            }
        )
    return annotations


def build_shard(split, shard_index, batch, split_root, categories, label_to_id, args):
    name = f"shard-{shard_index:05d}"
    shard_dir = split_root / name
    if (shard_dir / ".done").is_file():
        return name, None
    images_dir = shard_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    for leftover in images_dir.glob("*.part"):
        leftover.unlink(missing_ok=True)

    def one(item):
        image_id, _ = item
        target = images_dir / f"{image_id}.jpg"
        if target.is_file():
            size = complete_image_size(target)
            if size is not None:
                if args.max_side and max(size) > args.max_side:
                    payload, width, height = shrink_jpeg(
                        target.read_bytes(), args.max_side, args.jpeg_quality
                    )
                    partial = target.with_suffix(".jpg.part")
                    partial.write_bytes(payload)
                    partial.replace(target)
                    return width, height
                return size
            target.unlink(missing_ok=True)
        return download_image(
            split, image_id, target, args.retries, args.max_side, args.jpeg_quality
        )

    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(one, item): index for index, item in enumerate(batch)}
        sizes = [None] * len(batch)
        for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            try:
                sizes[futures[future]] = future.result()
            except Exception as error:  # missing/removed Flickr images are skipped
                print(f"[warn] {name}: {error}", file=sys.stderr, flush=True)
            if done % 2000 == 0:
                rate = done / max(time.time() - started, 1e-6)
                print(f"[progress] {name}: {done}/{len(batch)} ({rate:.0f} img/s)", flush=True)

    images, annotations, failed = [], [], 0
    for (image_id, rows), size in zip(batch, sizes):
        if size is None:
            failed += 1
            continue
        width, height = size
        image_index = len(images) + 1
        images.append(
            {"id": image_index, "file_name": f"{image_id}.jpg", "width": width, "height": height}
        )
        annotations += coco_annotations(
            rows,
            width,
            height,
            image_index,
            len(annotations) + 1,
            label_to_id,
            args.keep_group_boxes,
        )
    payload = {
        "info": {"description": f"Open Images V7 {split} {name}", "license": LICENSE_NOTE},
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    tmp = shard_dir / "annotations.json.part"
    tmp.write_text(json.dumps(payload))
    tmp.replace(shard_dir / "annotations.json")
    (shard_dir / ".done").write_text(json.dumps({"images": len(images), "failed": failed}))
    return name, (len(images), failed)


def merge_shards(split_root: Path, categories) -> int:
    images, annotations = [], []
    for shard_dir in sorted(split_root.glob("shard-*")):
        if not (shard_dir / ".done").is_file():
            continue
        shard = json.loads((shard_dir / "annotations.json").read_text())
        offset_image, offset_box = len(images), len(annotations)
        for image in shard["images"]:
            images.append(
                {
                    **image,
                    "id": image["id"] + offset_image,
                    "file_name": f"{shard_dir.name}/images/{image['file_name']}",
                }
            )
        for annotation in shard["annotations"]:
            annotations.append(
                {
                    **annotation,
                    "id": annotation["id"] + offset_box,
                    "image_id": annotation["image_id"] + offset_image,
                }
            )
    # Per-process temp name: concurrent --num-procs merges never collide.
    tmp = split_root / f"annotations.json.{os.getpid()}.part"
    tmp.write_text(
        json.dumps(
            {
                "info": {"description": "Open Images V7 merged shards", "license": LICENSE_NOTE},
                "images": images,
                "annotations": annotations,
                "categories": categories,
            }
        )
    )
    tmp.replace(split_root / "annotations.json")
    return len(images)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("artifacts/OpenImagesV7"))
    parser.add_argument("--split", choices=tuple(BOX_URLS), default="train")
    parser.add_argument("--shard-size", type=int, default=50_000)
    parser.add_argument("--max-shards", type=int, default=0, help="0 = every shard")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("OI_WORKERS", 64)))
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--max-side",
        type=int,
        default=0,
        help=(
            "downscale images whose longest side exceeds this (e.g. 1024 for "
            "640 px training with a 1280 Mosaic canvas); 0 keeps originals"
        ),
    )
    parser.add_argument(
        "--jpeg-quality", type=int, default=90, help="JPEG quality for downscaled images"
    )
    parser.add_argument(
        "--keep-group-boxes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep IsGroupOf boxes (marked iscrowd=1; the trainer treats them as boxes)",
    )
    parser.add_argument(
        "--num-procs", type=int, default=1, help="split shards across N concurrent processes"
    )
    parser.add_argument(
        "--proc-index", type=int, default=0, help="build only shards with index %% N == K"
    )
    args = parser.parse_args()
    if args.shard_size <= 0 or args.workers <= 0:
        parser.error("--shard-size and --workers must be positive")
    if args.max_side < 0 or not 1 <= args.jpeg_quality <= 100:
        parser.error("--max-side must be >= 0 and --jpeg-quality in [1, 100]")
    if args.num_procs <= 0 or not 0 <= args.proc_index < args.num_procs:
        parser.error("--proc-index must be in [0, --num-procs)")

    meta = args.output / "metadata"
    classes = load_classes(fetch(CLASSES_URL, meta / "class-descriptions-boxable.csv"))
    label_to_id = {label: index + 1 for index, (label, _) in enumerate(classes)}
    categories = [
        {"id": index + 1, "name": name, "freebase_id": label}
        for index, (label, name) in enumerate(classes)
    ]
    (args.output / "LICENSE.txt").write_text(LICENSE_NOTE + "\n")
    boxes = fetch(BOX_URLS[args.split], meta / f"{args.split}-annotations-bbox.csv")
    split_root = args.output / args.split
    split_root.mkdir(parents=True, exist_ok=True)

    for shard_index, batch in enumerate(chunks(iter_images(boxes), args.shard_size)):
        if args.max_shards and shard_index >= args.max_shards:
            break
        if shard_index % args.num_procs != args.proc_index:
            continue
        started = time.time()
        name, result = build_shard(
            args.split, shard_index, batch, split_root, categories, label_to_id, args
        )
        if result is None:
            print(f"[skip] {name} already complete", flush=True)
            continue
        total = merge_shards(split_root, categories)
        print(
            f"[done] {name}: {result[0]} images ({result[1]} missing) in "
            f"{time.time() - started:.0f}s; {total} images ready in {split_root}",
            flush=True,
        )
    total = merge_shards(split_root, categories)
    print(f"[ready] {total} {args.split} images: {split_root / 'annotations.json'}")


if __name__ == "__main__":
    main()
