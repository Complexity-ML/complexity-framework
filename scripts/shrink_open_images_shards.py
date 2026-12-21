"""Downscale already-downloaded Open Images shards into a new, smaller root.

``prepare_open_images_shards.py`` stores the original Flickr JPEGs. Training at
640 px (Mosaic canvas 1280) never needs more than about 1024 px on the longest
side, so full-resolution originals mostly cost disk, transfer time and JPEG
decode time. This script rewrites a prepared root shard by shard::

    python scripts/shrink_open_images_shards.py \\
        --input artifacts/OpenImagesV7 --output artifacts/OpenImagesV7-1024 \\
        --split train --max-side 1024 --processes 32

Each output shard gets resized images, an ``annotations.json`` whose pixel
boxes, widths and heights are scaled to the stored images, and a ``.done``
marker, so the run resumes after an interruption. The merged
``<split>/annotations.json`` is rebuilt at the end. The input root is never
modified; delete it yourself once the output is verified.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_open_images_shards import LICENSE_NOTE, merge_shards, shrink_jpeg  # noqa: E402


def _shrink_one(job: tuple[str, str, int, int]) -> tuple[str, int, int] | None:
    source, target, max_side, quality = job
    target_path = Path(target)
    try:
        if target_path.is_file():
            from PIL import Image

            with Image.open(target_path) as image:
                return target_path.name, *image.size
        payload, width, height = shrink_jpeg(Path(source).read_bytes(), max_side, quality)
        partial = target_path.with_suffix(".jpg.part")
        partial.write_bytes(payload)
        partial.replace(target_path)
        return target_path.name, width, height
    except Exception as error:  # a corrupt source image is dropped, like a failed download
        print(f"[warn] {source}: {error}", file=sys.stderr, flush=True)
        return None


def shrink_shard(shard_dir: Path, output_dir: Path, args, pool) -> tuple[int, int] | None:
    if (output_dir / ".done").is_file():
        return None
    shard = json.loads((shard_dir / "annotations.json").read_text())
    images_out = output_dir / "images"
    images_out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (
            str(shard_dir / "images" / image["file_name"]),
            str(images_out / image["file_name"]),
            args.max_side,
            args.jpeg_quality,
        )
        for image in shard["images"]
    ]
    sizes = {}
    for result in pool.map(_shrink_one, jobs, chunksize=64):
        if result is not None:
            name, width, height = result
            sizes[name] = (width, height)

    images, kept_ids = [], {}
    for image in shard["images"]:
        size = sizes.get(image["file_name"])
        if size is None:
            continue
        kept_ids[image["id"]] = (size[0] / image["width"], size[1] / image["height"])
        images.append({**image, "width": size[0], "height": size[1]})
    annotations = []
    for annotation in shard["annotations"]:
        scale = kept_ids.get(annotation["image_id"])
        if scale is None:
            continue
        sx, sy = scale
        x, y, w, h = annotation["bbox"]
        bbox = [x * sx, y * sy, w * sx, h * sy]
        annotations.append({**annotation, "bbox": bbox, "area": bbox[2] * bbox[3]})
    payload = {
        "info": {
            "description": f"{shard['info'].get('description', shard_dir.name)} "
            f"(max side {args.max_side})",
            "license": LICENSE_NOTE,
        },
        "images": images,
        "annotations": annotations,
        "categories": shard["categories"],
    }
    tmp = output_dir / "annotations.json.part"
    tmp.write_text(json.dumps(payload))
    tmp.replace(output_dir / "annotations.json")
    dropped = len(shard["images"]) - len(images)
    (output_dir / ".done").write_text(json.dumps({"images": len(images), "failed": dropped}))
    return len(images), dropped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()
    if args.max_side <= 0 or not 1 <= args.jpeg_quality <= 100 or args.processes <= 0:
        parser.error("--max-side and --processes must be positive, --jpeg-quality in [1, 100]")
    if args.input.resolve() == args.output.resolve():
        parser.error("--output must differ from --input; the input root is never modified")

    input_split = args.input / args.split
    output_split = args.output / args.split
    output_split.mkdir(parents=True, exist_ok=True)
    for name in ("LICENSE.txt",):
        if (args.input / name).is_file():
            shutil.copy2(args.input / name, args.output / name)

    shards = sorted(path for path in input_split.glob("shard-*") if (path / ".done").is_file())
    if not shards:
        parser.error(f"no completed shards under {input_split}")
    categories = None
    with ProcessPoolExecutor(args.processes) as pool:
        for shard_dir in shards:
            started = time.time()
            result = shrink_shard(shard_dir, output_split / shard_dir.name, args, pool)
            if result is None:
                print(f"[skip] {shard_dir.name}: already shrunk", flush=True)
            else:
                kept, dropped = result
                rate = kept / max(time.time() - started, 1e-6)
                print(
                    f"[done] {shard_dir.name}: {kept} images ({dropped} dropped, {rate:.0f} img/s)",
                    flush=True,
                )
            if categories is None:
                categories = json.loads(
                    (output_split / shard_dir.name / "annotations.json").read_text()
                )["categories"]
    total = merge_shards(output_split, categories)
    print(f"[merged] {output_split / 'annotations.json'}: {total} images", flush=True)


if __name__ == "__main__":
    main()
