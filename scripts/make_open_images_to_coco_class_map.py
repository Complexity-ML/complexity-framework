"""Write the --class-map that seeds a COCO head from an Open Images detector.

The map is ``{coco_class_index: open_images_class_index}`` (contiguous training
indices, i.e. sorted category ids for COCO and row order of
``class-descriptions-boxable.csv`` for Open Images). COCO classes without an
Open Images counterpart are left out and keep their fresh initialization.

    python scripts/make_open_images_to_coco_class_map.py \\
        --open-images-classes artifacts/OpenImagesV7/metadata/class-descriptions-boxable.csv \\
        --output artifacts/open_images_to_coco_class_map.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

# COCO 2017 class names in sorted category-id order (training index 0..79),
# each with its Open Images V7 boxable display name.
COCO_TO_OPEN_IMAGES = [
    ("person", "Person"),
    ("bicycle", "Bicycle"),
    ("car", "Car"),
    ("motorcycle", "Motorcycle"),
    ("airplane", "Fixed-wing aircraft"),
    ("bus", "Bus"),
    ("train", "Train"),
    ("truck", "Truck"),
    ("boat", "Boat"),
    ("traffic light", "Traffic light"),
    ("fire hydrant", "Fire hydrant"),
    ("stop sign", "Stop sign"),
    ("parking meter", "Parking meter"),
    ("bench", "Bench"),
    ("bird", "Bird"),
    ("cat", "Cat"),
    ("dog", "Dog"),
    ("horse", "Horse"),
    ("sheep", "Sheep"),
    ("cow", "Cattle"),
    ("elephant", "Elephant"),
    ("bear", "Bear"),
    ("zebra", "Zebra"),
    ("giraffe", "Giraffe"),
    ("backpack", "Backpack"),
    ("umbrella", "Umbrella"),
    ("handbag", "Handbag"),
    ("tie", "Tie"),
    ("suitcase", "Suitcase"),
    ("frisbee", "Flying disc"),
    ("skis", "Ski"),
    ("snowboard", "Snowboard"),
    ("sports ball", "Ball (Object)"),
    ("kite", "Kite"),
    ("baseball bat", "Baseball bat"),
    ("baseball glove", "Baseball glove"),
    ("skateboard", "Skateboard"),
    ("surfboard", "Surfboard"),
    ("tennis racket", "Tennis racket"),
    ("bottle", "Bottle"),
    ("wine glass", "Wine glass"),
    ("cup", "Coffee cup"),
    ("fork", "Fork"),
    ("knife", "Knife"),
    ("spoon", "Spoon"),
    ("bowl", "Bowl"),
    ("banana", "Banana"),
    ("apple", "Apple"),
    ("sandwich", "Sandwich"),
    ("orange", "Orange (fruit)"),
    ("broccoli", "Broccoli"),
    ("carrot", "Carrot"),
    ("hot dog", "Hot dog"),
    ("pizza", "Pizza"),
    ("donut", "Doughnut"),
    ("cake", "Cake"),
    ("chair", "Chair"),
    ("couch", "Couch"),
    ("potted plant", "Houseplant"),
    ("bed", "Bed"),
    ("dining table", "Kitchen & dining room table"),
    ("toilet", "Toilet"),
    ("tv", "Television"),
    ("laptop", "Laptop"),
    ("mouse", "Computer mouse"),
    ("remote", "Remote control"),
    ("keyboard", "Computer keyboard"),
    ("cell phone", "Mobile phone"),
    ("microwave", "Microwave oven"),
    ("oven", "Oven"),
    ("toaster", "Toaster"),
    ("sink", "Sink"),
    ("refrigerator", "Refrigerator"),
    ("book", "Book"),
    ("clock", "Clock"),
    ("vase", "Vase"),
    ("scissors", "Scissors"),
    ("teddy bear", "Teddy bear"),
    ("hair drier", "Hair dryer"),
    ("toothbrush", "Toothbrush"),
]


def build_class_map(open_images_names: list[str]) -> tuple[dict[str, int], list[str]]:
    index = {name: position for position, name in enumerate(open_images_names)}
    mapping: dict[str, int] = {}
    missing: list[str] = []
    for coco_index, (coco_name, open_images_name) in enumerate(COCO_TO_OPEN_IMAGES):
        if open_images_name in index:
            mapping[str(coco_index)] = index[open_images_name]
        else:
            missing.append(f"{coco_name} -> {open_images_name}")
    return mapping, missing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--open-images-classes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with args.open_images_classes.open(newline="", encoding="utf-8") as handle:
        names = [row["DisplayName"] for row in csv.DictReader(handle)]
    mapping, missing = build_class_map(names)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(mapping, indent=1) + "\n")
    print(f"mapped {len(mapping)}/{len(COCO_TO_OPEN_IMAGES)} COCO classes -> {args.output}")
    for line in missing:
        print(f"  not in Open Images: {line}", file=sys.stderr)


if __name__ == "__main__":
    main()
