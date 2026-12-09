import json

import numpy as np
import pytest
import torch
from PIL import Image

from complexity.vision.detection.data import CocoDetectionDataset
from complexity.vision.detection.training import _statistics_targets


def _write_coco(tmp_path, *, with_sizes: bool = True):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    sizes = {"a.jpg": (100, 50), "b.jpg": (40, 80), "c.jpg": (64, 64)}
    for name, size in sizes.items():
        Image.new("RGB", size, (10, 20, 30)).save(images_dir / name)
    images = []
    for image_id, name in ((7, "a.jpg"), (3, "b.jpg"), (42, "c.jpg")):
        record = {"id": image_id, "file_name": name}
        if with_sizes:
            record["width"], record["height"] = sizes[name]
        images.append(record)
    coco = {
        "images": images,
        # Non-contiguous category ids, listed out of order.
        "categories": [{"id": 90}, {"id": 5}, {"id": 17}],
        # Annotations interleaved across images; image 42 has none.
        "annotations": [
            {"image_id": 3, "bbox": [4, 8, 20, 40], "category_id": 90},
            {"image_id": 7, "bbox": [10, 5, 30, 20], "category_id": 17},
            {"image_id": 7, "bbox": [0, 0, 100, 50], "category_id": 5},
            {"image_id": 3, "bbox": [0, 0, 10, 10], "category_id": 5},
        ],
    }
    annotations_path = tmp_path / "instances.json"
    annotations_path.write_text(json.dumps(coco))
    return annotations_path, images_dir


def test_compact_storage_layout_and_targets(tmp_path):
    annotations_path, images_dir = _write_coco(tmp_path)
    dataset = CocoDetectionDataset(annotations_path, images_dir, image_size=32)

    assert not hasattr(dataset, "images")
    assert not hasattr(dataset, "annotations_by_image")
    assert len(dataset) == 3
    assert dataset.num_classes == 3
    assert dataset.class_to_category == (5, 17, 90)
    assert dataset.category_to_class == {5: 0, 17: 1, 90: 2}
    assert dataset.image_ids.dtype == np.int64
    assert dataset.image_ids.tolist() == [7, 3, 42]
    assert dataset.box_offsets.tolist() == [0, 2, 4, 4]
    assert dataset.boxes.dtype == np.float32
    assert dataset.box_classes.dtype == np.int32

    _, targets = dataset._load_raw(0)  # a.jpg 100x50, annotation order kept
    expected = torch.tensor(
        [
            [25 / 100, 15 / 50, 30 / 100, 20 / 50, 1.0],
            [50 / 100, 25 / 50, 100 / 100, 50 / 50, 0.0],
        ]
    )
    assert targets.dtype == torch.float32
    torch.testing.assert_close(targets, expected)

    _, targets = dataset._load_raw(1)  # b.jpg 40x80
    expected = torch.tensor(
        [
            [14 / 40, 28 / 80, 20 / 40, 40 / 80, 2.0],
            [5 / 40, 5 / 80, 10 / 40, 10 / 80, 0.0],
        ]
    )
    torch.testing.assert_close(targets, expected)

    _, targets = dataset._load_raw(2)  # no annotations
    assert targets.shape == (0, 5)
    assert targets.dtype == torch.float32


def test_compact_storage_metadata(tmp_path):
    annotations_path, images_dir = _write_coco(tmp_path)
    dataset = CocoDetectionDataset(
        annotations_path, images_dir, image_size=32, return_metadata=True
    )
    pixels, targets, metadata = dataset[0]
    assert pixels.shape == (3, 32, 32)
    assert targets.shape == (2, 5)
    assert type(metadata["image_id"]) is int
    assert metadata == {
        "image_id": 7,
        "original_width": 100,
        "original_height": 50,
        "image_size": 32,
        "scale": 0.32,
        "left": 0,
        "top": 8,
    }
    _, empty_targets, metadata = dataset[2]
    assert empty_targets.shape == (0, 5)
    assert metadata["image_id"] == 42


@pytest.mark.parametrize("with_sizes", [True, False])
def test_compact_storage_statistics_targets(tmp_path, with_sizes):
    annotations_path, images_dir = _write_coco(tmp_path, with_sizes=with_sizes)
    dataset = CocoDetectionDataset(annotations_path, images_dir, image_size=32)
    torch.testing.assert_close(
        _statistics_targets(dataset, 1),
        torch.tensor([[0.0, 0.0, 20 / 40, 40 / 80, 2.0], [0.0, 0.0, 10 / 40, 10 / 80, 0.0]]),
    )
    assert _statistics_targets(dataset, 2).shape == (0, 5)


def test_compact_storage_without_categories_and_with_no_annotations(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    Image.new("RGB", (10, 10)).save(images_dir / "x.jpg")
    path = tmp_path / "instances.json"
    path.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "x.jpg"}, {"id": 2, "file_name": "x.jpg"}],
                "annotations": [{"image_id": 2, "bbox": [1, 2, 3, 4], "category_id": 12}],
            }
        )
    )
    dataset = CocoDetectionDataset(path, images_dir, image_size=16)
    assert dataset.class_to_category == (12,)
    assert dataset.box_offsets.tolist() == [0, 0, 1]
    _, targets = dataset._load_raw(1)
    torch.testing.assert_close(targets, torch.tensor([[0.25, 0.4, 0.3, 0.4, 0.0]]))
