"""Batched device augmentation for the TR-HASH detector (runs on CPU in CI)."""

from __future__ import annotations

import torch

from complexity.vision.detection.gpu_augmentations import GPUDetectionAugmenter

SIZE = 64
PALETTE = torch.tensor(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
    ]
)


def _batch(batch: int = 8, *, seed: int = 0):
    """Gray images with one solid box each; the box color encodes its class."""

    generator = torch.Generator().manual_seed(seed)
    images = torch.full((batch, 3, SIZE, SIZE), 114, dtype=torch.uint8)
    targets = []
    for index in range(batch):
        cls = index % len(PALETTE)
        width, height = (int(v) for v in torch.randint(16, 32, (2,), generator=generator))
        left = int(torch.randint(0, SIZE - width, (1,), generator=generator))
        top = int(torch.randint(0, SIZE - height, (1,), generator=generator))
        color = (PALETTE[cls] * 255).to(torch.uint8).view(3, 1, 1)
        images[index, :, top : top + height, left : left + width] = color
        targets.append(
            torch.tensor(
                [
                    [
                        (left + width / 2) / SIZE,
                        (top + height / 2) / SIZE,
                        width / SIZE,
                        height / SIZE,
                        float(cls),
                    ]
                ]
            )
        )
    return images, targets


def _augmenter(**overrides):
    values = dict(
        mode=None,
        seed=7,
        mosaic_probability=0.0,
        mixup_probability=0.0,
        random_erasing_probability=0.0,
        total_epochs=0,
        close_mosaic_epochs=0,
    )
    values.update(overrides)
    return GPUDetectionAugmenter(SIZE, **values)


def _assert_boxes_match_colors(pixel_values, targets, *, tolerance=0.2):
    images = pixel_values * 0.5 + 0.5
    checked = 0
    for image, image_targets in zip(images, targets):
        for cx, cy, w, h, cls in image_targets.tolist():
            # Sample the inner half of the box to stay clear of resampled edges.
            x1, x2 = round((cx - w / 4) * SIZE), round((cx + w / 4) * SIZE)
            y1, y2 = round((cy - h / 4) * SIZE), round((cy + h / 4) * SIZE)
            if x2 <= x1 or y2 <= y1:
                continue
            mean = image[:, y1:y2, x1:x2].mean(dim=(1, 2))
            assert torch.allclose(mean, PALETTE[int(cls)], atol=tolerance), (mean, cls)
            checked += 1
    return checked


def test_output_contract_and_range():
    images, targets = _batch()
    augmenter = _augmenter(mode="strong", mosaic_probability=1.0, mixup_probability=0.5,
                           random_erasing_probability=0.5)
    pixel_values, out_targets = augmenter(images, targets, batch_index=0)
    assert pixel_values.shape == (8, 3, SIZE, SIZE)
    assert pixel_values.dtype == torch.float32
    assert pixel_values.min() >= -1.0 and pixel_values.max() <= 1.0
    assert len(out_targets) == 8
    for image_targets in out_targets:
        assert image_targets.shape[1] == 5
        if image_targets.numel():
            assert (image_targets[:, :4] >= 0).all() and (image_targets[:, :4] <= 1).all()


def test_identity_without_augmentation_matches_normalization():
    images, targets = _batch()
    pixel_values, out_targets = _augmenter()(images, targets, batch_index=0)
    expected = images.float() / 255.0 * 2.0 - 1.0
    assert torch.allclose(pixel_values, expected)
    for before, after in zip(targets, out_targets):
        assert torch.allclose(before, after)


def test_same_batch_index_is_deterministic():
    images, targets = _batch()
    first = _augmenter(mode="strong", mosaic_probability=1.0)(images, targets, batch_index=3)
    second = _augmenter(mode="strong", mosaic_probability=1.0)(images, targets, batch_index=3)
    other = _augmenter(mode="strong", mosaic_probability=1.0)(images, targets, batch_index=4)
    assert torch.equal(first[0], second[0])
    assert all(torch.equal(a, b) for a, b in zip(first[1], second[1]))
    assert not torch.equal(first[0], other[0])


def test_mosaic_boxes_follow_pixels():
    images, targets = _batch(batch=16)
    augmenter = _augmenter(mosaic_probability=1.0, mosaic_tiles=4, mosaic_canvas_size=128)
    pixel_values, out_targets = augmenter(images, targets, batch_index=1)
    assert _assert_boxes_match_colors(pixel_values, out_targets) > 8


def test_mosaic_16_tiles_without_crop():
    images, targets = _batch(batch=16)
    augmenter = _augmenter(mosaic_probability=1.0, mosaic_tiles=16, mosaic_canvas_size=SIZE)
    pixel_values, out_targets = augmenter(images, targets, batch_index=2)
    # Every sample holds 16 tiles; most source boxes survive at quarter scale.
    assert sum(len(t) for t in out_targets) > 16 * 8
    assert _assert_boxes_match_colors(pixel_values, out_targets, tolerance=0.3) > 0


def test_flip_and_scale_translate_keep_boxes_on_pixels():
    images, targets = _batch(batch=16)
    augmenter = _augmenter(mode="strong")
    generator = augmenter.generator(5)
    unit = augmenter.to_unit_float(images)
    from complexity.vision.detection.gpu_augmentations import _pack_targets, _unpack_targets

    packed = _pack_targets(targets, unit.device)
    unit, packed = augmenter._flip(unit, packed, generator)
    unit, packed = augmenter._scale_translate(unit, packed, generator)
    out_targets = _unpack_targets(packed, unit.shape[0])
    assert _assert_boxes_match_colors(unit * 2 - 1, out_targets) > 8


def test_close_mosaic_epochs_disable_mosaic():
    images, targets = _batch()
    augmenter = _augmenter(mosaic_probability=1.0, total_epochs=10, close_mosaic_epochs=2)
    augmenter.set_epoch(8)
    pixel_values, out_targets = augmenter(images, targets, batch_index=0)
    assert torch.allclose(pixel_values, images.float() / 255.0 * 2.0 - 1.0)
    assert [len(t) for t in out_targets] == [1] * 8


def test_mixup_appends_donor_targets():
    images, targets = _batch()
    pixel_values, out_targets = _augmenter(mixup_probability=1.0)(images, targets, batch_index=0)
    assert all(len(t) == 2 for t in out_targets)


def test_pool_adds_sources_from_previous_batches():
    augmenter = _augmenter(mosaic_probability=1.0, pool_batches=2)
    first_images, first_targets = _batch(seed=1)
    augmenter(first_images, first_targets, batch_index=0)
    images, targets = _batch(seed=2)
    pixel_values, out_targets = augmenter(images, targets, batch_index=1)
    assert len(augmenter._pool) == 2
    assert _assert_boxes_match_colors(pixel_values, out_targets) > 0
    augmenter.reset_pool()
    assert not augmenter._pool


def test_accepts_normalized_float_inputs():
    images, targets = _batch()
    normalized = images.float() / 255.0 * 2.0 - 1.0
    from_uint8 = _augmenter(mode="light")(images, targets, batch_index=0)[0]
    from_float = _augmenter(mode="light")(normalized, targets, batch_index=0)[0]
    assert torch.allclose(from_uint8, from_float, atol=1e-5)


def test_mosaic_tiles_are_distinct_when_the_pool_allows():
    augmenter = _augmenter(mosaic_probability=1.0, mosaic_tiles=16, mosaic_canvas_size=SIZE)
    images, targets = _batch(batch=32)
    unit = augmenter.to_unit_float(images)
    captured = {}
    original = torch.cat

    def spy(tensors, dim=0, **kwargs):
        result = original(tensors, dim=dim, **kwargs)
        if dim == 1 and result.ndim == 2 and result.shape[1] == 16 and result.dtype == torch.long:
            captured["sources"] = result
        return result

    torch.cat = spy
    try:
        from complexity.vision.detection.gpu_augmentations import _pack_targets

        augmenter._mosaic(
            unit.clone(),
            _pack_targets(targets, unit.device),
            unit,
            _pack_targets(targets, unit.device),
            torch.arange(32),
            augmenter.generator(0),
        )
    finally:
        torch.cat = original
    sources = captured["sources"]
    assert torch.equal(sources[:, 0], torch.arange(32))
    assert all(len(set(row.tolist())) == 16 for row in sources)
