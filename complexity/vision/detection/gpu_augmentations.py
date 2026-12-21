"""Batched, box-aware detector augmentations that run on the training device.

The CPU :class:`~complexity.vision.detection.augmentations.DetectionAugmenter`
decodes ``mosaic_tiles`` source images for every Mosaic sample. With a 4x4
Mosaic that is sixteen JPEG decodes per training image, which saturates the
DataLoader long before a small detector saturates the GPU.

:class:`GPUDetectionAugmenter` moves the whole recipe onto the device that
trains the model (CUDA or MPS). DataLoader workers only decode and letterbox
each image once and ship it as ``uint8``; the augmenter then builds Mosaic
canvases by recombining images that are already on the device, so every
decoded image is reused by many Mosaic samples.

Recipe order mirrors the CPU augmenter::

    Mosaic (or raw) -> horizontal flip -> brightness/contrast/saturation
    -> [strong] scale/translate, grayscale, blur -> MixUp -> random erasing

Targets use the framework convention: one ``[N, 5]`` tensor per image of
normalized ``(cx, cy, w, h, class_id)``.

All random draws come from a CPU :class:`torch.Generator` seeded by
``(seed, epoch, batch_index, rank)``, so a run resumed at the same batch
replays the same augmentation on any device, including MPS where device
generators are limited. With ``pool_batches > 0`` the Mosaic pool also
contains images from earlier batches; that adds diversity but the pool is
empty right after a resume, so the first batches are not bitwise identical.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence

import torch
import torch.nn.functional as F

PAD_VALUE = 114.0 / 255.0
MIN_BOX_PIXELS = 2.0
MOSAIC_MIN_VISIBLE_FRACTION = 0.20
_GRAY_WEIGHTS = (0.299, 0.587, 0.114)


def _pack_targets(targets: Sequence[torch.Tensor], device: torch.device) -> torch.Tensor:
    """Concatenate per-image targets into ``[M, 6]`` rows of ``(image, cx, cy, w, h, cls)``."""

    rows = []
    for image_index, image_targets in enumerate(targets):
        if image_targets.numel():
            image_targets = image_targets.to(device=device, dtype=torch.float32)
            index = image_targets.new_full((image_targets.shape[0], 1), float(image_index))
            rows.append(torch.cat((index, image_targets[:, :5]), dim=1))
    if not rows:
        return torch.empty(0, 6, device=device)
    return torch.cat(rows)


def _unpack_targets(packed: torch.Tensor, batch_size: int) -> list[torch.Tensor]:
    if not packed.numel():
        return [packed.new_empty(0, 5) for _ in range(batch_size)]
    image_index = packed[:, 0].long()
    order = torch.argsort(image_index, stable=True)
    packed = packed[order]
    counts = torch.bincount(image_index[order], minlength=batch_size).tolist()
    return [part[:, 1:] for part in torch.split(packed, counts)]


def _clip_boxes(
    top_left: torch.Tensor,
    bottom_right: torch.Tensor,
    width: float,
    height: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    limits = top_left.new_tensor((width, height))
    top_left = torch.maximum(top_left, torch.zeros_like(top_left))
    bottom_right = torch.minimum(bottom_right, limits.expand_as(bottom_right))
    sizes = bottom_right - top_left
    keep = (sizes[:, 0] >= MIN_BOX_PIXELS) & (sizes[:, 1] >= MIN_BOX_PIXELS)
    return top_left, bottom_right, keep


def _grayscale(images: torch.Tensor) -> torch.Tensor:
    weights = images.new_tensor(_GRAY_WEIGHTS).view(1, 3, 1, 1)
    return (images * weights).sum(dim=1, keepdim=True)


def _blend(images: torch.Tensor, reference: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
    """PIL ``ImageEnhance`` semantics: ``reference + factor * (image - reference)``."""

    factor = factor.view(-1, 1, 1, 1)
    return (reference + factor * (images - reference)).clamp_(0.0, 1.0)


def _gaussian_kernels(sigmas: torch.Tensor, radius: int) -> torch.Tensor:
    offsets = torch.arange(-radius, radius + 1, dtype=sigmas.dtype, device=sigmas.device)
    kernels = torch.exp(-(offsets[None, :] ** 2) / (2.0 * sigmas[:, None] ** 2))
    return kernels / kernels.sum(dim=1, keepdim=True)


class GPUDetectionAugmenter:
    """Apply the detector augmentation recipe to a whole batch on its device.

    Feed it the letterboxed, un-augmented batch produced by a COCO/YOLO dataset
    built with ``output_uint8=True`` and no CPU augmentation. It returns the
    normalized ``[-1, 1]`` float batch the detector expects plus per-image
    targets on the same device.
    """

    def __init__(
        self,
        image_size: int,
        *,
        mode: str | None,
        seed: int,
        mosaic_probability: float,
        mixup_probability: float,
        random_erasing_probability: float,
        total_epochs: int,
        close_mosaic_epochs: int,
        mosaic_tiles: int = 4,
        mosaic_canvas_size: int = 0,
        pool_batches: int = 0,
        mosaic_chunk_size: int = 16,
        rank: int = 0,
    ):
        if mode not in {None, "light", "strong"}:
            raise ValueError("augmentation must be light, strong, or None")
        probabilities = (mosaic_probability, mixup_probability, random_erasing_probability)
        if any(not 0.0 <= value <= 1.0 for value in probabilities):
            raise ValueError("augmentation probabilities must be in [0, 1]")
        if total_epochs < 0 or close_mosaic_epochs < 0:
            raise ValueError("augmentation epoch counts must be non-negative")
        grid = math.isqrt(mosaic_tiles)
        if grid < 2 or grid * grid != mosaic_tiles:
            raise ValueError("mosaic_tiles must be a perfect square of at least 4")
        canvas_size = int(mosaic_canvas_size or image_size)
        if canvas_size < image_size:
            raise ValueError("mosaic_canvas_size must be at least image_size")
        if canvas_size % grid:
            raise ValueError("mosaic_canvas_size must be divisible by the Mosaic grid")
        if pool_batches < 0:
            raise ValueError("pool_batches must be non-negative")
        if mosaic_chunk_size < 1:
            raise ValueError("mosaic_chunk_size must be positive")
        self.image_size = int(image_size)
        self.mode = mode
        self.seed = int(seed)
        self.rank = int(rank)
        self.mosaic_probability = float(mosaic_probability)
        self.mixup_probability = float(mixup_probability)
        self.random_erasing_probability = float(random_erasing_probability)
        self.total_epochs = int(total_epochs)
        self.close_mosaic_epochs = int(close_mosaic_epochs)
        self.mosaic_tiles = int(mosaic_tiles)
        self.mosaic_grid = grid
        self.mosaic_canvas_size = canvas_size
        self.tile_size = canvas_size // grid
        self.pool_batches = int(pool_batches)
        self.mosaic_chunk_size = int(mosaic_chunk_size)
        self.epoch = 0
        self._pool: deque[tuple[torch.Tensor, list[torch.Tensor]]] = deque(
            maxlen=max(self.pool_batches, 1)
        )

    # ------------------------------------------------------------------ state
    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def reset_pool(self) -> None:
        self._pool.clear()

    def mosaic_enabled(self) -> bool:
        if self.mosaic_probability <= 0.0:
            return False
        if not self.total_epochs or not self.close_mosaic_epochs:
            return True
        return self.epoch < max(self.total_epochs - self.close_mosaic_epochs, 0)

    def generator(self, batch_index: int) -> torch.Generator:
        key = (self.seed, self.epoch, int(batch_index), self.rank)
        mixed = 0
        for value in key:
            mixed = (mixed * 1_000_003 + value + 0x9E3779B9) % (2**63 - 1)
        return torch.Generator().manual_seed(mixed)

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _uniform(generator: torch.Generator, size: int, low: float, high: float) -> torch.Tensor:
        return torch.rand(size, generator=generator) * (high - low) + low

    @staticmethod
    def to_unit_float(pixel_values: torch.Tensor) -> torch.Tensor:
        """Accept ``uint8`` [0, 255] or already-normalized [-1, 1] float batches."""

        if pixel_values.dtype == torch.uint8:
            return pixel_values.float().div_(255.0)
        return (pixel_values.float() * 0.5 + 0.5).clamp_(0.0, 1.0)

    # ---------------------------------------------------------------- Mosaic
    def _mosaic(
        self,
        images: torch.Tensor,
        packed: torch.Tensor,
        pool_images: torch.Tensor,
        pool_packed: torch.Tensor,
        selected: torch.Tensor,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Replace ``selected`` batch entries by Mosaic canvases cropped to image size."""

        device = images.device
        count = int(selected.numel())
        grid, tiles, tile = self.mosaic_grid, self.mosaic_tiles, self.tile_size
        canvas_size, size = self.mosaic_canvas_size, self.image_size
        pool_size = pool_images.shape[0]

        # Tile 0 is the sample itself, as in the CPU augmenter. The other tiles are
        # drawn without replacement (and never the sample again) whenever the pool
        # is large enough, so a canvas only repeats an image when it must.
        selected_cpu = selected.cpu()
        if pool_size - 1 >= tiles - 1:
            scores = torch.rand(count, pool_size, generator=generator)
            scores[torch.arange(count), selected_cpu] = 2.0
            others = torch.argsort(scores, dim=1)[:, : tiles - 1]
        else:
            others = torch.randint(pool_size, (count, tiles - 1), generator=generator)
        sources = torch.cat((selected_cpu[:, None], others), dim=1)
        span = canvas_size - size
        lefts = torch.randint(span + 1, (count,), generator=generator)
        tops = torch.randint(span + 1, (count,), generator=generator)

        rows = torch.arange(size)
        for start in range(0, count, self.mosaic_chunk_size):
            stop = min(start + self.mosaic_chunk_size, count)
            chunk_sources = sources[start:stop].to(device)
            chunk = stop - start
            tile_images = pool_images[chunk_sources.flatten()]
            if tile != size:
                # "area" anti-aliases the downscale and runs on CUDA, MPS and CPU alike.
                tile_images = F.interpolate(
                    tile_images,
                    size=(tile, tile),
                    mode="area" if tile < size else "bilinear",
                )
            canvas = (
                tile_images.view(chunk, grid, grid, 3, tile, tile)
                .permute(0, 3, 1, 4, 2, 5)
                .reshape(chunk, 3, canvas_size, canvas_size)
            )
            if span:
                row_index = (tops[start:stop, None] + rows[None, :]).to(device)
                col_index = (lefts[start:stop, None] + rows[None, :]).to(device)
                batch_index = torch.arange(chunk, device=device)
                canvas = canvas[
                    batch_index[:, None, None],
                    :,
                    row_index[:, :, None],
                    col_index[:, None, :],
                ].permute(0, 3, 1, 2)
            images[selected[start:stop].to(device)] = canvas

        # Targets: gather every source's rows, place them in the canvas, then crop.
        is_selected = torch.zeros(images.shape[0], dtype=torch.bool, device=device)
        is_selected[selected.to(device)] = True
        remaining = packed[~is_selected[packed[:, 0].long()]] if packed.numel() else packed
        if not pool_packed.numel():
            return images, remaining
        pool_index = pool_packed[:, 0].long()
        order = torch.argsort(pool_index, stable=True)
        pool_packed = pool_packed[order]
        counts = torch.bincount(pool_index[order], minlength=pool_size)
        offsets = torch.cumsum(counts, 0) - counts

        flat_sources = sources.flatten().to(device)
        lengths = counts[flat_sources]
        total = int(lengths.sum())
        if not total:
            return images, remaining
        pair = torch.repeat_interleave(torch.arange(flat_sources.numel(), device=device), lengths)
        within = torch.arange(total, device=device) - torch.repeat_interleave(
            torch.cumsum(lengths, 0) - lengths, lengths
        )
        gathered = pool_packed[offsets[flat_sources][pair] + within]
        sample = torch.div(pair, tiles, rounding_mode="floor")
        tile_slot = pair % tiles
        col = (tile_slot % grid).float()
        row = torch.div(tile_slot, grid, rounding_mode="floor").float()

        centers = torch.stack(
            ((gathered[:, 1] + col) / grid, (gathered[:, 2] + row) / grid), dim=1
        ) * canvas_size
        sizes = gathered[:, 3:5] / grid * canvas_size
        offset = torch.stack((lefts, tops), dim=1).to(device=device, dtype=centers.dtype)[sample]
        top_left = centers - sizes / 2 - offset
        bottom_right = centers + sizes / 2 - offset
        original_area = (sizes[:, 0] * sizes[:, 1]).clamp_min(1e-6)
        top_left, bottom_right, keep = _clip_boxes(top_left, bottom_right, size, size)
        visible = (bottom_right - top_left).clamp_min(0)
        keep &= visible[:, 0] * visible[:, 1] / original_area >= MOSAIC_MIN_VISIBLE_FRACTION
        new_rows = torch.cat(
            (
                selected.to(device)[sample].unsqueeze(1).float(),
                (top_left + bottom_right) / 2 / size,
                (bottom_right - top_left) / size,
                gathered[:, 5:6],
            ),
            dim=1,
        )[keep]
        return images, torch.cat((remaining, new_rows))

    # ------------------------------------------------------- geometric/color
    def _flip(self, images, packed, generator):
        flip = torch.rand(images.shape[0], generator=generator) < 0.5
        if flip.any():
            flip_device = flip.to(images.device)
            images[flip_device] = images[flip_device].flip(-1)
            if packed.numel():
                rows = flip_device[packed[:, 0].long()]
                packed[rows, 1] = 1.0 - packed[rows, 1]
        return images, packed

    def _color(self, images, generator):
        batch = images.shape[0]
        low, high = (0.65, 1.35) if self.mode == "strong" else (0.8, 1.2)
        brightness = self._uniform(generator, batch, low, high).to(images.device)
        contrast = self._uniform(generator, batch, low, high).to(images.device)
        saturation = self._uniform(generator, batch, low, high).to(images.device)
        images = _blend(images, torch.zeros_like(images[:, :1]), brightness)
        mean = _grayscale(images).mean(dim=(2, 3), keepdim=True)
        images = _blend(images, mean, contrast)
        images = _blend(images, _grayscale(images), saturation)
        return images

    def _scale_translate(self, images, packed, generator):
        batch, size = images.shape[0], self.image_size
        device = images.device
        scales = self._uniform(generator, batch, 0.75, 1.25)
        resized = torch.clamp(torch.round(size * scales), min=1)
        effective = resized / size
        # Same paste rule as the CPU augmenter, drawn independently for x and y.
        gap = (resized - size).abs()
        draws = torch.floor(torch.rand(batch, 2, generator=generator) * (gap[:, None] + 1))
        sign = torch.where(resized >= size, -1.0, 1.0)[:, None]
        shift_xy = draws * sign
        paste, paste_y = shift_xy[:, 0], shift_xy[:, 1]

        # Output pixel x maps to input pixel (x - paste) / scale (align_corners=False).
        theta = torch.zeros(batch, 2, 3)
        theta[:, 0, 0] = 1.0 / effective
        theta[:, 1, 1] = 1.0 / effective
        theta[:, 0, 2] = (size - 1 - 2 * paste) / (effective * size) + 1.0 / size - 1.0
        theta[:, 1, 2] = (size - 1 - 2 * paste_y) / (effective * size) + 1.0 / size - 1.0

        grid = F.affine_grid(theta.to(device), list(images.shape), align_corners=False)
        images = (
            F.grid_sample(
                images - PAD_VALUE,
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            + PAD_VALUE
        ).clamp_(0.0, 1.0)

        if packed.numel():
            sample = packed[:, 0].long()
            scale = effective.to(device)[sample].unsqueeze(1)
            shift = shift_xy.to(device)[sample]
            centers = packed[:, 1:3] * size
            sizes = packed[:, 3:5] * size
            top_left = (centers - sizes / 2) * scale + shift
            bottom_right = (centers + sizes / 2) * scale + shift
            top_left, bottom_right, keep = _clip_boxes(top_left, bottom_right, size, size)
            packed = torch.cat(
                (
                    packed[:, :1],
                    (top_left + bottom_right) / 2 / size,
                    (bottom_right - top_left) / size,
                    packed[:, 5:6],
                ),
                dim=1,
            )[keep]
        return images, packed

    def _strong_extras(self, images, generator):
        batch = images.shape[0]
        gray = (torch.rand(batch, generator=generator) < 0.10).to(images.device)
        if gray.any():
            images[gray] = _grayscale(images[gray]).expand(-1, 3, -1, -1)
        blur = torch.rand(batch, generator=generator) < 0.10
        sigmas = self._uniform(generator, batch, 0.1, 1.2)
        if blur.any():
            index = blur.nonzero().flatten()
            radius = 4
            kernels = _gaussian_kernels(sigmas[index], radius).to(images.device)
            selected = images[index.to(images.device)]
            count, channels, height, width = selected.shape
            flat = selected.reshape(1, count * channels, height, width)
            weights = kernels.repeat_interleave(channels, dim=0)
            flat = F.pad(flat, (radius, radius, radius, radius), mode="replicate")
            flat = F.conv2d(flat, weights.view(-1, 1, 1, 2 * radius + 1), groups=count * channels)
            flat = F.conv2d(flat, weights.view(-1, 1, 2 * radius + 1, 1), groups=count * channels)
            images[index.to(images.device)] = flat.view(count, channels, height, width)
        return images

    def _mixup(self, images, packed, raw_images, raw_packed, generator):
        batch = images.shape[0]
        apply = torch.rand(batch, generator=generator) < self.mixup_probability
        donors = torch.randint(raw_images.shape[0], (batch,), generator=generator)
        lam = self._uniform(generator, batch, 0.35, 0.65)
        if not apply.any():
            return images, packed
        index = apply.nonzero().flatten()
        device = images.device
        weight = lam[index].to(device).view(-1, 1, 1, 1)
        target_index = index.to(device)
        donor_index = donors[index].to(device)
        images[target_index] = images[target_index] * (1 - weight) + raw_images[donor_index] * weight
        if raw_packed.numel():
            rows = []
            for receiver, donor in zip(index.tolist(), donors[index].tolist()):
                donor_rows = raw_packed[raw_packed[:, 0].long() == donor]
                if donor_rows.numel():
                    donor_rows = donor_rows.clone()
                    donor_rows[:, 0] = float(receiver)
                    rows.append(donor_rows)
            if rows:
                packed = torch.cat([packed, *rows])
        return images, packed

    def _erase(self, images, generator):
        batch, size = images.shape[0], self.image_size
        apply = torch.rand(batch, generator=generator) < self.random_erasing_probability
        areas = size**2 * self._uniform(generator, batch, 0.02, 0.12)
        aspects = self._uniform(generator, batch, 0.4, 2.5)
        widths = torch.clamp(torch.round(torch.sqrt(areas * aspects)), 1, size)
        heights = torch.clamp(torch.round(torch.sqrt(areas / aspects)), 1, size)
        lefts = torch.floor(torch.rand(batch, generator=generator) * (size - widths + 1))
        tops = torch.floor(torch.rand(batch, generator=generator) * (size - heights + 1))
        fills = torch.randint(80, 161, (batch, 3), generator=generator).float() / 255.0
        if not apply.any():
            return images
        index = apply.nonzero().flatten()
        device = images.device
        coords = torch.arange(size, device=device, dtype=torch.float32)
        left, top = lefts[index].to(device), tops[index].to(device)
        right, bottom = left + widths[index].to(device), top + heights[index].to(device)
        # PIL rectangles include their end coordinate.
        cols = (coords[None, :] >= left[:, None]) & (coords[None, :] <= right[:, None])
        rows = (coords[None, :] >= top[:, None]) & (coords[None, :] <= bottom[:, None])
        mask = (rows[:, :, None] & cols[:, None, :]).unsqueeze(1)
        selected = index.to(device)
        fill = fills[index].to(device).view(-1, 3, 1, 1)
        images[selected] = torch.where(mask, fill, images[selected])
        return images

    # ------------------------------------------------------------------- API
    @torch.no_grad()
    def __call__(
        self,
        pixel_values: torch.Tensor,
        targets: Sequence[torch.Tensor],
        *,
        batch_index: int,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if pixel_values.ndim != 4 or pixel_values.shape[1] != 3:
            raise ValueError("GPU augmentation expects an image batch [B, 3, H, W]")
        if tuple(pixel_values.shape[-2:]) != (self.image_size, self.image_size):
            raise ValueError("GPU augmentation expects letterboxed image_size inputs")
        device = pixel_values.device
        generator = self.generator(batch_index)
        raw_images = self.to_unit_float(pixel_values)
        raw_packed = _pack_targets(targets, device)
        batch = raw_images.shape[0]
        images = raw_images.clone()
        packed = raw_packed.clone()

        if self.mosaic_enabled():
            selected = (
                torch.rand(batch, generator=generator) < self.mosaic_probability
            ).nonzero().flatten()
            if selected.numel():
                pool_images, pool_packed = raw_images, raw_packed
                if self.pool_batches and self._pool:
                    pool_images, pool_packed = self._with_pool(raw_images, raw_packed)
                images, packed = self._mosaic(
                    images, packed, pool_images, pool_packed, selected, generator
                )
            if self.pool_batches:
                self._pool.append((raw_images.detach(), _unpack_targets(raw_packed, batch)))

        if self.mode is not None:
            images, packed = self._flip(images, packed, generator)
            images = self._color(images, generator)
            if self.mode == "strong":
                images, packed = self._scale_translate(images, packed, generator)
                images = self._strong_extras(images, generator)
        if self.mixup_probability:
            images, packed = self._mixup(images, packed, raw_images, raw_packed, generator)
        if self.random_erasing_probability:
            images = self._erase(images, generator)
        pixel_values = images.sub_(0.5).div_(0.5)
        return pixel_values, _unpack_targets(packed, batch)

    def _with_pool(self, images, packed):
        """Current batch first (so sample i is still pool index i), then earlier batches."""

        all_images = [images]
        all_packed = [packed]
        base = images.shape[0]
        for pool_images, pool_targets in self._pool:
            if pool_images.shape[1:] != images.shape[1:]:
                continue
            shifted = _pack_targets(pool_targets, images.device)
            if shifted.numel():
                shifted[:, 0] += base
            all_images.append(pool_images)
            all_packed.append(shifted)
            base += pool_images.shape[0]
        return torch.cat(all_images), torch.cat(all_packed)


__all__ = ["GPUDetectionAugmenter"]
