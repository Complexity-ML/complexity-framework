"""Detection losses used by the quality-aware TR-Hash head."""

from __future__ import annotations

import torch
import torch.nn.functional as F


class _QualityFocalLossFunction(torch.autograd.Function):
    """Recompute QFL intermediates in backward instead of retaining them.

    Dense detection at 640 px with hundreds of classes otherwise keeps several
    full ``[batch, cells, classes]`` tensors alive for every detector branch.
    Saving only the inputs cuts the activation peak without changing the loss.
    """

    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor,
        beta: float,
    ) -> torch.Tensor:
        broadcast_weights = torch.broadcast_to(weights, targets.shape)
        probabilities = logits.sigmoid()
        modulation = (targets - probabilities).abs().pow(beta)
        loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        normalizer = (broadcast_weights * (targets > 0)).sum().clamp_min(1)
        result = (loss * modulation * broadcast_weights).sum() / normalizer
        ctx.save_for_backward(logits, targets, weights, normalizer)
        ctx.beta = beta
        return result

    @staticmethod
    def backward(ctx, output_gradient: torch.Tensor):
        logits, targets, weights, normalizer = ctx.saved_tensors
        beta = ctx.beta
        broadcast_weights = torch.broadcast_to(weights, targets.shape)
        logits_gradient = torch.empty_like(logits)
        class_chunk_size = 32
        for class_start in range(0, logits.shape[-1], class_chunk_size):
            class_end = min(class_start + class_chunk_size, logits.shape[-1])
            class_slice = slice(class_start, class_end)
            chunk_logits = logits[..., class_slice]
            chunk_targets = targets[..., class_slice]
            chunk_weights = broadcast_weights[..., class_slice]
            probabilities = chunk_logits.sigmoid()
            delta = probabilities - chunk_targets
            absolute_delta = delta.abs()
            modulation = absolute_delta.pow(beta)
            if beta == 0.0:
                modulation_gradient = torch.zeros_like(delta)
            else:
                modulation_gradient = (
                    beta
                    * absolute_delta.pow(beta - 1.0)
                    * delta.sign()
                    * probabilities
                    * (1.0 - probabilities)
                )
            binary_cross_entropy = F.binary_cross_entropy_with_logits(
                chunk_logits,
                chunk_targets,
                reduction="none",
            )
            chunk_gradient = (
                (delta * modulation + binary_cross_entropy * modulation_gradient)
                * chunk_weights
                / normalizer
            )
            logits_gradient[..., class_slice].copy_(chunk_gradient)
        logits_gradient.mul_(output_gradient.to(logits_gradient.dtype))
        return logits_gradient, None, None, None


class _LeveledQualityFocalLossFunction(torch.autograd.Function):
    """QFL over all cells plus the same loss restricted to each pyramid level.

    One dense pass gives both the main loss (normalized over every cell) and
    the per-level auxiliary losses (each normalized over its own cells), so the
    ``[batch, cells, classes]`` work is not repeated once per level.
    """

    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor,
        beta: float,
        level_sizes: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        broadcast_weights = torch.broadcast_to(weights, targets.shape)
        probabilities = logits.sigmoid()
        modulation = (targets - probabilities).abs().pow(beta)
        loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        weighted = loss * modulation * broadcast_weights
        positives = broadcast_weights * (targets > 0)
        normalizer = positives.sum().clamp_min(1)
        total = weighted.sum() / normalizer
        level_losses = []
        level_normalizers = []
        for level_weighted, level_positives in zip(
            weighted.split(level_sizes, dim=1), positives.split(level_sizes, dim=1)
        ):
            level_normalizer = level_positives.sum().clamp_min(1)
            level_normalizers.append(level_normalizer)
            level_losses.append(level_weighted.sum() / level_normalizer)
        level_normalizers = torch.stack(level_normalizers)
        ctx.save_for_backward(logits, targets, weights, normalizer, level_normalizers)
        ctx.beta = beta
        ctx.level_sizes = level_sizes
        return total, torch.stack(level_losses)

    @staticmethod
    def backward(ctx, total_gradient: torch.Tensor, level_gradients: torch.Tensor):
        logits, targets, weights, normalizer, level_normalizers = ctx.saved_tensors
        # d(total)/d(cell) = 1 / N and d(level k)/d(cell in k) = 1 / N_k:
        # one per-cell factor carries both upstream gradients.
        per_level = total_gradient / normalizer + level_gradients / level_normalizers
        cell_scale = torch.repeat_interleave(
            per_level,
            torch.tensor(ctx.level_sizes, device=per_level.device),
            output_size=sum(ctx.level_sizes),
        )
        gradient = _qfl_elementwise_gradient(
            logits, targets, weights, ctx.beta, cell_scale[None, :, None]
        )
        return gradient, None, None, None, None


def _qfl_elementwise_gradient(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    beta: float,
    scale: torch.Tensor,
) -> torch.Tensor:
    """d(sum(loss * modulation * weights * scale))/d(logits), chunked over classes."""

    broadcast_weights = torch.broadcast_to(weights, targets.shape)
    logits_gradient = torch.empty_like(logits)
    class_chunk_size = 32
    for class_start in range(0, logits.shape[-1], class_chunk_size):
        class_slice = slice(class_start, min(class_start + class_chunk_size, logits.shape[-1]))
        chunk_logits = logits[..., class_slice]
        chunk_targets = targets[..., class_slice]
        probabilities = chunk_logits.sigmoid()
        delta = probabilities - chunk_targets
        absolute_delta = delta.abs()
        modulation = absolute_delta.pow(beta)
        if beta == 0.0:
            modulation_gradient = torch.zeros_like(delta)
        else:
            modulation_gradient = (
                beta
                * absolute_delta.pow(beta - 1.0)
                * delta.sign()
                * probabilities
                * (1.0 - probabilities)
            )
        binary_cross_entropy = F.binary_cross_entropy_with_logits(
            chunk_logits, chunk_targets, reduction="none"
        )
        chunk_gradient = (
            (delta * modulation + binary_cross_entropy * modulation_gradient)
            * broadcast_weights[..., class_slice]
            * scale
        )
        logits_gradient[..., class_slice].copy_(chunk_gradient)
    return logits_gradient


def quality_focal_loss_with_levels(
    logits: torch.Tensor,
    targets: torch.Tensor,
    level_sizes: tuple[int, ...] | list[int],
    *,
    beta: float = 2.0,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quality Focal Loss over all cells and per level (cells along dim 1).

    Returns ``(total, level_losses)``; ``total`` equals ``quality_focal_loss``
    on the whole tensor and ``level_losses[k]`` equals it on level ``k`` only.
    """

    if weights is None:
        weights = logits.new_ones(())
    if sum(level_sizes) != logits.shape[1]:
        raise ValueError("level_sizes must add up to the number of cells (dim 1)")
    return _LeveledQualityFocalLossFunction.apply(
        logits, targets, weights, beta, tuple(int(size) for size in level_sizes)
    )


def quality_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    beta: float = 2.0,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Quality Focal Loss for joint class-presence and localization quality."""

    if weights is None:
        weights = logits.new_ones(())
    return _QualityFocalLossFunction.apply(logits, targets, weights, beta)


def distribution_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    reg_max: int,
) -> torch.Tensor:
    """Interpolate cross-entropy between adjacent LTRB distance bins.

    Returns one scalar loss per positive prediction so assignment-quality
    weights can be applied by the caller.
    """

    targets = targets.clamp(0, reg_max - 1e-3)
    lower = targets.floor().long()
    upper = (lower + 1).clamp_max(reg_max)
    upper_weight = targets - lower.to(targets.dtype)
    lower_weight = 1.0 - upper_weight
    flat_logits = logits.reshape(-1, reg_max + 1)
    lower_loss = F.cross_entropy(flat_logits, lower.reshape(-1), reduction="none")
    upper_loss = F.cross_entropy(flat_logits, upper.reshape(-1), reduction="none")
    interpolated = lower_loss * lower_weight.reshape(-1) + upper_loss * upper_weight.reshape(-1)
    return interpolated.reshape(-1, 4).mean(-1)
