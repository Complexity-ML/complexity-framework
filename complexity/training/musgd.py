"""MuSGD optimizer used by the current TR-HASH Vision training pipeline."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer


class MuSGD(Optimizer):
    """Hybrid Muon+SGD optimizer used by YOLO26-style long vision runs.

    Groups marked ``use_muon`` receive an orthogonalized momentum update plus
    the standard SGD update. Other groups receive SGD only. No Adam/AdamW
    state or update is used.
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        *,
        lr: float = 1e-3,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
        use_muon: bool = False,
        muon_weight: float = 0.2,
        sgd_weight: float = 1.0,
    ) -> None:
        if lr < 0 or momentum < 0 or weight_decay < 0:
            raise ValueError("MuSGD learning rate, momentum and decay must be non-negative")
        if nesterov and momentum <= 0:
            raise ValueError("Nesterov MuSGD requires positive momentum")
        if muon_weight < 0 or sgd_weight < 0:
            raise ValueError("MuSGD component weights must be non-negative")
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "nesterov": nesterov,
            "use_muon": use_muon,
        }
        super().__init__(params, defaults)
        self.muon_weight = float(muon_weight)
        self.sgd_weight = float(sgd_weight)

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None):
        """One MuSGD update, batched across parameters.

        Per parameter: Muon momentum, Newton-Schulz orthogonalization with a
        per-matrix normalization, then the SGD update, which reads the
        parameter after its Muon update. The execution is grouped: SGD/momentum updates
        use ``torch._foreach_*`` and matrices of the same shape are
        orthogonalized together with batched matmuls. A small vision model has
        hundreds of parameter tensors, and one Python iteration per tensor
        made the optimizer step launch-bound on the GPU.
        """

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            parameters = [p for p in group["params"] if p.grad is not None]
            if not parameters:
                continue
            lr = float(group["lr"])
            momentum = float(group["momentum"])
            weight_decay = float(group["weight_decay"])
            nesterov = bool(group["nesterov"])
            use_muon = bool(group["use_muon"])
            gradients = [p.grad for p in parameters]
            states = [self.state[p] for p in parameters]

            if use_muon:
                muon_buffers = _state_buffers(states, parameters, "muon_momentum")
                torch._foreach_lerp_(muon_buffers, gradients, 1.0 - momentum)
                if nesterov:
                    directions = torch._foreach_lerp(gradients, muon_buffers, momentum)
                else:
                    directions = muon_buffers
                updates = _orthogonalized_updates(directions)
                torch._foreach_add_(parameters, updates, alpha=-(lr * self.muon_weight))
                sgd_buffer_name = "sgd_momentum"
                sgd_lr = lr * self.sgd_weight
            else:
                sgd_buffer_name = "momentum_buffer"
                sgd_lr = lr

            if weight_decay:
                sgd_gradients = torch._foreach_add(gradients, parameters, alpha=weight_decay)
            else:
                sgd_gradients = gradients
            sgd_buffers = _state_buffers(states, parameters, sgd_buffer_name)
            torch._foreach_mul_(sgd_buffers, momentum)
            torch._foreach_add_(sgd_buffers, sgd_gradients)
            if nesterov:
                sgd_directions = torch._foreach_add(sgd_gradients, sgd_buffers, alpha=momentum)
            else:
                sgd_directions = sgd_buffers
            torch._foreach_add_(parameters, sgd_directions, alpha=-sgd_lr)
        return loss


def _state_buffers(
    states: list[dict[str, Any]], parameters: list[torch.Tensor], name: str
) -> list[torch.Tensor]:
    """Return each parameter's momentum buffer, creating it only once.

    ``state.setdefault(name, torch.zeros_like(p))`` would allocate and fill a
    new tensor for every parameter on every step before discarding it.
    """

    buffers = []
    for state, parameter in zip(states, parameters):
        buffer = state.get(name)
        if buffer is None:
            buffer = state[name] = torch.zeros_like(parameter)
        buffers.append(buffer)
    return buffers


def zeroth_power_newton_schulz_batched(matrices: torch.Tensor) -> torch.Tensor:
    """Approximate the orthogonal factor of each matrix of a ``[batch, rows, cols]`` stack.

    Rows must not exceed columns (callers transpose tall matrices first).
    Each matrix keeps its own Frobenius normalization.
    """

    if matrices.ndim != 3:
        raise ValueError("batched MuSGD orthogonalization expects [batch, rows, cols]")
    dtype = torch.bfloat16 if matrices.device.type == "cuda" else torch.float32
    work = matrices.to(dtype)
    work = work / work.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(5):
        # Fused forms of b*G + c*G@G and a*X + B@X: three launches per iteration.
        gram = torch.bmm(work, work.mT)
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        work = torch.baddbmm(work, poly, work, beta=a)
    return work.to(matrices.dtype)


def _orthogonalized_updates(directions: list[torch.Tensor]) -> list[torch.Tensor]:
    """Scaled Muon update for every direction, batching equal matrix shapes."""

    updates: list[torch.Tensor | None] = [None] * len(directions)
    # Bucket by orthogonalized shape and Muon scale, so each bucket is one
    # batched Newton-Schulz plus one scaling.
    buckets: dict[tuple, list[int]] = {}
    for index, direction in enumerate(directions):
        rows = direction.shape[0]
        cols = direction.numel() // rows
        scale = math.sqrt(max(1.0, direction.shape[-2] / direction.shape[-1]))
        key = (min(rows, cols), max(rows, cols), scale, direction.dtype, direction.device)
        buckets.setdefault(key, []).append(index)
    for (_, _, scale, _, _), indices in buckets.items():
        matrices = []
        for index in indices:
            direction = directions[index]
            matrix = direction.reshape(direction.shape[0], -1)
            matrices.append(matrix.mT if matrix.shape[0] > matrix.shape[1] else matrix)
        orthogonal = zeroth_power_newton_schulz_batched(torch.stack(matrices))
        if scale != 1.0:
            orthogonal.mul_(scale)
        for matrix, index in zip(orthogonal.unbind(0), indices):
            direction = directions[index]
            if direction.shape[0] > direction.numel() // direction.shape[0]:
                matrix = matrix.mT
            updates[index] = matrix.reshape(direction.shape)
    return updates  # type: ignore[return-value]


def build_musgd_parameter_groups(
    model: nn.Module,
    *,
    learning_rate: Callable[[str], tuple[float, str]],
    momentum: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Split vision-model parameters into named MuSGD and SGD groups."""

    norm_types = tuple(
        module_type
        for name, module_type in vars(nn).items()
        if isinstance(module_type, type) and "Norm" in name
    )
    grouped: dict[tuple[float, str, bool, float], list[nn.Parameter]] = {}
    for module_name, module in model.named_modules():
        for parameter_name, parameter in module.named_parameters(recurse=False):
            full_name = f"{module_name}.{parameter_name}" if module_name else parameter_name
            lr, group_name = learning_rate(full_name)
            use_muon = parameter.ndim in {2, 4}
            no_decay = (
                parameter_name == "bias"
                or isinstance(module, norm_types)
                or "logit_scale" in full_name
            )
            decay = 0.0 if no_decay else weight_decay
            grouped.setdefault((lr, group_name, use_muon, decay), []).append(parameter)

    return [
        {
            "params": parameters,
            "lr": lr,
            "momentum": momentum,
            "nesterov": True,
            "weight_decay": decay,
            "use_muon": use_muon,
            "group_name": group_name,
        }
        for (lr, group_name, use_muon, decay), parameters in grouped.items()
    ]


def named_learning_rates(optimizer: Optimizer) -> dict[str, float]:
    """Return the current LR of every logical parameter scope."""

    result: dict[str, float] = {}
    for group in optimizer.param_groups:
        name = str(group.get("group_name", "default"))
        lr = float(group["lr"])
        previous = result.setdefault(name, lr)
        if not math.isclose(previous, lr, rel_tol=1e-12, abs_tol=0.0):
            raise RuntimeError(f"inconsistent learning rates for MuSGD group {name}")
    return result
