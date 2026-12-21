"""Exponential moving average weights for detector evaluation and export."""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn


class ModelEMA:
    """Maintain a non-trainable moving copy without altering optimizer state."""

    def __init__(self, model: nn.Module, decay: float, updates: int = 0):
        if not 0.0 < decay < 1.0:
            raise ValueError("EMA decay must be in (0, 1)")
        self.module = copy.deepcopy(model).eval()
        self.module.requires_grad_(False)
        self.decay = float(decay)
        self.updates = int(updates)
        # (model id, floating EMA tensors, their sources, other EMA tensors,
        # their sources), built on the first update. state_dict() tensors
        # alias the live parameters and buffers, so the lists stay valid.
        self._pairs: tuple | None = None

    def _decay(self) -> float:
        return self.decay * (1.0 - math.exp(-self.updates / 2_000.0))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        decay = self._decay()
        if self._pairs is None or self._pairs[0] != id(model):
            model_state = model.state_dict()
            averaged, sources, copied, copy_sources = [], [], [], []
            for name, value in self.module.state_dict().items():
                source = model_state[name].detach()
                if value.is_floating_point():
                    averaged.append(value)
                    sources.append(source)
                else:
                    copied.append(value)
                    copy_sources.append(source)
            self._pairs = (id(model), averaged, sources, copied, copy_sources)
        _, averaged, sources, copied, copy_sources = self._pairs
        # decay * ema + (1 - decay) * model for every tensor in one grouped
        # launch instead of two kernels per tensor.
        if averaged:
            torch._foreach_lerp_(averaged, sources, 1.0 - decay)
        for value, source in zip(copied, copy_sources):
            value.copy_(source)

    def load_state_dict(self, state_dict: dict[str, torch.Tensor], updates: int) -> None:
        self.module.load_state_dict(state_dict)
        self.updates = int(updates)
        self._pairs = None
