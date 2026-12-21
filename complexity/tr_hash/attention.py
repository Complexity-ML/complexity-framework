"""Canonical TR-HASH attention and MLP construction for non-language domains.

Spatial and cross-modal identity ordering are task adaptations. This module
provides architecture behavior; it makes no vision or audio quality claim.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .composed_routing import bind_value_channels, composed_head_routes
from .config import TRHashBackend, TRHashEngineConfig, TRHashPrecision, TRHashStrategy
from .engine import TRHashEngine


def resolve_domain_widths(
    config, *, hidden="hidden_size", shared="shared_width", expert="expert_width"
) -> None:
    """Resolve omitted capacity while preserving explicit positive widths."""
    width = getattr(config, hidden)
    if getattr(config, shared) is None:
        object.__setattr__(config, shared, 2 * width)
    if getattr(config, expert) is None:
        object.__setattr__(config, expert, max(1, width // 4))
    if getattr(config, shared) <= 0 or getattr(config, expert) <= 0:
        raise ValueError("TR-HASH shared and expert widths must be positive")


def resolve_domain_heads(config, *, heads="num_attention_heads", kv="num_key_value_heads") -> None:
    if getattr(config, kv) is None:
        object.__setattr__(config, kv, 1)
    if getattr(config, heads) != 4 or getattr(config, kv) != 1:
        raise ValueError("TR-HASH requires exactly four query heads and one key/value head")


def make_domain_mlp(
    *,
    hidden_size: int,
    vocab_size: int,
    num_experts: int,
    top_k: int,
    shared_width: int,
    expert_width: int,
    layer_index: int,
    precision: TRHashPrecision | str = TRHashPrecision.BF16,
) -> TRHashEngine:
    return TRHashEngine(
        TRHashEngineConfig(
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            num_experts=num_experts,
            top_k=top_k,
            shared_width=shared_width,
            expert_width=expert_width,
            routing_strategy=TRHashStrategy.COMPOSED_MODULO,
            route_weights=(0.5, 0.5),
            shared_output_scale=1.0,
            routed_output_scale=2.0,
            layer_index=layer_index,
            precision=TRHashPrecision(precision),
            backend=TRHashBackend.AUTO,
        )
    )


class DomainSelfAttention(nn.Module):
    """Non-causal four-query/one-KV attention with identity-based head selection.

    SDPA boolean/additive masks, relative spatial biases and local windows are
    supplied by the caller. The first layer binds value-input channel quarters.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 4,
        dropout: float = 0.0,
        *,
        num_key_value_heads: int | None = None,
        layer_index: int = 0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_key_value_heads = 1 if num_key_value_heads is None else num_key_value_heads
        if num_heads != 4 or self.num_key_value_heads != 1:
            raise ValueError("TR-HASH requires exactly four query heads and one key/value head")
        if hidden_size <= 0 or hidden_size % 4:
            raise ValueError("TR-HASH hidden_size must be positive and divisible by four")
        self.layer_index = layer_index
        self.head_dim = hidden_size // 4
        self.dropout = float(dropout)
        self.qkv = nn.Linear(hidden_size, hidden_size + 2 * self.head_dim, bias=False)
        self.out = nn.Linear(hidden_size, hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

    @staticmethod
    def _normalize_qk(values: torch.Tensor, norm: nn.RMSNorm) -> torch.Tensor:
        if not torch.onnx.is_in_onnx_export():
            weight = norm.weight
            if weight is not None and weight.dtype != values.dtype:
                # Under BF16 autocast the FP32 weight would force PyTorch's
                # unfused rms_norm (and an FP32 output); the fused kernel
                # still accumulates in FP32 and gradients reach the FP32 weight.
                return F.rms_norm(values, norm.normalized_shape, weight.to(values.dtype), norm.eps)
            return norm(values)
        # Opset 17 has no aten::rms_norm. Match RMSNorm's opmath precision,
        # epsilon, learned scale and final input-dtype cast using basic ops.
        working = values.float() if values.dtype in (torch.float16, torch.bfloat16) else values
        normalized = working * torch.rsqrt(working.pow(2).mean(dim=-1, keepdim=True) + norm.eps)
        return (normalized * norm.weight).to(dtype=values.dtype)

    def forward(
        self,
        x: torch.Tensor,
        route_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, length, width = x.shape
        if route_ids is None:
            raise ValueError("TR-HASH attention requires original route_ids")
        values = bind_value_channels(x, route_ids, self.layer_index)
        if getattr(self.qkv, "uses_nvfp4", False):
            # Q/K and V read different inputs, so the prepared projection's live
            # weight slices go through its NVFP4 runtime instead of F.linear.
            runtime, name = self.qkv.runtime, self.qkv.name
            qk = runtime.linear(
                f"{name}.qk", x, self.qkv.weight[: width + self.head_dim], training=self.training
            )
            q_flat, k_flat = qk.split((width, self.head_dim), dim=-1)
            v_weight = self.qkv.weight[width + self.head_dim :]
            v_flat = runtime.linear(f"{name}.v", values, v_weight, training=self.training)
        else:
            q_weight, k_weight, v_weight = self.qkv.weight.split(
                (width, self.head_dim, self.head_dim), dim=0
            )
            q_flat, k_flat = F.linear(x, q_weight), F.linear(x, k_weight)
            v_flat = F.linear(values, v_weight)
        q = q_flat.reshape(batch, length, 4, self.head_dim).transpose(1, 2)
        k = k_flat.reshape(batch, length, 1, self.head_dim).transpose(1, 2)
        v = v_flat.reshape(batch, length, 1, self.head_dim).transpose(1, 2)
        q, k = self._normalize_qk(q, self.q_norm), self._normalize_qk(k, self.k_norm)
        y = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(4, dim=1),
            v.repeat_interleave(4, dim=1),
            attn_mask=attention_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        routes = composed_head_routes(route_ids, self.layer_index, 4)
        selection = F.one_hot(routes, num_classes=4).sum(dim=-2)
        y = y * selection.permute(0, 2, 1).unsqueeze(-1).to(y.dtype) * math.sqrt(2)
        return self.out(y.transpose(1, 2).reshape(batch, length, width))
