"""NVIDIA Transformer Engine NVFP4 training for native dense/TR-HASH projections.

Master parameters remain floating and retain their names and identity. TE receives
live differentiable views, including expert-bank slices, for its quantized GEMMs.
No NVIDIA libraries are imported until NVFP4 is explicitly prepared on CUDA.
"""

from __future__ import annotations

import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_ACTIVE: ContextVar[object | None] = ContextVar("complexity_nvfp4", default=None)
_ALIGNMENT = 128


@dataclass(frozen=True)
class NVFP4Coverage:
    linear_modules: int
    routed_expert_projections: int
    compute_capability: tuple[int, int]
    disable_rht: bool
    disable_stochastic_rounding: bool
    bf16_last_blocks: int = 0
    bf16_linear_modules: int = 0


_LAYER_INDEX = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def _env_flag(name: str) -> bool | None:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return None
    return value.strip().lower() not in {"0", "false", "off", "no"}


class NVFP4Runtime:
    """Device-local, runtime-only TE operators; their master weights live upstream.

    NVFP4 block scales are recomputed from each tensor; no delayed scaling history
    is checkpointed. Not registering the disposable TE kernels avoids introducing
    duplicate parameters or opaque TE extra-state into native safetensors exports.
    """

    def __init__(self, te: Any, recipe: Any, device: torch.device):
        self.te = te
        self.recipe = recipe
        self.device = device
        self._kernels: dict[tuple, nn.Module] = {}
        # None: quantize weights on every call (safe default for any caller).
        # True/False: first / later micro-batch of one optimizer update; TE then
        # quantizes each weight once per update and reuses it (is_first_microbatch).
        self.first_microbatch: bool | None = None
        self.cache_weights = os.environ.get("COMPLEXITY_NVFP4_WEIGHT_CACHE", "1") != "0"
        self.bf16_operands = not getattr(recipe, "disable_rht", True)

    def mark_microbatch(self, first: bool | None) -> None:
        self.first_microbatch = first if self.cache_weights else None

    @contextmanager
    def autocast(self):
        if _ACTIVE.get() is self:
            yield
            return
        token = _ACTIVE.set(self)
        try:
            with torch.cuda.device(self.device), torch.autocast("cuda", dtype=torch.bfloat16):
                with self.te.autocast(enabled=True, recipe=self.recipe):
                    yield
        finally:
            _ACTIVE.reset(token)

    def linear(self, name, inputs, weight, bias=None, *, training=True):
        if inputs.device != self.device or weight.device != self.device:
            raise RuntimeError(
                "NVFP4 parameters and inputs must remain on the configured CUDA device"
            )
        if inputs.shape[-1] != weight.shape[1]:
            raise ValueError("NVFP4 linear input and weight dimensions do not match")
        in_features, out_features = weight.shape[1], weight.shape[0]
        padded_in = (in_features + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT
        padded_out = (out_features + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT
        key = (name, padded_in, padded_out, bias is not None)
        kernel = self._kernels.get(key)
        if kernel is None:
            kernel = self.te.Linear(
                padded_in,
                padded_out,
                bias=bias is not None,
                device=self.device,
                params_dtype=weight.dtype,
                init_method=lambda tensor: None,
            )
            # TE's autograd operation accepts tensors (its own split-parameter
            # path also passes concatenated, non-leaf tensors). Remove dummy
            # Parameters before binding the live upstream differentiable views.
            del kernel._parameters["weight"]
            if "bias" in kernel._parameters:
                del kernel._parameters["bias"]
            self._kernels[key] = kernel
        kernel.train(training)
        flat = inputs.reshape(-1, in_features)
        if self.bf16_operands and flat.dtype != torch.bfloat16:
            # TE's RHT quantizer only accepts BF16 activations; the GEMM runs
            # in BF16 -> FP4 under autocast anyway, so the values are unchanged.
            flat = flat.to(torch.bfloat16)
        count = flat.shape[0]
        if count == 0:
            raise ValueError("NVFP4 does not accept an empty token batch")
        padded_count = (count + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT
        if padded_count != count or padded_in != in_features:
            flat = F.pad(flat, (0, padded_in - in_features, 0, padded_count - count))
        if padded_in != in_features or padded_out != out_features:
            weight = F.pad(weight, (0, padded_in - in_features, 0, padded_out - out_features))
        elif not weight.is_contiguous():
            weight = weight.contiguous()
        kernel.weight = weight
        if bias is not None and padded_out != out_features:
            bias = F.pad(bias, (0, padded_out - out_features))
        kernel.bias = bias
        # Weights only change at optimizer steps: within one update TE may reuse
        # the quantized copy made on the first micro-batch. Never cache outside
        # training or when the caller did not declare micro-batch boundaries.
        first = self.first_microbatch if training else None
        try:
            with self.autocast():
                output = kernel(flat, is_first_microbatch=first)
            if padded_count == count and padded_out == out_features:
                return output.reshape(*inputs.shape[:-1], out_features)
            return output[:count, :out_features].reshape(*inputs.shape[:-1], out_features)
        finally:
            # Autograd owns tensors saved for backward. Do not retain a finished
            # computation graph through the reusable inference kernel object.
            kernel.weight = None
            kernel.bias = None


class NVFP4Linear(nn.Module):
    """Linear projection with native master parameters and real NVFP4 GEMMs."""

    uses_nvfp4 = True

    def __init__(self, original: nn.Linear, runtime: NVFP4Runtime, name: str):
        super().__init__()
        self.in_features = original.in_features
        self.out_features = original.out_features
        self.weight = original.weight
        self.bias = original.bias
        self.runtime = runtime
        self.name = name
        self.train(original.training)

    def forward(self, inputs):
        return self.runtime.linear(
            self.name,
            inputs,
            self.weight,
            self.bias,
            training=self.training,
        )


def _nvidia_backend(device):
    if device.type != "cuda" or not torch.cuda.is_available() or torch.version.hip:
        raise RuntimeError(
            "NVFP4 training requires an NVIDIA CUDA GPU; select fp32/bf16 explicitly for CPU, MPS or ROCm"
        )
    with torch.cuda.device(device):
        capability = torch.cuda.get_device_capability(device)
        if capability < (10, 0):
            raise RuntimeError("NVFP4 requires a Blackwell-class GPU (compute capability >= 10.0)")
        try:
            import transformer_engine.pytorch as te
            from transformer_engine.common.recipe import NVFP4BlockScaling
            from transformer_engine.pytorch.quantization import is_nvfp4_available
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "Install the NVIDIA backend with: bash scripts/install_nvfp4.sh "
                '(builds Transformer Engine against this torch with cuDNN >= 9.12; '
                'plain pip install "complexity-framework[nvfp4]" may fail to build)'
            ) from exc
        available, reason = is_nvfp4_available(return_reason=True)
        if not available:
            raise RuntimeError(f"Transformer Engine cannot execute NVFP4: {reason}")
        # NVIDIA's full NVFP4 training recipe is on by default everywhere:
        # random Hadamard transform (RHT) on the wgrad operands and stochastic
        # rounding of the gradients. COMPLEXITY_NVFP4_RHT=0 / _SR=0 opt out;
        # the forward/backward + accuracy probe has the last word.
        rtx = capability >= (12, 0)
        force_rht = _env_flag("COMPLEXITY_NVFP4_RHT")
        force_sr = _env_flag("COMPLEXITY_NVFP4_SR")
        disable_rht = False if force_rht is None else not force_rht
        disable_sr = False if force_sr is None else not force_sr
        if rtx and not disable_rht:
            # TE 2.21's fused RHT+cast kernel is SM100-only; its fallback on
            # SM12.x asserts "Columnwise RHT requires an RHT matrix". The
            # unfused path (Hadamard transform, then quantize) runs there.
            os.environ.setdefault("NVTE_NVFP4_DISABLE_RHT_CAST_FUSION", "1")
        recipe = NVFP4BlockScaling(disable_rht=disable_rht, disable_stochastic_rounding=disable_sr)
    return te, recipe, capability, rtx


def _probe_backend(te, recipe, device):
    """Exercise forward AND backward before changing the user's model."""
    try:
        with torch.cuda.device(device), torch.random.fork_rng(devices=[device.index]):
            layer = te.Linear(128, 128, bias=False, device=device, params_dtype=torch.float32)
            # Feed the dtype the runtime feeds: BF16 activations when RHT is on.
            input_dtype = torch.float32 if getattr(recipe, "disable_rht", True) else torch.bfloat16
            inputs = torch.randn(128, 128, device=device, dtype=input_dtype, requires_grad=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with te.autocast(enabled=True, recipe=recipe):
                    outputs = layer(inputs)
            outputs.float().square().mean().backward()
            torch.cuda.synchronize(device)
            for tensor in (outputs, inputs.grad, layer.weight.grad):
                if tensor is None or not torch.isfinite(tensor).all():
                    raise RuntimeError("NVFP4 probe produced missing or nonfinite gradients")
            # Finite is not enough: a broken kernel can return finite garbage.
            # FP4 is coarse, so only demand the right direction vs fp32 math.
            ref_inputs = inputs.detach().float().clone().requires_grad_()
            ref_weight = layer.weight.detach().clone().requires_grad_()
            ref_outputs = ref_inputs @ ref_weight.t()
            ref_outputs.square().mean().backward()
            for name, got, want in (
                ("output", outputs.float(), ref_outputs),
                ("dgrad", inputs.grad.float(), ref_inputs.grad),
                ("wgrad", layer.weight.grad.float(), ref_weight.grad),
            ):
                cosine = F.cosine_similarity(got.flatten(), want.flatten(), dim=0)
                if not cosine > 0.9:
                    raise RuntimeError(
                        f"NVFP4 probe {name} disagrees with fp32 (cosine={float(cosine):.3f})"
                    )
    except Exception as exc:
        raise RuntimeError(
            "NVFP4 CUDA forward/backward startup probe failed; check the RTX 50 "
            "Transformer Engine/CUDA build. No precision fallback was applied."
        ) from exc


def prepare_nvfp4(
    model: nn.Module, device: torch.device | str, *, bf16_last_blocks: int = 0
) -> NVFP4Coverage:
    """Prepare a model before optimizer/DDP construction. Fail before mutation.

    Dense projections and all native TR-HASH expert tensors participate. Norms,
    embeddings, attention softmax, loss and optimizer state keep their prescribed
    floating precision. FSDP/compiled wrappers must not already be installed.

    ``bf16_last_blocks`` keeps the projections of the last N ``layers.<i>``
    blocks in BF16: NVIDIA's NVFP4 recipe reports divergence when every linear
    layer is FP4 and finds the final blocks the most sensitive.
    """
    if bf16_last_blocks < 0:
        raise ValueError("bf16_last_blocks must be non-negative")
    device = torch.device(device)
    if device.type == "cuda" and device.index is None and torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    existing = getattr(model, "_nvfp4_coverage", None)
    if existing is not None:
        if model._nvfp4_runtime.device != device:
            raise ValueError("model was prepared for a different CUDA device")
        return existing
    te, recipe, capability, rtx = _nvidia_backend(device)
    if hasattr(model, "_orig_mod") or hasattr(model, "module"):
        raise ValueError("prepare NVFP4 before compile or distributed wrapping")
    if any(getattr(m, "is_lora_adapter", False) for m in model.modules()):
        raise ValueError("NVFP4 full-parameter training must be prepared before LoRA adapters")
    from complexity.tr_hash.engine import TRHashEngine

    linears = [
        (name, module) for name, module in model.named_modules() if type(module) is nn.Linear
    ]
    if isinstance(model, nn.Linear):
        raise ValueError("wrap a standalone Linear in a parent module before preparing NVFP4")
    engines = [
        (name, module) for name, module in model.named_modules() if isinstance(module, TRHashEngine)
    ]
    if not linears and not engines:
        raise ValueError("model has no supported NVFP4 linear or TR-HASH expert projections")
    kept_bf16 = 0
    if bf16_last_blocks:
        indices = {
            int(match.group(1))
            for name, _ in model.named_modules()
            if (match := _LAYER_INDEX.search(name)) is not None
        }
        if not indices:
            raise ValueError("bf16_last_blocks needs a model with layers.<index> blocks")
        first_bf16 = max(indices) + 1 - bf16_last_blocks

        def in_fp4(name: str) -> bool:
            match = _LAYER_INDEX.search(name)
            return match is None or int(match.group(1)) < first_bf16

        kept_bf16 = sum(1 for name, _ in linears if not in_fp4(name))
        linears = [(name, module) for name, module in linears if in_fp4(name)]
        engines = [(name, module) for name, module in engines if in_fp4(name)]
        if not linears and not engines:
            raise ValueError("bf16_last_blocks leaves no projection in NVFP4")
    _probe_backend(te, recipe, device)
    runtime = NVFP4Runtime(te, recipe, device)
    for name, module in linears:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, NVFP4Linear(module, runtime, name))
    for name, engine in engines:
        engine._nvfp4_runtime = runtime
        engine._nvfp4_name = name
    coverage = NVFP4Coverage(
        len(linears),
        sum(e.config.num_experts * 3 for _, e in engines),
        capability,
        bool(getattr(recipe, "disable_rht", rtx)),
        bool(getattr(recipe, "disable_stochastic_rounding", rtx)),
        bf16_last_blocks,
        kept_bf16,
    )
    model._nvfp4_runtime = runtime
    model._nvfp4_coverage = coverage
    return coverage


def nvfp4_mark_microbatch(model, first: bool | None) -> None:
    """Declare micro-batch boundaries so TE quantizes weights once per update.

    Call with True before the first micro-batch of an update, False for the
    following ones, and None after the optimizer step. No-op without NVFP4.
    """
    base = model.module if hasattr(model, "module") else model
    runtime = getattr(base, "_nvfp4_runtime", None)
    if runtime is not None:
        runtime.mark_microbatch(first)


def nvfp4_autocast(model):
    """Use a prepared model's recipe; distributed wrappers expose .module."""
    base = model.module if hasattr(model, "module") else model
    runtime = getattr(base, "_nvfp4_runtime", None)
    if runtime is None:
        raise RuntimeError("NVFP4 autocast requires prepare_nvfp4(model, device) first")
    return runtime.autocast()


def main():
    """Run the actual NVIDIA forward/backward capability check on the host."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None and torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    te, recipe, capability, rtx = _nvidia_backend(device)
    _probe_backend(te, recipe, device)
    print(
        json.dumps(
            {
                "device": str(device),
                "gpu": torch.cuda.get_device_name(device),
                "compute_capability": capability,
                "disable_rht": bool(getattr(recipe, "disable_rht", rtx)),
                "disable_stochastic_rounding": bool(
                    getattr(recipe, "disable_stochastic_rounding", rtx)
                ),
                "nvfp4_forward_backward": "passed",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
