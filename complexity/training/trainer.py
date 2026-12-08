"""
Integrated Trainer for framework-complexity.

Combines FSDP, mixed precision, gradient accumulation, checkpointing,
and learning rate scheduling into a single training loop.
"""

import logging
import math
import time
import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader

from ..parallel.data_parallel import (
    PrecisionMode,
    ShardingMode,
    get_rank,
    get_world_size,
    init_distributed,
    is_main_process,
    simple_ddp,
    wrap_model_fsdp,
)
from ..utils.checkpointing import CheckpointManager, TrainingState
from ..utils.security import AuditLogger
from .config import TrainingConfig
from .metrics import MetricsTracker
from .scheduler import get_lr_scheduler, resolve_scheduler_name

warnings.filterwarnings("ignore", message=".*epoch parameter in.*scheduler.step.*")

logger = logging.getLogger(__name__)


def _accumulation_batches(dataloader, accumulation_steps):
    """Look ahead within an update so an unsized loader's final batch syncs.

    Never consume a batch from the next update before yielding a boundary:
    checkpoint callbacks must see the data cursor at that exact boundary.
    """
    iterator = iter(dataloader)
    while True:
        try:
            batch = next(iterator)
        except StopIteration:
            return
        count = 1
        while count < accumulation_steps:
            try:
                next_batch = next(iterator)
            except StopIteration:
                yield batch, count, True
                return
            yield batch, count, False
            batch = next_batch
            count += 1
        yield batch, count, True


def _format_moe_routing_summary(model_cfg: Any) -> str:
    """Return the effective deterministic routing weights shown at startup."""
    top_k = int(getattr(model_cfg, "top_k", 1))
    if top_k <= 1:
        return "1  (per-layer routing always on; route weight 1)"

    configured_primary_weight = getattr(model_cfg, "top_k_primary_weight", None)
    primary_weight = (
        1.0 / top_k if configured_primary_weight is None else float(configured_primary_weight)
    )
    secondary_weight = (1.0 - primary_weight) / (top_k - 1)
    return (
        f"{top_k}  (per-layer routing always on; primary weight "
        f"{primary_weight:g}; secondary weight {secondary_weight:g})"
    )


class Trainer:
    """
    Integrated trainer for framework-complexity models.

    Usage:
        trainer = Trainer(model=model, config=config, train_dataloader=loader)
        trainer.train()
    """

    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig,
        train_dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        compute_loss: Optional[Callable] = None,
        callbacks: Optional[List[Callable]] = None,
        device: Optional[Union[str, torch.device]] = None,
    ):
        self.config = config
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.callbacks = callbacks or []

        # Initialize distributed
        self.distributed = init_distributed()
        self.rank = get_rank()
        self.world_size = get_world_size()
        self.is_main = is_main_process()

        # An explicit device never silently falls back. Omitting it retains
        # the historical CUDA-when-available / CPU selection.
        if device is not None:
            self.device = torch.device(device)
            if self.device.type == "mps":
                if self.device.index is not None:
                    raise ValueError("MPS device must be specified as 'mps'")
                if not torch.backends.mps.is_available():
                    raise RuntimeError(
                        "MPS was requested but is unavailable; refusing CPU fallback"
                    )
                if config.precision != "fp32":
                    raise ValueError("Explicit MPS Trainer currently requires precision='fp32'")
                if self.distributed:
                    raise ValueError("Explicit MPS training supports a single process only")
            elif self.device.type == "cuda":
                if not torch.cuda.is_available():
                    raise RuntimeError(
                        "CUDA was requested but is unavailable; refusing CPU fallback"
                    )
                index = (
                    self.device.index
                    if self.device.index is not None
                    else self.rank % torch.cuda.device_count()
                )
                if index >= torch.cuda.device_count():
                    raise ValueError("Requested CUDA device index is unavailable")
                self.device = torch.device("cuda", index)
            elif self.device.type != "cpu":
                raise ValueError("Trainer device must be cpu, mps or cuda")
        elif torch.cuda.is_available():
            self.device = torch.device(f"cuda:{self.rank % torch.cuda.device_count()}")
        else:
            self.device = torch.device("cpu")

        if config.precision == "nvfp4":
            if config.use_fsdp and self.distributed:
                raise ValueError("NVFP4 currently supports single GPU or replicated DDP; set use_fsdp=False")
            from .nvfp4 import prepare_nvfp4

            # Move first, then bind device-local TE runtimes. Parameter identity
            # is preserved, including when an optimizer was supplied by the caller.
            if self.device.type != "cuda":
                prepare_nvfp4(model, self.device)  # precise unsupported-device error
            model = model.to(self.device)
            coverage = prepare_nvfp4(
                model, self.device, bf16_last_blocks=config.nvfp4_bf16_last_blocks
            )
            logger.info("NVFP4 Transformer Engine: %s", coverage)

        # Wrap model with FSDP if enabled
        if config.use_fsdp and self.distributed:
            precision = (
                PrecisionMode.BF16
                if config.precision == "bf16"
                else (PrecisionMode.FP16 if config.precision == "fp16" else PrecisionMode.FP32)
            )
            sharding = ShardingMode(config.sharding_mode)
            gc_enabled = getattr(model, "_gradient_checkpointing", False)
            self.model = wrap_model_fsdp(
                model,
                sharding_mode=sharding,
                precision=precision,
                gradient_checkpointing=gc_enabled,
            )
        elif self.distributed:
            model = model.to(self.device)
            self.model = simple_ddp(
                model,
                device_id=self.device.index if self.device.type == "cuda" else None,
            )
        else:
            self.model = model.to(self.device)

        # LR auto-scaling REMOVED: the sqrt(batch) heuristic silently
        # multiplied the user's --lr by up to 3× on multi-GPU, causing
        # instability on MoE models. The user now controls the actual LR.
        if self.is_main:
            effective_batch = (
                config.batch_size * self.world_size * config.gradient_accumulation_steps
            )
            logger.info("=" * 70)
            logger.info("TRAINING CONFIG")
            logger.info("=" * 70)
            logger.info(f"  optimizer       : {config.optimizer_type}")
            logger.info(
                f"  learning_rate   : {config.learning_rate:.2e}  (NO auto-scaling — value is used as-is)"
            )
            if config.optimizer_type in ("muon", "muon_tr"):
                logger.info(f"  muon_lr         : {config.muon_lr:.2e}")
            if config.optimizer_type in ("muon_tr", "adam_tr") or (
                config.optimizer_type == "adamw" and config.expert_lr_pack
            ):
                logger.info(
                    f"  expert_lr_scale : ×{config.expert_lr_scale}  "
                    f"(effective expert LR: {config.learning_rate * config.expert_lr_scale:.2e})"
                )
            logger.info(f"  weight_decay    : {config.weight_decay}")
            logger.info(
                f"  warmup_steps    : {config.warmup_steps}   max_steps: {config.max_steps}"
            )
            logger.info(
                f"  scheduler       : {config.lr_scheduler}   min_lr_ratio: {config.min_lr_ratio}"
            )
            logger.info(f"  precision       : {config.precision}    grad_clip: {config.grad_clip}")
            logger.info(
                f"  batch (per rank): {config.batch_size}    grad_accum: {config.gradient_accumulation_steps}"
            )
            logger.info(
                f"  world_size      : {self.world_size}    effective_batch: {effective_batch}"
            )
            distributed_mode = (
                "fsdp" if config.use_fsdp else ("ddp" if self.distributed else "single")
            )
            logger.info(
                f"  distributed     : {distributed_mode}    sharding: {config.sharding_mode}"
            )
            logger.info(
                f"  save_steps      : {config.save_steps}   save_total_limit: {config.save_total_limit}"
            )
            logger.info(f"  checkpoint_dir  : {config.checkpoint_dir}")
            model_cfg = getattr(self.model, "config", None) or getattr(
                getattr(self.model, "module", None), "config", None
            )
            if model_cfg is not None and getattr(model_cfg, "num_experts", 1) > 1:
                logger.info(f"  MoE top_k       : {_format_moe_routing_summary(model_cfg)}")
            logger.info("=" * 70)

        # Optimizer
        if optimizer is None:
            self.optimizer = self._create_optimizer()
        else:
            self.optimizer = optimizer

        # Scheduler
        num_training_steps = config.max_steps
        if scheduler is None:
            self.scheduler = get_lr_scheduler(
                self.optimizer,
                config,
                num_training_steps,
                model=model,
            )
            resolved = resolve_scheduler_name(config, model)
            if config.lr_scheduler == "auto":
                logger.info(f"Auto scheduler: {resolved}")
        else:
            self.scheduler = scheduler

        # Loss function
        self.compute_loss = compute_loss or self._default_loss

        # Checkpointing
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=config.checkpoint_dir,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            max_checkpoints=config.save_total_limit,
        )
        if config.init_checkpoint:
            self.checkpoint_manager.load_weights_only(config.init_checkpoint)

        # Metrics
        self.metrics = MetricsTracker(config.log_dir)

        # Audit logging
        self.audit = AuditLogger(log_path=str(Path(config.log_dir) / "audit.log"))

        # Training state
        self.state = TrainingState()
        self.global_step = 0
        self.epoch = 0

        # Param-update assertion (catches silent zero-grad bugs from forward-only
        # custom kernels). At step 0 we snapshot a few canary params, then check
        # at step 1 that they actually changed. Cheap (one max() call per param).
        # Triggered by: any learnable param in the model that didn't move after
        # one optimizer step. Disable with config.skip_param_update_check = True.
        self._init_snapshot: Dict[str, torch.Tensor] = {}
        self._update_check_done = False

        # Mixed precision scaler (FP16 only, BF16 doesn't need it)
        self.scaler = None
        if config.precision == "fp16":
            self.scaler = torch.cuda.amp.GradScaler()

        if self.is_main:
            self.audit.log_training_start(config.to_dict())
            logger.info(f"Trainer initialized on {self.world_size} devices")

    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create optimizer based on config."""
        config = self.config

        if config.zero1 and config.optimizer_type not in ("adamw", "adamw_mup"):
            raise ValueError("zero1 supports the adamw and adamw_mup optimizers")

        if config.optimizer_type == "muon":
            from .muon import MuonWithAdamW, split_params_for_muon

            muon_groups, adam_groups = split_params_for_muon(self.model)
            optimizer = MuonWithAdamW(
                muon_params=muon_groups,
                adam_params=adam_groups,
                lr=config.muon_lr,
                adam_lr=config.learning_rate,
                weight_decay=config.weight_decay,
            )
            if self.is_main:
                muon_p = sum(p.numel() for g in muon_groups for p in g["params"])
                adam_p = sum(p.numel() for g in adam_groups for p in g["params"])
                logger.info(
                    f"Muon optimizer: {muon_p / 1e6:.0f}M orthogonalized, {adam_p / 1e6:.0f}M AdamW"
                )
            return optimizer

        if config.optimizer_type == "muon_tr":
            from .muon_tr import MuonTRWithAdamW, split_params_for_muon_tr

            num_experts = getattr(getattr(self.model, "config", None), "num_experts", 4)
            muon_groups, adam_groups = split_params_for_muon_tr(self.model, num_experts=num_experts)
            optimizer = MuonTRWithAdamW(
                muon_params=muon_groups,
                adam_params=adam_groups,
                lr=config.muon_lr,
                adam_lr=config.learning_rate,
                weight_decay=config.weight_decay,
                expert_lr_scale=config.expert_lr_scale,
                expert_weight_decay=config.expert_weight_decay,
                num_experts=num_experts,
            )
            if self.is_main:
                expert_p = sum(
                    p.numel()
                    for g in muon_groups
                    for p in g["params"]
                    if g.get("param_type") == "expert"
                )
                shared_p = sum(
                    p.numel()
                    for g in muon_groups
                    for p in g["params"]
                    if g.get("param_type") == "shared"
                )
                dense_p = sum(
                    p.numel()
                    for g in muon_groups
                    for p in g["params"]
                    if g.get("param_type") == "dense"
                )
                adam_p = sum(p.numel() for g in adam_groups for p in g["params"])
                logger.info(
                    f"MuonTR optimizer: {expert_p / 1e6:.0f}M expert, {shared_p / 1e6:.0f}M shared, "
                    f"{dense_p / 1e6:.0f}M dense (NS), {adam_p / 1e6:.0f}M AdamW"
                )
                logger.info(
                    f"  expert_lr_scale={config.expert_lr_scale}, "
                    f"expert_wd={config.expert_weight_decay}, adaptive_ns={config.adaptive_ns}"
                )
            return optimizer

        if config.optimizer_type == "adam_tr":
            from .adam_tr import AdamTR, adamtr_param_groups

            num_experts = getattr(getattr(self.model, "config", None), "num_experts", 4)
            param_groups = adamtr_param_groups(
                self.model,
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
                expert_lr_scale=config.expert_lr_scale,
                expert_weight_decay=config.expert_weight_decay,
            )
            optimizer = AdamTR(
                param_groups,
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
                expert_lr_scale=config.expert_lr_scale,
                expert_weight_decay=config.expert_weight_decay,
                num_experts=num_experts,
                spectral_conditioning=True,
            )
            if self.is_main:
                total_p = sum(p.numel() for g in param_groups for p in g["params"])
                logger.info(
                    f"AdamTR optimizer: {total_p / 1e6:.0f}M params, "
                    f"expert_lr_scale={config.expert_lr_scale}, spectral_conditioning=True"
                )
            return optimizer

        # Split params: decay vs no-decay, and optionally muP scaling
        embed_params = []
        hidden_params = []
        no_decay_params = []
        expert_params = []

        base_width = getattr(config, "mup_base_width", 256)
        model_width = getattr(self.model, "config", None)
        model_width = getattr(model_width, "hidden_size", base_width) if model_width else base_width
        width_ratio = model_width / base_width

        # Plain "adamw" can also get an expert LR pack (like muon_tr/adam_tr):
        # MoE expert params are singled out via the same name/shape heuristic
        # and get their own {lr, weight_decay} group instead of sharing the
        # dense hidden group's settings. Opt-in only (expert_lr_pack) — it
        # changes the optimizer's param-group count, which breaks resume for
        # a run that already checkpointed under the old (unpacked) grouping.
        num_experts = getattr(getattr(self.model, "config", None), "num_experts", 4)
        classify_experts = config.optimizer_type == "adamw" and config.expert_lr_pack
        if classify_experts:
            from .adam_tr import _classify_param

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "bias" in name or "norm" in name or ".mu" in name:
                no_decay_params.append(param)
            elif "embed" in name or "lm_head" in name:
                embed_params.append(param)
            elif classify_experts and _classify_param(name, param, num_experts) == "expert":
                expert_params.append(param)
            else:
                hidden_params.append(param)

        if config.optimizer_type == "adamw_mup":
            # muP: scale LR by 1/width_ratio for hidden layers,
            # keep base LR for embeddings. Ref: Yang et al. 2022
            param_groups = [
                {
                    "params": embed_params,
                    "lr": config.learning_rate,
                    "weight_decay": config.weight_decay,
                },
                {
                    "params": hidden_params,
                    "lr": config.learning_rate / width_ratio,
                    "weight_decay": config.weight_decay,
                },
                {
                    "params": no_decay_params,
                    "lr": config.learning_rate / width_ratio,
                    "weight_decay": 0.0,
                },
            ]
            if self.is_main:
                logger.info(
                    f"muP AdamW: base_width={base_width}, model_width={model_width}, "
                    f"embed_lr={config.learning_rate:.2e}, hidden_lr={config.learning_rate / width_ratio:.2e}"
                )
        else:
            # Standard AdamW
            param_groups = [
                {"params": embed_params + hidden_params, "weight_decay": config.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ]
            if expert_params:
                expert_lr = config.learning_rate * config.expert_lr_scale
                param_groups.append(
                    {
                        "params": expert_params,
                        "lr": expert_lr,
                        "weight_decay": config.expert_weight_decay,
                    }
                )
                if self.is_main:
                    logger.info(
                        f"AdamW expert LR pack: {sum(p.numel() for p in expert_params) / 1e6:.1f}M expert "
                        f"params @ lr={expert_lr:.2e} (×{config.expert_lr_scale}), "
                        f"wd={config.expert_weight_decay}"
                    )

        adamw_defaults = dict(lr=config.learning_rate, betas=(0.9, 0.95), foreach=False)
        if config.zero1:
            if not self.distributed or config.use_fsdp:
                raise ValueError("zero1 requires multi-process DDP (FSDP already shards state)")
            from torch.distributed.optim import ZeroRedundancyOptimizer

            groups = [group for group in param_groups if group["params"]]
            if self.is_main:
                logger.info("ZeRO-1: AdamW state sharded across %d ranks", self.world_size)
            return ZeroRedundancyOptimizer(
                groups, optimizer_class=torch.optim.AdamW, **adamw_defaults
            )
        return torch.optim.AdamW(param_groups, **adamw_defaults)

    def _default_loss(self, model: nn.Module, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Score pre-shifted labels, or derive next-token labels from inputs."""
        input_ids = batch["input_ids"].to(self.device)
        labels = batch.get("labels", input_ids[:, 1:]).to(self.device)

        outputs = model(input_ids)
        if isinstance(outputs, dict):
            outputs = outputs["logits"]
            if outputs is None:
                raise ValueError(
                    "Default LM loss requires logits. Call the model with "
                    "return_logits=True or provide a custom compute_loss that "
                    "uses last_hidden_state."
                )

        if outputs.dim() == 3:
            if labels.shape[:-1] != outputs.shape[:-2] or labels.size(-1) not in {
                outputs.size(-2),
                outputs.size(-2) - 1,
            }:
                raise ValueError("LM labels must be pre-shifted with sequence length S or S-1")
            shift_logits = outputs[:, : labels.size(-1), :].contiguous()
            shift_labels = labels.contiguous()
        else:
            shift_logits = outputs
            shift_labels = labels

        return nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )

    def train(self) -> Dict[str, Any]:
        """Main training loop."""
        self.model.train()

        if self.config.resume_from:
            resume_path = None if self.config.resume_from == "auto" else self.config.resume_from
            state = self.checkpoint_manager.load(resume_path)
            if state is not None:
                self.state = state
                self.global_step = self.state.step
                self.epoch = self.state.epoch
            elif resume_path is not None:
                raise FileNotFoundError(f"--resume checkpoint not found: {resume_path}")
            if self.is_main:
                logger.info(f"Resumed from step {self.global_step}")
            for callback in self.callbacks:
                on_resume = getattr(callback, "on_resume", None)
                if on_resume is not None:
                    on_resume(self.global_step)

            # PyTorch footgun: scheduler.load_state_dict() restores base_lrs from
            # the checkpoint, silently overriding the --lr passed on the CLI.
            # If the caller changed learning_rate for the resume (e.g. lowering
            # after divergence), we must re-apply it to the optimizer and to the
            # scheduler's base_lrs so the cosine/WSD decay recomputes correctly.
            new_lr = self.config.learning_rate
            current_base_lr = self._scheduler_base_lr()
            if current_base_lr is not None and abs(new_lr - current_base_lr) > 1e-12:
                if self.is_main:
                    logger.warning(
                        f"Overriding loaded scheduler base_lr {current_base_lr:.2e} → "
                        f"{new_lr:.2e} (from --lr). This is the intended behavior when "
                        f"resuming with a different LR."
                    )
                for group in self.optimizer.param_groups:
                    group["initial_lr"] = new_lr
                    group["lr"] = new_lr
                self._scheduler_set_base_lr(new_lr)

            self._resync_wsd_schedule_bounds()

        accumulation_steps = self.config.gradient_accumulation_steps

        try:
            while self.global_step < self.config.max_steps:
                self.epoch += 1
                had_batches = False
                update_loss = None

                for batch, microbatch_count, should_sync in _accumulation_batches(
                    self.train_dataloader, accumulation_steps
                ):
                    had_batches = True
                    if microbatch_count == 1:
                        step_start = time.time()
                        update_loss = None

                    if self.config.precision == "nvfp4":
                        from .nvfp4 import nvfp4_mark_microbatch

                        nvfp4_mark_microbatch(self.model, microbatch_count == 1)
                    with self._gradient_sync_context(should_sync=should_sync):
                        loss = self._training_step(batch)
                    detached_loss = loss.detach()
                    update_loss = (
                        detached_loss if update_loss is None else update_loss + detached_loss
                    )

                    if should_sync:
                        # Backward divides by the configured accumulation size.
                        # A short final group must instead average its actual size.
                        if microbatch_count != accumulation_steps:
                            factor = accumulation_steps / microbatch_count
                            for param in self.model.parameters():
                                if param.grad is not None:
                                    param.grad.mul_(factor)
                        self._update_expert_token_counts(batch)
                        self._optimizer_step()
                        if self.config.precision == "nvfp4":
                            from .nvfp4 import nvfp4_mark_microbatch

                            # Weights changed: nothing may reuse the cached quantization.
                            nvfp4_mark_microbatch(self.model, None)
                        self.global_step += 1

                        step_time = time.time() - step_start
                        self.metrics.log_step_time(step_time)
                        loss_value = float((update_loss / microbatch_count).item())
                        lr = self.scheduler.get_last_lr()[0]
                        self.metrics.update(
                            {
                                "loss": loss_value,
                                "ppl": math.exp(min(loss_value, 20)),
                                "lr": lr,
                            },
                            step=self.global_step,
                        )

                        if (
                            self.eval_dataloader
                            and self.config.eval_steps > 0
                            and self.global_step % self.config.eval_steps == 0
                        ):
                            eval_loss = self.evaluate()
                            self.metrics.update({"eval_loss": eval_loss}, step=self.global_step)
                            if self.is_main:
                                logger.info(f"Step {self.global_step} - Eval Loss: {eval_loss:.4f}")

                        if self.global_step % self.config.save_steps == 0:
                            self._save_checkpoint()

                        for callback in self.callbacks:
                            callback(self, self.global_step, loss_value)

                        if getattr(self, "stop_requested", False):
                            raise KeyboardInterrupt

                        if self.global_step >= self.config.max_steps:
                            break

                if not had_batches:
                    raise RuntimeError(
                        "Training dataloader yielded no batches; cannot advance updates"
                    )
                if self.config.max_epochs and self.epoch >= self.config.max_epochs:
                    break

        except KeyboardInterrupt:
            logger.info("Training interrupted by user")
            self._save_checkpoint(tag="interrupted")
        else:
            # Only reached when the loop above exits normally (max_steps
            # reached), not via the except branch — an interrupted run used
            # to fall through to here too, doubling the checkpoint write
            # (both "interrupted_N" and "final_N" at the same step, ~2x the
            # disk) and mislabeling a killed run as having finished.
            self._save_checkpoint(tag="final")

        summary = self.metrics.get_summary()
        if self.is_main:
            self.audit.log_training_end(summary)
            self.metrics.save()

        return summary

    def _autocast_context(self):
        """Return the appropriate autocast context for this trainer/device."""
        if self.config.precision == "nvfp4":
            from .nvfp4 import nvfp4_autocast
            return nvfp4_autocast(self.model)
        if self.config.precision in ["fp16", "bf16"]:
            dtype = torch.float16 if self.config.precision == "fp16" else torch.bfloat16
            if self.device.type == "cuda":
                return torch.autocast(device_type="cuda", dtype=dtype)
            if self.device.type == "cpu" and dtype == torch.bfloat16:
                return torch.autocast(device_type="cpu", dtype=dtype)
        return nullcontext()

    def _gradient_sync_context(self, *, should_sync: bool):
        """Skip distributed gradient all-reduce on accumulation micro-batches."""

        if not should_sync and hasattr(self.model, "no_sync"):
            return self.model.no_sync()
        return nullcontext()

    def _compute_batch_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute loss under the configured autocast policy."""
        with self._autocast_context():
            return self.compute_loss(self.model, batch)

    def _training_step(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Forward + backward pass under autocast."""
        loss = self._compute_batch_loss(batch)
        scaled_loss = loss / self.config.gradient_accumulation_steps
        if self.scaler:
            self.scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        return loss

    def _update_expert_token_counts(self, batch):
        """Update per-expert token counts for MuonTR/AdamTR optimizers."""
        if not hasattr(self.optimizer, "update_token_counts"):
            return
        input_ids = batch.get("input_ids")
        if input_ids is None:
            return
        num_experts = getattr(getattr(self.model, "config", None), "num_experts", 1)
        if num_experts <= 1:
            return
        # Find the token_to_expert mapping from the model
        token_to_expert = None
        for module in self.model.modules():
            if hasattr(module, "token_to_expert"):
                token_to_expert = module.token_to_expert
                break
        if token_to_expert is None:
            return
        flat_ids = input_ids.view(-1).clamp(0, len(token_to_expert) - 1)
        expert_ids = token_to_expert[flat_ids]
        counts = torch.bincount(expert_ids, minlength=num_experts)
        self.optimizer.update_token_counts(counts)

    def _snapshot_canary_params(self):
        """Snapshot a small set of canary parameters before the first step.

        We pick at most one param from each class (embed, expert, shared,
        attention) so the assertion check is O(few) tensors,
        not O(num_params). Norms are intentionally skipped — they init to
        1.0 and the AdamW weight-decay update (1 - lr*wd)*1.0 rounds back
        to 1.0 in bf16, producing false-positive 'no update' warnings.

        This is the diagnostic that catches silent zero-grad bugs from
        forward-only custom kernels (per Whatsonyourmind on Muon#65).
        """
        if self._init_snapshot:
            return  # already snapshotted

        seen_classes = set()

        def classify(name: str) -> str:
            if "embed" in name or "lm_head" in name:
                return "embed"
            if "gate_proj_w" in name or "up_proj_w" in name or "down_proj_w" in name:
                return "expert"
            if "shared_" in name:
                return "shared"
            if "self_attn" in name and "norm" not in name:
                return "attention"
            if "norm" in name or "ln_" in name:
                return "norm_skipped"  # explicitly skipped
            return "dense"

        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            cls = classify(name)
            # Skip norms — bf16 rounding makes the update invisible
            if cls == "norm_skipped":
                continue
            if cls in seen_classes:
                continue
            seen_classes.add(cls)
            self._init_snapshot[name] = p.detach().clone()

    def _check_params_updated(self):
        """Verify that all snapshotted canary params actually moved after step.

        Logs both the param delta (W_t - W_init) AND the grad norm at the
        time of the check. A param can have a non-zero delta from weight
        decay alone even if grad is zero — so we report both to disambiguate
        real gradient flow from weight-decay drift.

        Per Whatsonyourmind on KellerJordan/Muon#65.
        """
        if not self._init_snapshot or self._update_check_done:
            return

        results = []  # list of (name, delta, grad_norm)
        params_dict = dict(self.model.named_parameters())
        for name, p_init in self._init_snapshot.items():
            p_now = params_dict.get(name)
            if p_now is None:
                continue
            try:
                p_now_local = p_now.to_local() if hasattr(p_now, "to_local") else p_now
                p_init_local = p_init.to_local() if hasattr(p_init, "to_local") else p_init
                delta = (p_now_local.detach() - p_init_local).abs().max().item()
                # grad may have been zeroed by optimizer.zero_grad() already.
                # If so, we'll just report 0.0 for grad_norm — the delta is
                # what matters for confirming the update happened.
                grad = p_now.grad
                if grad is not None:
                    g_local = grad.to_local() if hasattr(grad, "to_local") else grad
                    grad_norm = g_local.detach().float().norm().item()
                else:
                    grad_norm = 0.0
            except Exception:
                continue
            results.append((name, delta, grad_norm))

        self._update_check_done = True

        if not self.is_main:
            return

        # Single line: multi-line prints don't survive a non-tty log the
        # same way tqdm's per-step lines were tuned to (mininterval/miniters
        # only apply to the tqdm bar, not to plain print()).
        dead_count = sum(1 for _, d, _ in results if d <= 1e-7)
        fields = " ".join(
            f"{name.replace('_orig_mod.', '').replace('module.', '')}="
            f"{'OK' if delta > 1e-7 else 'DEAD'}(delta={delta:.2e},gn={grad_norm:.2e})"
            for name, delta, grad_norm in results
        )
        status = (
            f"⚠ {dead_count}/{len(results)} did not update — likely silent zero-grad bug"
            if dead_count
            else f"✓ all {len(results)} updated"
        )
        print(f"[param-update check] post-step-1: {status} | {fields}", flush=True)

    def _optimizer_step(self):
        """Optimizer step with gradient clipping."""
        # Snapshot canary params on the first call (before any update)
        skip_check = getattr(self.config, "skip_param_update_check", False)
        if not skip_check and not self._init_snapshot:
            self._snapshot_canary_params()

        if self.scaler:
            self.scaler.unscale_(self.optimizer)

        if self.config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.grad_clip,
            )

        if self.scaler:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

        self.scheduler.step()

        # Check params BEFORE zero_grad so we can read p.grad alongside the
        # post-update delta — both signals together let us distinguish a real
        # gradient flow from a weight-decay-only drift.
        if not skip_check and not self._update_check_done:
            self._check_params_updated()

        self.optimizer.zero_grad()

    def _iter_schedulers(self):
        """Yield the scheduler and any nested sub-schedulers (SequentialLR/ChainedLR)."""
        yield self.scheduler
        for sub in getattr(self.scheduler, "_schedulers", []) or []:
            yield sub

    def _scheduler_base_lr(self):
        """Read the first base_lr across the scheduler tree (all sub-LRs should match)."""
        for sch in self._iter_schedulers():
            base = getattr(sch, "base_lrs", None)
            if base:
                return float(base[0])
        return None

    def _scheduler_set_base_lr(self, new_lr: float) -> None:
        """Rewrite every base_lr in the scheduler tree (SequentialLR/ChainedLR safe)."""
        for sch in self._iter_schedulers():
            base = getattr(sch, "base_lrs", None)
            if base is not None:
                sch.base_lrs = [new_lr for _ in base]

    def _resync_wsd_schedule_bounds(self) -> None:
        """Re-derive the WSD stable/decay milestone and cosine T_max from the
        CURRENT --max-steps after a resume.

        Same footgun as base_lr above: scheduler.load_state_dict() restores
        SequentialLR._milestones and CosineAnnealingLR.T_max exactly as they
        were computed for whatever max_steps was in effect when the checkpoint
        was written. Extending training (bigger --max-steps / --target-tokens
        on resume) without this would leave the decay phase's cosine curve
        aimed at the OLD, shorter horizon -- and CosineAnnealingLR is periodic,
        so stepping past the stale T_max makes the LR climb back toward peak
        instead of staying at the floor. Only safe to patch while global_step
        is still before the (old, just-loaded) decay start: once the cosine
        sub-scheduler has actually been stepped into, resyncing its T_max needs
        replaying its trajectory, not just overwriting attributes -- refuse
        rather than silently produce a discontinuous LR curve.
        """
        if resolve_scheduler_name(self.config) != "wsd":
            return
        schedulers = getattr(self.scheduler, "_schedulers", None)
        milestones = getattr(self.scheduler, "_milestones", None)
        if not schedulers or len(schedulers) != 3 or not milestones or len(milestones) != 2:
            return

        old_decay_start = milestones[1]
        warmup_steps = min(self.config.warmup_steps, max(self.config.max_steps - 1, 0))
        remaining = max(self.config.max_steps - warmup_steps, 1)
        decay_ratio = getattr(self.config, "wsd_decay_ratio", 0.2)
        stable_steps = int(remaining * (1 - decay_ratio))
        decay_steps = remaining - stable_steps
        new_decay_start = warmup_steps + stable_steps
        new_t_max = max(decay_steps, 1)

        if list(milestones) == [warmup_steps, new_decay_start] and schedulers[2].T_max == new_t_max:
            return  # max_steps unchanged (or resolves to the same bounds) -- no-op

        if self.global_step >= old_decay_start:
            raise RuntimeError(
                f"Cannot resync WSD schedule bounds: global_step={self.global_step} "
                f"is already at/past the loaded decay-start milestone "
                f"({old_decay_start}). Changing the schedule this late requires "
                f"manually replaying the cosine sub-scheduler's trajectory."
            )

        self.scheduler._milestones = [warmup_steps, new_decay_start]
        schedulers[2].T_max = new_t_max
        if self.is_main:
            logger.info(
                f"Resynced WSD schedule for extended max_steps={self.config.max_steps}: "
                f"decay now starts at step {new_decay_start} (was {old_decay_start}), "
                f"T_max={decay_steps}"
            )

    def _save_checkpoint(self, tag: str = "step"):
        """Save checkpoint."""
        self.state.step = self.global_step
        self.state.epoch = self.epoch
        self.state.learning_rate = self.scheduler.get_last_lr()[0]

        self.checkpoint_manager.save(
            step=self.global_step,
            training_state=self.state,
            tag=tag,
        )

    @torch.no_grad()
    def evaluate(self) -> float:
        """Run evaluation."""
        if self.eval_dataloader is None:
            return 0.0

        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in self.eval_dataloader:
            loss = self._compute_batch_loss(batch)
            total_loss += loss.item()
            num_batches += 1

        self.model.train()

        avg_loss = total_loss / max(num_batches, 1)

        if self.distributed:
            loss_tensor = torch.tensor(avg_loss, device=self.device)
            dist.all_reduce(loss_tensor)
            avg_loss = loss_tensor.item() / self.world_size

        return avg_loss
