"""
Distributed Checkpointing for framework-complexity.

Handles saving and loading of model checkpoints in distributed settings:
- Sharded checkpoints for FSDP
- Full checkpoints for single GPU
- Optimizer state saving/loading
- Training state (step, epoch, etc.)

References:
- PyTorch distributed checkpointing: https://pytorch.org/docs/stable/distributed.checkpoint.html
"""

import hashlib
import json
import logging
import os
import random
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.checkpoint import (
    FileSystemReader,
    FileSystemWriter,
    load_state_dict,
    save_state_dict,
)
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
)
from torch.distributed.fsdp import (
    ShardedStateDictConfig,
    StateDictType,
)

logger = logging.getLogger(__name__)

_MLP_CONTROL_FORMAT = "complexity-runtime-mlp-controls-v1"
_MLP_CONTROL_KEY = "runtime_mlp_controls"
_MLP_CONTROL_FILE = "runtime_mlp_controls.json"


def _control_model(model: nn.Module):
    """Unwrap training wrappers without discovering arbitrary child modules."""
    while isinstance(model, (FSDP, torch.nn.parallel.DistributedDataParallel)):
        model = model.module
    if getattr(getattr(model, "config", None), "mlp_type", None) in {
        "tr_hash_engine",
        "tr_hash_moe",
    } and all(
        callable(getattr(model, name, None))
        for name in ("export_config", "validate_export_controls", "apply_export_controls")
    ):
        return model
    return None


def _json_controls(metadata: Any) -> dict:
    """Accept only the explicit JSON-safe metadata contract, never tensors."""
    if not isinstance(metadata, dict) or set(metadata) != {"format", "model_config"}:
        raise ValueError("Malformed checkpoint runtime MLP controls")
    if metadata["format"] != _MLP_CONTROL_FORMAT or not isinstance(metadata["model_config"], dict):
        raise ValueError("Unsupported checkpoint runtime MLP controls")
    try:
        normalized = json.loads(json.dumps(metadata, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("Checkpoint runtime MLP controls must be finite JSON data") from exc
    from ..config import ModelConfig

    ModelConfig.from_dict(normalized["model_config"], strict=True)
    return normalized


def _capture_controls(model: nn.Module) -> Optional[dict]:
    base = _control_model(model)
    if base is None:
        return None
    metadata = _json_controls({"format": _MLP_CONTROL_FORMAT, "model_config": base.export_config()})
    base.validate_export_controls(metadata["model_config"])
    return metadata


def _prepare_control_restore(model: nn.Module, metadata: Any):
    """Validate every control before a loader copies any model tensor."""
    if metadata is None:
        return None
    metadata = _json_controls(metadata)
    base = _control_model(model)
    if base is None:
        raise ValueError("Checkpoint runtime MLP controls require a compatible model")
    # The canonical model owns dimensional/routing compatibility and validates
    # the entire per-layer list without mutating buffers or the authored config.
    base.validate_export_controls(metadata["model_config"])
    return lambda: base.apply_export_controls(metadata["model_config"])


def _validate_saved_routes(model: nn.Module, state: dict) -> None:
    """Require each trained route table; no config-generated substitute is used."""
    from ..tr_hash.routing import build_route_table

    base = _control_model(model)
    if base is None:
        return
    for index, layer in enumerate(base.layers):
        name = f"layers.{index}.mlp.engine.route_table"
        matches = [value for key, value in state.items() if key == name or key.endswith("." + name)]
        if len(matches) != 1:
            raise ValueError(f"Checkpoint must contain exactly one trained route table: {name}")
        route = matches[0]
        engine = layer.mlp.engine
        if (
            not isinstance(route, torch.Tensor)
            or tuple(route.shape) != tuple(engine.route_table.shape)
            or route.dtype not in {torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64}
            or bool((route < 0).any())
            or bool((route >= engine.config.num_experts).any())
            or route.dtype != torch.long
            or not torch.equal(
                route.cpu(),
                build_route_table(engine.config),
            )
        ):
            raise ValueError(f"Invalid trained route table in checkpoint: {name}")


def _write_controls(metadata: Optional[dict], checkpoint_path: Path) -> None:
    path = checkpoint_path / _MLP_CONTROL_FILE
    if metadata is None:
        # A non-transactional save may replace a tag previously owned by a
        # controlled model. Do not retain metadata from those older weights.
        path.unlink(missing_ok=True)
        return
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(
            json.dumps(metadata, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_controls(checkpoint_path: Path, payload: Optional[dict] = None):
    sidecar = checkpoint_path / _MLP_CONTROL_FILE
    metadata = (
        _json_controls(payload[_MLP_CONTROL_KEY])
        if payload is not None and _MLP_CONTROL_KEY in payload
        else None
    )
    if sidecar.is_file():
        saved = _json_controls(json.loads(sidecar.read_text(encoding="utf-8")))
        if payload is not None and metadata != saved:
            raise ValueError("Checkpoint runtime MLP control metadata disagree")
        metadata = saved
    return metadata


@contextmanager
def _checkpoint_stage():
    """Propagate a rank-local filesystem failure before the next collective."""
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    if dist.is_initialized():
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, repr(error) if error else None)
        if any(errors):
            raise RuntimeError(f"Checkpoint failed on a rank: {errors}") from error
    elif error:
        raise error


def _atomic_torch_save(obj, path: Path) -> None:
    """Write via a temp file + rename so a save killed mid-write (e.g. the
    interrupt handler's SIGTERM racing a slow ``torch.save``) never leaves a
    truncated file at the final path. ``os.replace`` is atomic on POSIX as
    long as the temp file lives on the same filesystem, which it does here.
    A truncated temp file is simply orphaned, not mistaken for a real
    checkpoint by ``_is_complete_checkpoint``.
    """
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


# Tags whose checkpoints also carry an HF-style model.safetensors export.
_WEIGHT_EXPORT_TAGS = frozenset({"final", "interrupted", "best"})


class _SkipExport(Exception):
    """Internal signal: skip the optional safetensors export."""


_ZERO_OPTIMIZER_FILE = "optimizer_zero.pt"


def _is_zero_optimizer(optimizer) -> bool:
    try:
        from torch.distributed.optim import ZeroRedundancyOptimizer
    except ImportError:  # pragma: no cover - torch without distributed
        return False
    return isinstance(optimizer, ZeroRedundancyOptimizer)


def _is_dtensor(obj) -> bool:
    """Check if an object is a DTensor (without importing DTensor directly)."""
    return type(obj).__name__ == "DTensor"


def _has_dtensors(obj) -> bool:
    """Recursively check if a nested structure contains any DTensor values."""
    if _is_dtensor(obj):
        return True
    if isinstance(obj, dict):
        return any(_has_dtensors(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_has_dtensors(v) for v in obj)
    return False


def _detensor_state_dict(state_dict: dict) -> dict:
    """Recursively convert DTensor values to plain tensors.

    Uses to_local() instead of full_tensor() to avoid all_gather collectives
    that require an active NCCL backend. The checkpoint was saved via
    _save_regular (rank 0 only) with FSDP v2's full state_dict, so DTensors
    carry Replicate() placement — to_local() returns the complete tensor.
    """
    return detensor(state_dict)


def detensor(value):
    """Convert a local checkpoint tensor tree without gathering across ranks.

    The caller owns the placement contract: ``to_local`` is a full tensor only
    for replicated placement. Sharded values remain local shards. Containers
    retain their shape and ordinary tensors retain their identity.
    """
    if _is_dtensor(value):
        return value.to_local().contiguous()
    if isinstance(value, dict):
        return {key: detensor(item) for key, item in value.items()}
    if isinstance(value, list):
        return [detensor(item) for item in value]
    if isinstance(value, tuple):
        return tuple(detensor(item) for item in value)
    return value


def _rewrap_optimizer_state_as_dtensors(optimizer: torch.optim.Optimizer) -> None:
    """Convert plain tensor optimizer moments back to DTensors matching each param.

    After loading per-rank optimizer files (saved with to_local()), the moments
    are plain tensors. FSDP v2 params are DTensors, so AdamW's lerp_ fails with
    'mixed torch.Tensor and DTensor'. This converts exp_avg / exp_avg_sq back to
    DTensors with the same device_mesh and placements as the corresponding param.
    """
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        return

    for group in optimizer.param_groups:
        for p in group["params"]:
            if not isinstance(p, DTensor):
                continue
            if p not in optimizer.state:
                continue
            state = optimizer.state[p]
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sqs"):
                if key not in state:
                    continue
                val = state[key]
                if isinstance(val, DTensor):
                    continue  # already wrapped
                if not isinstance(val, torch.Tensor):
                    continue
                try:
                    device = torch.device(f"cuda:{dist.get_rank() if dist.is_initialized() else 0}")
                    state[key] = DTensor.from_local(
                        val.to(device),
                        p.device_mesh,
                        p.placements,
                        run_check=False,
                    )
                except Exception:
                    pass  # leave as plain tensor if anything goes wrong


@dataclass
class TrainingState:
    """Training state to save/restore."""

    step: int = 0
    epoch: int = 0
    best_loss: float = float("inf")
    total_tokens: int = 0
    learning_rate: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingState":
        return cls(**data)


def peek_latest_checkpoint_step(checkpoint_dir: Union[str, Path]) -> Optional[int]:
    """Read the ``step`` of the most recent complete checkpoint without
    loading any model/optimizer state -- just enough to compute a resume-time
    data-loading skip (see PretokenizedCorpusMixtureDataset's
    resume_skip_rows) before the dataset/dataloader even exist.

    Mirrors CheckpointManager._find_latest_checkpoint's tag/completeness
    rules but needs no model, since it never touches checkpoint.pt itself --
    only training_state.json, which is written after the payload lands.
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.is_dir():
        return None

    def get_step(p: Path) -> Optional[int]:
        try:
            return int(p.name.rsplit("_", 1)[-1])
        except ValueError:
            return None

    def is_complete(p: Path) -> bool:
        return (p / "checkpoint.pt").exists() or (p / ".metadata").exists()

    checkpoints = [
        path
        for path in checkpoint_dir.iterdir()
        if path.is_dir() and get_step(path) is not None and is_complete(path)
    ]
    if not checkpoints:
        return None
    checkpoints.sort(key=get_step, reverse=True)
    latest = checkpoints[0]

    state_path = latest / "training_state.json"
    if not state_path.exists():
        return get_step(latest)
    return int(json.loads(state_path.read_text())["step"])


class CheckpointManager:
    """
    Manages model checkpoints for distributed training.

    Features:
    - Save/load model weights
    - Save/load optimizer state
    - Save/load training state
    - Support for FSDP sharded checkpoints
    - Automatic checkpoint rotation

    Usage:
        manager = CheckpointManager(
            checkpoint_dir="checkpoints",
            model=model,
            optimizer=optimizer,
        )

        # Save
        manager.save(step=1000, training_state=state)

        # Load
        manager.load(checkpoint_path="checkpoints/step_1000")

        # Load latest
        manager.load_latest()
    """

    def __init__(
        self,
        checkpoint_dir: str,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        max_checkpoints: int = 3,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.max_checkpoints = max_checkpoints
        # Opt-in exact DDP continuation. Existing legacy checkpoints keep their contract.
        self.resume_contract = None
        self.defer_rotation = False

        self.is_fsdp = isinstance(model, FSDP)
        self.is_main = not dist.is_initialized() or dist.get_rank() == 0

    def save(
        self,
        step: int,
        training_state: Optional[TrainingState] = None,
        tag: str = "step",
    ) -> str:
        """
        Save a checkpoint.

        Args:
            step: Current training step
            training_state: Training state to save
            tag: Checkpoint tag (e.g., "step", "best", "final")

        Returns:
            Path to saved checkpoint
        """
        if self.resume_contract is not None:
            return self._save_transaction(step, training_state, tag)
        checkpoint_name = f"{tag}_{step}"
        checkpoint_path = self.checkpoint_dir / checkpoint_name

        if self.is_fsdp:
            self._save_fsdp(checkpoint_path)
        else:
            self._save_regular(checkpoint_path, export_weights=tag in _WEIGHT_EXPORT_TAGS)

        # Save training state (only on main process)
        if self.is_main and training_state is not None:
            state_path = checkpoint_path / "training_state.json"
            state_path.parent.mkdir(parents=True, exist_ok=True)
            with open(state_path, "w") as f:
                json.dump(training_state.to_dict(), f, indent=2)

        # Rotate old checkpoints
        self._rotate_checkpoints(tag)

        logger.info(f"Saved checkpoint: {checkpoint_path}")
        return str(checkpoint_path)

    @staticmethod
    def _digest(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _save_transaction(self, step, training_state, tag):
        """Commit all DDP rank files before making a checkpoint discoverable."""
        if self.is_fsdp or any(_is_dtensor(p) for p in self.model.parameters()):
            raise ValueError("Transactional resume currently supports DDP and single process only")
        if training_state is None:
            raise ValueError("Transactional checkpoints require training state")
        import shutil

        final = self.checkpoint_dir / f"{tag}_{step}"
        pending = self.checkpoint_dir / f".pending-{tag}_{step}.writing"
        distributed = dist.is_initialized()
        rank = dist.get_rank() if distributed else 0
        world = dist.get_world_size() if distributed else 1
        with _checkpoint_stage():
            if self.is_main:
                if final.exists():
                    raise FileExistsError(final)
                if pending.exists():
                    shutil.rmtree(pending)
                pending.mkdir()
        if distributed:
            dist.barrier()
        rng = dict(
            torch=torch.get_rng_state(),
            python=random.getstate(),
            numpy=np.random.get_state(),
            cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        )
        # Opt-in transactional checkpoints preserve the generator actually
        # used by an MPS model. Legacy checkpoint files remain unchanged.
        if any(parameter.device.type == "mps" for parameter in self.model.parameters()):
            rng["mps"] = torch.mps.get_rng_state()
        with _checkpoint_stage():
            self._save_regular(pending)
            _atomic_torch_save(rng, pending / f"rng_rank{rank}.pt")
        if distributed:
            dist.barrier()
        with _checkpoint_stage():
            if self.is_main:
                (pending / "training_state.json").write_text(json.dumps(training_state.to_dict()))
                files = {
                    p.name: dict(bytes=p.stat().st_size, sha256=self._digest(p))
                    for p in pending.iterdir()
                }
                with (pending / "complete.json").open("w") as stream:
                    json.dump(
                        dict(contract=self.resume_contract, world_size=world, files=files), stream
                    )
                    stream.flush()
                    os.fsync(stream.fileno())
                # Flush payloads before publishing the directory entry.
                for path in pending.iterdir():
                    with path.open("rb") as stream:
                        os.fsync(stream.fileno())
                pending.rename(final)
                fd = os.open(self.checkpoint_dir, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
                if not self.defer_rotation:
                    candidates = sorted(
                        (
                            p
                            for p in self.checkpoint_dir.iterdir()
                            if (p / "complete.json").is_file()
                        ),
                        key=lambda p: int(p.name.rsplit("_", 1)[1]),
                        reverse=True,
                    )
                    for old in candidates[self.max_checkpoints :]:
                        shutil.rmtree(old)
        if distributed:
            dist.barrier()
        return str(final)

    def _validate_transaction(self, path):
        marker = json.loads((path / "complete.json").read_text())
        world = dist.get_world_size() if dist.is_initialized() else 1
        if marker["contract"] != self.resume_contract or marker["world_size"] != world:
            raise ValueError("Resume contract or world size changed")
        required = {"checkpoint.pt", "training_state.json"}
        required.update(f"optimizer_rank{i}.pt" for i in range(world))
        required.update(f"rng_rank{i}.pt" for i in range(world))
        if not required.issubset(marker["files"]):
            raise ValueError("Checkpoint missing required state")
        for name, info in marker["files"].items():
            if Path(name).name != name:
                raise ValueError("Unsafe checkpoint filename")
            file = path / name
            if (
                not file.is_file()
                or file.stat().st_size != info["bytes"]
                or self._digest(file) != info["sha256"]
            ):
                raise ValueError(f"Checkpoint integrity failure: {name}")

    def _save_fsdp(self, checkpoint_path: Path):
        """Save FSDP sharded checkpoint."""
        with _checkpoint_stage():
            controls = _capture_controls(self.model)
        checkpoint_path.mkdir(parents=True, exist_ok=True)

        # Option 1: Sharded checkpoint (recommended for large models)
        with FSDP.state_dict_type(
            self.model,
            StateDictType.SHARDED_STATE_DICT,
            ShardedStateDictConfig(offload_to_cpu=True),
        ):
            state_dict = {"model": self.model.state_dict()}

            if self.optimizer is not None:
                state_dict["optimizer"] = FSDP.optim_state_dict(
                    self.model,
                    self.optimizer,
                )

            save_state_dict(
                state_dict=state_dict,
                storage_writer=FileSystemWriter(str(checkpoint_path)),
            )
        with _checkpoint_stage():
            if self.is_main:
                _write_controls(controls, checkpoint_path)

    def _replicated_optimizer(self) -> bool:
        """Plain DDP keeps identical optimizer state on every rank.

        Transactional resume keeps its per-rank contract; sharded (FSDP or
        DTensor) state is never replicated.
        """
        return (
            dist.is_initialized()
            and self.resume_contract is None
            and not _is_zero_optimizer(self.optimizer)
            and not self.is_fsdp
            and not any(_is_dtensor(p) for p in self.model.parameters())
        )

    def _save_regular(self, checkpoint_path: Path, export_weights: bool = True):
        """Save checkpoint using torch.distributed.checkpoint.state_dict API.

        Uses get_model_state_dict (full, all-gather on all ranks) and
        get_optimizer_state_dict (per-rank shards) for correct FSDP v2 handling.
        Under plain DDP only rank 0 writes the (replicated) optimizer state, and
        model.safetensors is written only when ``export_weights`` is set: the
        weights already live in checkpoint.pt.
        """
        zero = _is_zero_optimizer(self.optimizer)
        if zero and self.resume_contract is not None:
            raise ValueError("Transactional resume does not support ZeRO-1 optimizer state")
        write_optimizer = not zero and (not self._replicated_optimizer() or self.is_main)
        # Validate runtime metadata before entering tensor collectives/writes.
        # Plain replicated saves retain their existing rank-zero-only scope.
        collective = self.resume_contract is not None or any(
            _is_dtensor(p) for p in self.model.parameters()
        )
        from contextlib import nullcontext

        with _checkpoint_stage() if collective else nullcontext():
            controls = _capture_controls(self.model)
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        rank = dist.get_rank() if dist.is_initialized() else 0

        # Model weights: all ranks participate in all-gather, rank 0 saves
        try:
            from torch.distributed.checkpoint.state_dict import (
                StateDictOptions,
                get_model_state_dict,
                get_optimizer_state_dict,
            )

            model_sd = get_model_state_dict(
                self.model,
                options=StateDictOptions(full_state_dict=True, cpu_offload=True),
            )
            if self.is_main:
                save_dict = {"model": model_sd}
                if controls is not None:
                    save_dict[_MLP_CONTROL_KEY] = controls
                if self.scheduler is not None:
                    save_dict["scheduler"] = self.scheduler.state_dict()
                _atomic_torch_save(save_dict, checkpoint_path / "checkpoint.pt")
                _write_controls(controls, checkpoint_path)

                # Also save as safetensors (HF-compatible, full weights)
                try:
                    if not export_weights:
                        raise _SkipExport
                    from safetensors.torch import save_file

                    # Convert DTensors to plain tensors for safetensors
                    clean_sd = {}
                    for k, v in model_sd.items():
                        if _is_dtensor(v):
                            clean_sd[k] = v.to_local().contiguous()
                        elif isinstance(v, torch.Tensor):
                            clean_sd[k] = v.contiguous()
                    save_file(clean_sd, checkpoint_path / "model.safetensors")
                except Exception as e:
                    logger.debug(f"safetensors save skipped: {e}")

            # Optimizer: ensure all params have state initialized before saving
            if self.optimizer is not None and write_optimizer:
                for group in self.optimizer.param_groups:
                    for p in group["params"]:
                        if p not in self.optimizer.state:
                            self.optimizer.state[p]["step"] = torch.tensor(0, dtype=torch.float32)
                            self.optimizer.state[p]["exp_avg"] = torch.zeros_like(p)
                            self.optimizer.state[p]["exp_avg_sq"] = torch.zeros_like(p)
                opt_sd = get_optimizer_state_dict(
                    self.model,
                    self.optimizer,
                    options=StateDictOptions(full_state_dict=False, cpu_offload=True),
                )
                _atomic_torch_save(opt_sd, checkpoint_path / f"optimizer_rank{rank}.pt")

        except Exception as e:
            # The new torch.distributed.checkpoint.state_dict API requires
            # optimizer.state to be a flat {param: state_dict} mapping, which
            # MuonTRWithAdamW does not expose (it forwards to two underlying
            # optimizers). Fall back to per-rank legacy save which handles our
            # wrapper correctly. Logged at debug level since this is expected.
            logger.debug(f"get_model_state_dict not compatible ({e}), using legacy save")
            if self.is_main:
                model_sd = {"model": self.model.state_dict()}
                if controls is not None:
                    model_sd[_MLP_CONTROL_KEY] = controls
                if self.scheduler is not None:
                    model_sd["scheduler"] = self.scheduler.state_dict()
                _atomic_torch_save(model_sd, checkpoint_path / "checkpoint.pt")
                _write_controls(controls, checkpoint_path)

                # Also save as safetensors for HF-compatible loading
                try:
                    if not export_weights:
                        raise _SkipExport
                    from safetensors.torch import save_file

                    raw_sd = self.model.state_dict()
                    clean_sd = {}
                    for k, v in raw_sd.items():
                        if hasattr(v, "full_tensor"):
                            try:
                                v = v.full_tensor()
                            except Exception:
                                pass
                        if _is_dtensor(v):
                            v = v.to_local()
                        if isinstance(v, torch.Tensor):
                            clean_sd[k] = v.detach().cpu().contiguous()
                    save_file(clean_sd, checkpoint_path / "model.safetensors")
                except Exception as ex:
                    logger.debug(f"safetensors save skipped: {ex}")

            if self.optimizer is not None and write_optimizer:
                opt_sd = self.optimizer.state_dict()
                opt_sd_local = _detensor_state_dict(opt_sd)
                _atomic_torch_save(opt_sd_local, checkpoint_path / f"optimizer_rank{rank}.pt")

        if zero:
            # Collective: every rank sends its shard; rank 0 writes the full state.
            self.optimizer.consolidate_state_dict(to=0)
            if self.is_main:
                _atomic_torch_save(
                    self.optimizer.state_dict(), checkpoint_path / _ZERO_OPTIMIZER_FILE
                )

    def load(
        self,
        checkpoint_path: Optional[str] = None,
        load_optimizer: bool = True,
    ) -> Optional[TrainingState]:
        """
        Load a checkpoint.

        Args:
            checkpoint_path: Path to checkpoint (None = load latest)
            load_optimizer: Whether to load optimizer state

        Returns:
            Training state if available
        """
        if checkpoint_path is None:
            checkpoint_path = self._find_latest_checkpoint()
            if checkpoint_path is None:
                if self.is_main:
                    logger.warning("No checkpoint found")
                return None

        checkpoint_path = Path(checkpoint_path)

        rng = None
        if self.resume_contract is not None:
            if not load_optimizer:
                raise ValueError("Exact resume requires optimizer state")
            with _checkpoint_stage():
                self._validate_transaction(checkpoint_path)
                rank = dist.get_rank() if dist.is_initialized() else 0
                rng = torch.load(
                    checkpoint_path / f"rng_rank{rank}.pt", map_location="cpu", weights_only=False
                )
                model_uses_mps = any(
                    parameter.device.type == "mps" for parameter in self.model.parameters()
                )
                mps_rng = rng.get("mps")
                if model_uses_mps and (
                    not isinstance(mps_rng, torch.Tensor)
                    or mps_rng.dtype != torch.uint8
                    or mps_rng.ndim != 1
                    or mps_rng.numel() == 0
                ):
                    raise ValueError("Exact MPS resume requires a valid MPS RNG state")
                if mps_rng is not None and not model_uses_mps:
                    raise ValueError("MPS RNG cannot be restored for a non-MPS model")
                if mps_rng is not None and not torch.backends.mps.is_available():
                    raise RuntimeError("Checkpoint requires the unavailable MPS RNG")
                if model_uses_mps and mps_rng.shape != torch.mps.get_rng_state().shape:
                    raise ValueError("Exact MPS resume requires the current MPS RNG layout")

        if self.is_fsdp:
            self._load_fsdp(checkpoint_path, load_optimizer)
        else:
            self._load_regular(checkpoint_path, load_optimizer)

        # Load training state
        state_path = checkpoint_path / "training_state.json"
        if state_path.exists():
            with open(state_path, "r") as f:
                state = TrainingState.from_dict(json.load(f))
            if self.resume_contract is not None:
                torch.set_rng_state(rng["torch"])
                random.setstate(rng["python"])
                np.random.set_state(rng["numpy"])
                if rng["cuda"] is not None:
                    torch.cuda.set_rng_state(rng["cuda"])
                if rng.get("mps") is not None:
                    torch.mps.set_rng_state(rng["mps"])
            return state

        logger.info(f"Loaded checkpoint: {checkpoint_path}")
        return None

    def _load_fsdp(self, checkpoint_path: Path, load_optimizer: bool):
        """Load FSDP sharded checkpoint."""
        # Fall back to regular load if no .metadata (checkpoint saved via _save_regular)
        if not (checkpoint_path / ".metadata").exists():
            logger.info("No .metadata found, falling back to regular checkpoint load")
            self._load_regular(checkpoint_path, load_optimizer)
            return

        with _checkpoint_stage():
            restore_controls = _prepare_control_restore(self.model, _read_controls(checkpoint_path))

        with FSDP.state_dict_type(
            self.model,
            StateDictType.SHARDED_STATE_DICT,
            ShardedStateDictConfig(offload_to_cpu=True),
        ):
            state_dict = {"model": self.model.state_dict()}

            if load_optimizer and self.optimizer is not None:
                state_dict["optimizer"] = FSDP.optim_state_dict(
                    self.model,
                    self.optimizer,
                )

            load_state_dict(
                state_dict=state_dict,
                storage_reader=FileSystemReader(str(checkpoint_path)),
            )

            self.model.load_state_dict(state_dict["model"])
            if restore_controls is not None:
                restore_controls()

            if load_optimizer and self.optimizer is not None:
                FSDP.optim_state_dict_to_load(
                    self.model,
                    self.optimizer,
                    state_dict["optimizer"],
                )

    def _load_regular(self, checkpoint_path: Path, load_optimizer: bool):
        """Load checkpoint using torch.distributed.checkpoint.state_dict API."""
        checkpoint_file = checkpoint_path / "checkpoint.pt"
        if not checkpoint_file.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_file}")

        state_dict = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
        if (
            self.resume_contract is not None
            and self.scheduler is not None
            and "scheduler" not in state_dict
        ):
            raise ValueError("Missing scheduler state")
        from contextlib import nullcontext

        collective = (
            self.resume_contract is not None
            or self.is_fsdp
            or any(_is_dtensor(p) for p in self.model.parameters())
        )
        with _checkpoint_stage() if collective else nullcontext():
            restore_controls = _prepare_control_restore(
                self.model, _read_controls(checkpoint_path, state_dict)
            )
            if restore_controls is not None:
                _validate_saved_routes(self.model, state_dict["model"])

        # Model weights
        try:
            from torch.distributed.checkpoint.state_dict import (
                StateDictOptions,
                set_model_state_dict,
                set_optimizer_state_dict,
            )

            set_model_state_dict(
                self.model,
                state_dict["model"],
                options=StateDictOptions(full_state_dict=True, strict=True),
            )
        except Exception as e:
            logger.warning(f"set_model_state_dict failed ({e}), using load_state_dict")
            self.model.load_state_dict(state_dict["model"])

        if restore_controls is not None:
            restore_controls()

        if self.scheduler is not None and "scheduler" in state_dict:
            self.scheduler.load_state_dict(state_dict["scheduler"])

        # Optimizer state
        if load_optimizer and self.optimizer is not None and _is_zero_optimizer(self.optimizer):
            zero_file = checkpoint_path / _ZERO_OPTIMIZER_FILE
            if zero_file.exists():
                # Every rank reads the consolidated state and keeps its own shard.
                self.optimizer.load_state_dict(
                    torch.load(zero_file, map_location="cpu", weights_only=False)
                )
                logger.info(f"Loaded ZeRO-1 optimizer state from {zero_file.name}")
            else:
                logger.warning(
                    f"No {_ZERO_OPTIMIZER_FILE} in {checkpoint_path}: ZeRO-1 moments restart from zero"
                )
        elif load_optimizer and self.optimizer is not None:
            rank = dist.get_rank() if dist.is_initialized() else 0
            rank_opt_file = checkpoint_path / f"optimizer_rank{rank}.pt"
            if not rank_opt_file.exists() and self._replicated_optimizer():
                rank_opt_file = checkpoint_path / "optimizer_rank0.pt"
            if rank_opt_file.exists():
                try:
                    from torch.distributed.checkpoint.state_dict import (
                        StateDictOptions,
                        set_optimizer_state_dict,
                    )

                    opt_sd = torch.load(rank_opt_file, map_location="cpu", weights_only=False)
                    set_optimizer_state_dict(
                        self.model,
                        self.optimizer,
                        optim_state_dict=opt_sd,
                        options=StateDictOptions(full_state_dict=False),
                    )
                    logger.info(f"Loaded optimizer state from {rank_opt_file.name}")
                except Exception as e:
                    if self.resume_contract is not None:
                        raise RuntimeError("Exact optimizer restore failed") from e
                    logger.warning(
                        f"Skipping optimizer state ({rank_opt_file.name}): {e} — moments restart from zero"
                    )

    def load_latest(self, load_optimizer: bool = True) -> Optional[TrainingState]:
        """Load the most recent checkpoint."""
        return self.load(checkpoint_path=None, load_optimizer=load_optimizer)

    def load_weights_only(self, checkpoint_path: str) -> None:
        """Load only model weights from an HF-style export (config.json +
        model.safetensors, e.g. a "final" checkpoint), leaving the optimizer,
        scheduler, and step count untouched -- for starting a fresh training
        phase (fresh LR schedule, fresh optimizer moments) from a completed
        run's weights instead of resuming it. Mirrors
        scripts/vast_finetune_detector_coco_v08_nano.sh's DETECTOR_CHECKPOINT
        for vision: same idea, text side.
        """
        from safetensors.torch import load_file

        path = Path(checkpoint_path)
        safetensors_path = path / "model.safetensors"
        # Rotated step checkpoints skip the safetensors duplicate; their
        # checkpoint.pt carries the same full weights.
        native_path = path / "checkpoint.pt"
        if not safetensors_path.exists() and not native_path.exists():
            raise FileNotFoundError(
                f"--init-checkpoint expects an HF-style export: {safetensors_path} not found"
            )
        metadata = _read_controls(path)
        if (
            metadata is None
            and _control_model(self.model) is not None
            and (path / "config.json").is_file()
        ):
            metadata = {
                "format": _MLP_CONTROL_FORMAT,
                "model_config": json.loads((path / "config.json").read_text(encoding="utf-8")),
            }
        restore_controls = _prepare_control_restore(self.model, metadata)
        if safetensors_path.exists():
            state_dict = load_file(str(safetensors_path))
        else:
            state_dict = torch.load(native_path, map_location="cpu", weights_only=False)["model"]
        if restore_controls is not None:
            _validate_saved_routes(self.model, state_dict)
        try:
            from torch.distributed.checkpoint.state_dict import (
                StateDictOptions,
                set_model_state_dict,
            )

            set_model_state_dict(
                self.model,
                state_dict,
                options=StateDictOptions(full_state_dict=True, strict=True),
            )
        except Exception as e:
            logger.warning(f"set_model_state_dict failed ({e}), using load_state_dict")
            self.model.load_state_dict(state_dict)
        if restore_controls is not None:
            restore_controls()
        if self.is_main:
            logger.info(
                f"Initialized model weights from {safetensors_path} (fresh optimizer/scheduler/step)"
            )

    @staticmethod
    def _is_complete_checkpoint(path: Path) -> bool:
        """A checkpoint directory is only usable once its payload landed —
        a crash during save (e.g. the interrupt handler firing mid-write)
        can leave an empty or partial directory with the final name."""
        return (path / "checkpoint.pt").exists() or (path / ".metadata").exists()

    def _find_latest_checkpoint(self) -> Optional[Path]:
        """Find the most recent *complete* checkpoint across every tag this
        manager writes (``step``, ``final``, ``interrupted``,
        ``token_pack_NNN``, ``best``), skipping any left partially written
        by an interrupted save."""

        def get_step(p: Path) -> Optional[int]:
            try:
                return int(p.name.rsplit("_", 1)[-1])
            except ValueError:
                return None

        checkpoints = [
            path
            for path in self.checkpoint_dir.iterdir()
            if path.is_dir() and get_step(path) is not None and self._is_complete_checkpoint(path)
        ]
        if not checkpoints:
            return None

        checkpoints.sort(key=get_step, reverse=True)
        return checkpoints[0]

    def _rotate_checkpoints(self, tag: str):
        """Remove old checkpoints to save disk space."""
        if not self.is_main:
            return

        checkpoints = sorted(
            self.checkpoint_dir.glob(f"{tag}_*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

        # Keep only max_checkpoints
        for checkpoint in checkpoints[self.max_checkpoints :]:
            if checkpoint.is_dir():
                import shutil

                shutil.rmtree(checkpoint)
            else:
                checkpoint.unlink()

    def save_best(
        self,
        step: int,
        loss: float,
        training_state: Optional[TrainingState] = None,
    ) -> bool:
        """
        Save checkpoint only if it's the best so far.

        Args:
            step: Current training step
            loss: Current loss value
            training_state: Training state

        Returns:
            True if checkpoint was saved (new best)
        """
        if training_state is None:
            training_state = TrainingState(step=step)

        if loss < training_state.best_loss:
            training_state.best_loss = loss
            self.save(step, training_state, tag="best")
            return True

        return False


# =============================================================================
# Activation Checkpointing (Gradient Checkpointing)
# =============================================================================


def enable_activation_checkpointing(model: nn.Module, checkpoint_layers: bool = True):
    """
    Enable activation checkpointing to reduce memory usage.

    Activation checkpointing recomputes activations during backward
    instead of storing them, trading compute for memory.

    Args:
        model: The model to enable checkpointing for
        checkpoint_layers: Whether to checkpoint transformer layers
    """

    if hasattr(model, "layers"):
        for layer in model.layers:
            layer.use_checkpoint = True

    # For FSDP models
    if isinstance(model, FSDP):
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            CheckpointImpl,
            apply_activation_checkpointing,
        )

        # Apply to transformer blocks
        apply_activation_checkpointing(
            model,
            check_fn=lambda module: hasattr(module, "self_attn"),
            checkpoint_impl=CheckpointImpl.REENTRANT,
        )


def checkpoint_sequential(
    functions: list,
    input: torch.Tensor,
    **kwargs,
) -> torch.Tensor:
    """
    Apply gradient checkpointing to sequential functions.

    Args:
        functions: List of functions to apply
        input: Input tensor
        **kwargs: Additional arguments

    Returns:
        Output tensor
    """
    from torch.utils.checkpoint import checkpoint

    def run_function(start, end, functions):
        def forward(input):
            for j in range(start, end):
                input = functions[j](input, **kwargs)
            return input

        return forward

    # Checkpoint every function
    for i, fn in enumerate(functions):
        input = checkpoint(run_function(i, i + 1, functions), input, use_reentrant=False)

    return input
