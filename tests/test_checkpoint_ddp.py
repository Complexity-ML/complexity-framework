"""Checkpoint integrity, retention and exact two-rank DDP resume contracts."""

import copy
from pathlib import Path

import pytest
import torch

from complexity.utils.checkpointing import (
    CheckpointManager,
    TrainingState,
    peek_latest_checkpoint_step,
)
from scripts.sync_checkpoints_to_hf import is_complete_checkpoint


def setup_manager(path):
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.9)
    manager = CheckpointManager(str(path), model, optimizer, scheduler)
    manager.resume_contract = {"recipe": "test"}
    return model, optimizer, scheduler, manager


def update(model, optimizer, scheduler):
    x = torch.randn(5, 3)
    model(x).square().mean().backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()


def test_exact_resume_matches_next_optimizer_update(tmp_path):
    torch.manual_seed(7)
    model, optimizer, scheduler, manager = setup_manager(tmp_path)
    update(model, optimizer, scheduler)
    checkpoint = Path(manager.save(1, TrainingState(step=1, total_tokens=32)))
    saved_optimizer = copy.deepcopy(optimizer.state_dict())
    saved_scheduler = copy.deepcopy(scheduler.state_dict())
    update(model, optimizer, scheduler)
    expected = copy.deepcopy(model.state_dict())
    state = manager.load(checkpoint)
    assert state.step == 1 and state.total_tokens == 32
    assert scheduler.state_dict() == saved_scheduler
    for key, value in saved_optimizer["state"].items():
        for name, tensor in value.items():
            assert torch.equal(optimizer.state_dict()["state"][key][name], tensor)
    update(model, optimizer, scheduler)
    for name, value in expected.items():
        assert torch.equal(model.state_dict()[name], value)


def test_partial_corrupt_and_changed_contract_are_rejected(tmp_path):
    model, optimizer, scheduler, manager = setup_manager(tmp_path)
    update(model, optimizer, scheduler)
    checkpoint = Path(manager.save(1, TrainingState(step=1)))
    pending = tmp_path / ".pending-step_999.writing"
    pending.mkdir()
    (pending / "checkpoint.pt").write_bytes(b"partial")
    assert not is_complete_checkpoint(pending)
    assert peek_latest_checkpoint_step(tmp_path) == 1
    manager.resume_contract = {"recipe": "changed"}
    with pytest.raises(ValueError, match="contract"):
        manager.load(checkpoint)
    manager.resume_contract = {"recipe": "test"}
    (checkpoint / "optimizer_rank0.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="integrity"):
        manager.load(checkpoint)


def test_retention_counts_across_tags(tmp_path):
    model, optimizer, scheduler, manager = setup_manager(tmp_path)
    for step, tag in enumerate(["step", "interrupted", "step", "final"], 1):
        update(model, optimizer, scheduler)
        manager.save(step, TrainingState(step=step), tag=tag)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["final_4", "interrupted_2", "step_3"]


def _ddp_checkpoint_worker(rank, root, rendezvous):
    import datetime
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=40),
    )
    try:
        torch.manual_seed(100 + rank)
        model = DistributedDataParallel(torch.nn.Linear(3, 2))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.9)
        manager = CheckpointManager(root, model, optimizer, scheduler)
        manager.resume_contract = {"recipe": "two-ranks"}
        update(model, optimizer, scheduler)
        path = Path(manager.save(1, TrainingState(step=1)))
        update(model, optimizer, scheduler)
        expected = copy.deepcopy(model.state_dict())
        manager.load(path)
        update(model, optimizer, scheduler)
        assert all(torch.equal(value, expected[name]) for name, value in model.state_dict().items())
        # A missing RNG file must fail on BOTH ranks, not leave one waiting in load.
        if rank == 0:
            (path / "rng_rank1.pt").unlink()
        dist.barrier()
        try:
            manager.load(path)
        except RuntimeError as exc:
            assert "Checkpoint failed on a rank" in str(exc)
        else:
            raise AssertionError("Missing rank state was accepted")
    finally:
        dist.destroy_process_group()


def test_two_process_ddp_resume(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(
        _ddp_checkpoint_worker,
        args=(str(tmp_path / "ckpt"), str(tmp_path / "rendezvous")),
        nprocs=2,
        join=True,
    )


def _replicated_ddp_worker(rank, root, rendezvous):
    import datetime

    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=40),
    )
    try:
        torch.manual_seed(0)
        model = DistributedDataParallel(torch.nn.Linear(3, 2))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        manager = CheckpointManager(root, model, optimizer)
        torch.manual_seed(1)
        x = torch.randn(4, 3)
        model(x).square().mean().backward()
        optimizer.step()
        optimizer.zero_grad()
        saved = copy.deepcopy(optimizer.state_dict())
        path = Path(manager.save(1, TrainingState(step=1)))
        dist.barrier()
        files = {p.name for p in path.iterdir()}
        # Replicated DDP optimizer state is written once; step checkpoints skip
        # the safetensors duplicate of checkpoint.pt.
        assert "optimizer_rank0.pt" in files and "optimizer_rank1.pt" not in files
        assert "model.safetensors" not in files
        for state in optimizer.state.values():
            for value in state.values():
                value.zero_() if torch.is_tensor(value) else None
        manager.load(path)
        for key, value in saved["state"].items():
            for name, tensor in value.items():
                assert torch.equal(optimizer.state_dict()["state"][key][name], tensor)
        dist.barrier()
        final = Path(manager.save(2, TrainingState(step=2), tag="final"))
        dist.barrier()
        assert (final / "model.safetensors").is_file()
    finally:
        dist.destroy_process_group()


def test_replicated_ddp_writes_optimizer_once_and_reloads_on_every_rank(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(
        _replicated_ddp_worker,
        args=(str(tmp_path / "ckpt"), str(tmp_path / "rendezvous")),
        nprocs=2,
        join=True,
    )


def test_weights_only_falls_back_to_native_checkpoint(tmp_path):
    model = torch.nn.Linear(3, 2)
    manager = CheckpointManager(str(tmp_path), model, torch.optim.AdamW(model.parameters()))
    path = Path(manager.save(1, TrainingState(step=1)))
    assert not (path / "model.safetensors").exists()
    expected = copy.deepcopy(model.state_dict())
    with torch.no_grad():
        model.weight.zero_()
    manager.load_weights_only(str(path))
    assert all(torch.equal(v, expected[k]) for k, v in model.state_dict().items())


def _zero1_worker(rank, root, rendezvous):
    import datetime

    import torch.distributed as dist
    from torch.distributed.optim import ZeroRedundancyOptimizer
    from torch.nn.parallel import DistributedDataParallel

    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=40),
    )
    try:
        torch.manual_seed(0)
        model = DistributedDataParallel(
            torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
        )
        optimizer = ZeroRedundancyOptimizer(
            model.parameters(), optimizer_class=torch.optim.AdamW, lr=0.01
        )
        manager = CheckpointManager(root, model, optimizer)

        def step(seed):
            torch.manual_seed(seed + rank)
            model(torch.randn(4, 3)).square().mean().backward()
            optimizer.step()
            optimizer.zero_grad()

        step(1)
        path = Path(manager.save(1, TrainingState(step=1)))
        dist.barrier()
        files = {p.name for p in path.iterdir()}
        assert "optimizer_zero.pt" in files
        assert not any(name.startswith("optimizer_rank") for name in files)
        saved_weights = copy.deepcopy(model.state_dict())
        step(2)
        expected = copy.deepcopy(model.state_dict())
        # Diverge, then restore weights + sharded moments and replay the same update.
        step(3)
        manager.load(path)
        assert all(torch.equal(v, saved_weights[k]) for k, v in model.state_dict().items())
        step(2)
        assert all(torch.equal(v, expected[k]) for k, v in model.state_dict().items())
    finally:
        dist.destroy_process_group()


def test_zero1_checkpoint_consolidates_once_and_resumes_exactly(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(
        _zero1_worker,
        args=(str(tmp_path / "ckpt"), str(tmp_path / "rendezvous")),
        nprocs=2,
        join=True,
    )
