import shlex
import subprocess
from types import SimpleNamespace

import pytest

from complexity.infra import (
    GPU,
    JobSpec,
    JobState,
    Node,
    ResourceRequest,
    candidates,
    resume_job,
)
from complexity.infra.backends.local import LocalBackend
from complexity.infra.backends.slurm import SlurmBackend, state_from_slurm
from complexity.infra.telemetry import summarize_gpu_samples


def job(tmp_path, **kw):
    return JobSpec(
        "test", ("python", "train.py"), tmp_path, tmp_path / "train.log", **kw
    )


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_gpu_request(value):
    with pytest.raises(ValueError):
        ResourceRequest(gpus_per_node=value)


def test_inventory_capacity_and_vram():
    node = Node("a", (GPU("0", 80), GPU("1", 24)), 16, 128)
    assert candidates((node,), ResourceRequest(min_gpu_memory_gib=40)) == (node,)
    with pytest.raises(ValueError):
        candidates((node,), ResourceRequest(gpus_per_node=2, min_gpu_memory_gib=40))
    with pytest.raises(ValueError):
        Node("b", (GPU("0", 80), GPU("0", 80)), 16, 128)


def test_plan_mismatch():
    plan = SimpleNamespace(
        validate=lambda: None, parallel=SimpleNamespace(world_size=8, tp_size=4)
    )
    ResourceRequest(nodes=2, gpus_per_node=4).validate_plan(plan)
    with pytest.raises(ValueError):
        ResourceRequest(nodes=2, gpus_per_node=2).validate_plan(plan)
    plan.parallel.tp_size = 3
    with pytest.raises(ValueError):
        ResourceRequest(nodes=2, gpus_per_node=4).validate_plan(plan)


def test_slurm_preview_quotes_command_without_executing(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("preview must not execute a subprocess")

    monkeypatch.setattr(subprocess, "run", forbidden)
    spec = JobSpec(
        "safe",
        ("python", "train file.py", "$(touch /tmp/never)"),
        tmp_path,
        tmp_path / "out",
    )
    preview = SlurmBackend(partition="gpu").prepare(spec)
    assert shlex.split(preview.script.splitlines()[-1])[3:] == list(spec.command)
    assert "--gpus-per-node=1" in preview.argv
    assert "--partition=gpu" in preview.argv


def test_vram_requires_constraint(tmp_path):
    spec = job(tmp_path, resources=ResourceRequest(min_gpu_memory_gib=80))
    with pytest.raises(ValueError):
        SlurmBackend().prepare(spec)
    SlurmBackend(constraint="a100-80gb").prepare(spec)


def test_slurm_lifecycle_and_cluster_handle(tmp_path, monkeypatch):
    calls = []
    outputs = iter(["123;alpha\n", "RUNNING\n", "", "123|COMPLETED|0:0\n", ""])

    def fake_run(argv, **kwargs):
        calls.append((list(argv), kwargs))
        return subprocess.CompletedProcess(argv, 0, stdout=next(outputs), stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    backend = SlurmBackend()
    handle = backend.submit(job(tmp_path))
    assert handle == "123;alpha"
    assert backend.status(handle).state == JobState.RUNNING
    final = backend.status(handle)
    assert final.state == JobState.COMPLETED and final.exit_code == "0:0"
    backend.cancel(handle)
    assert all("--clusters=alpha" in argv for argv, _ in calls[1:])
    assert "shell" not in calls[0][1]
    assert calls[0][1]["input"].startswith("#!/bin/bash\n")


def test_slurm_failures_propagate(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0], stderr="denied")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        SlurmBackend().submit(job(tmp_path))


@pytest.mark.parametrize(
    "raw,state",
    [
        ("CANCELLED by 1000", JobState.CANCELLED),
        ("OUT_OF_MEMORY", JobState.FAILED),
        ("PENDING", JobState.PENDING),
        ("new_state", JobState.UNKNOWN),
    ],
)
def test_slurm_states(raw, state):
    assert state_from_slurm(raw) == state


def test_bad_job_id_never_executes(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid job ID must not call Slurm")

    monkeypatch.setattr(subprocess, "run", forbidden)
    with pytest.raises(ValueError):
        SlurmBackend().cancel("--user=all")


def test_checkpoint_resume(tmp_path):
    checkpoint = tmp_path / "step-10"
    checkpoint.mkdir()
    spec = resume_job(
        job(tmp_path), checkpoint, ("python", "train.py", "--resume", "{checkpoint}")
    )
    assert spec.command[-1] == str(checkpoint)
    with pytest.raises(ValueError):
        resume_job(spec, checkpoint, ("python", "train.py"))
    with pytest.raises(FileNotFoundError):
        resume_job(spec, tmp_path / "missing", ("python", "{checkpoint}"))


def test_local_device_assignment(tmp_path, monkeypatch):
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(kwargs)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    spec = job(tmp_path, resources=ResourceRequest(gpus_per_node=2))
    LocalBackend().run(spec, devices=("0", "GPU-abc"))
    assert calls[0]["env"]["CUDA_VISIBLE_DEVICES"] == "0,GPU-abc"
    with pytest.raises(ValueError):
        LocalBackend().run(spec, devices=("0", "0"))
    with pytest.raises(ValueError):
        LocalBackend().run(spec, devices=("0",))
    assert len(calls) == 1


def samples():
    pd = pytest.importorskip("pandas")
    return pd.DataFrame(
        dict(
            timestamp=["2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z"],
            node=["a", "a"],
            gpu_id=["0", "0"],
            utilization_pct=[20, 80],
            memory_used_mib=[10, 20],
            memory_total_mib=[40, 40],
            power_w=[100, 200],
        )
    )


def test_pandas_telemetry():
    result = summarize_gpu_samples(samples()).iloc[0]
    assert result.samples == 2
    assert result.mean_utilization_pct == 50
    assert result.peak_memory_used_pct == 50
    assert result.mean_power_w == 150


@pytest.mark.parametrize(
    "column,value",
    [
        ("utilization_pct", 101),
        ("power_w", -1),
        ("power_w", float("inf")),
        ("memory_used_mib", 50),
        ("timestamp", "NaT"),
    ],
)
def test_bad_telemetry(column, value):
    frame = samples()
    frame[column] = frame[column].astype(object)
    frame.loc[0, column] = value
    with pytest.raises(ValueError):
        summarize_gpu_samples(frame)


def test_duplicate_samples():
    frame = samples()
    frame.loc[1, "timestamp"] = frame.loc[0, "timestamp"]
    with pytest.raises(ValueError):
        summarize_gpu_samples(frame)
