"""Slurm submission, live status and cancellation through structured argv."""

import re
import shlex
import subprocess
from dataclasses import dataclass

from ..lifecycle import JobSpec, JobState, JobStatus, safe_text


def job_target(value: str) -> tuple[str, list[str]]:
    if not isinstance(value, str) or not re.fullmatch(
        r"[1-9][0-9]*(;[A-Za-z0-9_.-]+)?", value
    ):
        raise ValueError("expected a Slurm job ID, optionally followed by ;cluster")
    identifier, _, cluster = value.partition(";")
    return identifier, [f"--clusters={cluster}"] if cluster else []


def state_from_slurm(value: str) -> JobState:
    name = value.split()[0].rstrip("+") if value.strip() else ""
    if name in {"PENDING", "CONFIGURING", "REQUEUED", "REQUEUE_HOLD", "RESV_DEL_HOLD"}:
        return JobState.PENDING
    if name in {"RUNNING", "COMPLETING", "SUSPENDED", "STAGE_OUT"}:
        return JobState.RUNNING
    if name == "COMPLETED":
        return JobState.COMPLETED
    if name == "CANCELLED":
        return JobState.CANCELLED
    if name in {
        "FAILED",
        "TIMEOUT",
        "OUT_OF_MEMORY",
        "NODE_FAIL",
        "BOOT_FAIL",
        "PREEMPTED",
        "DEADLINE",
        "REVOKED",
    }:
        return JobState.FAILED
    return JobState.UNKNOWN


@dataclass(frozen=True)
class SlurmSubmission:
    argv: tuple[str, ...]
    script: str


class SlurmBackend:
    """Run from a Slurm submission host; no SSH or credential management."""

    def __init__(
        self,
        *,
        partition: str | None = None,
        account: str | None = None,
        constraint: str | None = None,
        timeout: int = 30,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.options = {
            key: safe_text(value)
            for key, value in (
                ("partition", partition),
                ("account", account),
                ("constraint", constraint),
            )
            if value is not None
        }
        self.timeout = timeout

    def prepare(self, job: JobSpec) -> SlurmSubmission:
        """Dry run: one srun launcher per node; runner handles GPU workers.

        Use site GPU-type constraints when requesting minimum GPU memory;
        Slurm cannot enforce our numeric VRAM requirement directly.
        """
        r = job.resources
        if r.min_gpu_memory_gib and "constraint" not in self.options:
            raise ValueError(
                "minimum GPU memory requires a site-validated Slurm constraint"
            )
        argv = [
            "sbatch",
            "--parsable",
            f"--job-name={job.name}",
            f"--nodes={r.nodes}",
            f"--ntasks={r.nodes}",
            "--ntasks-per-node=1",
            f"--gpus-per-node={r.gpus_per_node}",
            f"--cpus-per-task={r.cpus_per_node}",
            f"--mem={r.memory_gib_per_node}G",
            f"--time={r.walltime_minutes}",
            f"--chdir={job.directory}",
            f"--output={job.log_path}",
            f"--error={job.log_path}",
        ]
        argv.extend(f"--{key}={value}" for key, value in self.options.items())
        script = (
            "#!/bin/bash\nset -euo pipefail\nexec srun --kill-on-bad-exit=1 "
            + shlex.join(job.command)
            + "\n"
        )
        return SlurmSubmission(tuple(argv), script)

    def submit(self, job: JobSpec) -> str:
        prepared = self.prepare(job)
        result = subprocess.run(
            prepared.argv,
            input=prepared.script,
            text=True,
            capture_output=True,
            check=True,
            timeout=self.timeout,
        )
        handle = result.stdout.strip()
        job_target(handle)
        return handle

    def status(self, identifier: str) -> JobStatus:
        handle = identifier
        identifier, cluster = job_target(handle)
        live = subprocess.run(
            ["squeue", *cluster, "--noheader", f"--jobs={identifier}", "--format=%T"],
            capture_output=True,
            text=True,
            check=True,
            timeout=self.timeout,
        )
        if live.stdout.strip():
            state = live.stdout.strip().splitlines()[0]
            return JobStatus(handle, state_from_slurm(state), state)
        result = subprocess.run(
            [
                "sacct",
                *cluster,
                "--noheader",
                "--parsable2",
                "--allocations",
                f"--jobs={identifier}",
                "--format=JobIDRaw,State,ExitCode",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=self.timeout,
        )
        for line in result.stdout.splitlines():
            parts = line.split("|")
            if len(parts) >= 3 and parts[0].strip() == identifier:
                state = parts[1].strip()
                return JobStatus(
                    handle, state_from_slurm(state), state, parts[2].strip()
                )
        return JobStatus(handle, JobState.UNKNOWN, "")

    def cancel(self, identifier: str) -> None:
        identifier, cluster = job_target(identifier)
        subprocess.run(
            ["scancel", *cluster, identifier],
            check=True,
            capture_output=True,
            text=True,
            timeout=self.timeout,
        )
