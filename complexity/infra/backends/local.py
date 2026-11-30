"""Single-host adapter for existing framework jobs; no GPU reservation service."""

import os
import subprocess

from ..lifecycle import JobSpec


class LocalBackend:
    """Foreground smoke runs using explicitly assigned CUDA GPU identifiers.

    Caller must own the GPU allocation. CPU/RAM/time requests are not enforced;
    use Slurm when quotas and concurrent allocation are required.
    """

    def run(self, job: JobSpec, *, devices: tuple[str, ...], check: bool = True):
        if job.resources.nodes != 1:
            raise ValueError("local execution supports one node only")
        if isinstance(devices, str) or len(devices) != job.resources.gpus_per_node:
            raise ValueError("supply one device identifier per requested GPU")
        if any(
            not isinstance(d, str) or not d or any(c in d for c in ",\n\r\x00")
            for d in devices
        ):
            raise ValueError("invalid CUDA device identifier")
        if len(set(devices)) != len(devices):
            raise ValueError("duplicate CUDA devices")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
        return subprocess.run(job.command, cwd=job.directory, env=env, check=check)

    @staticmethod
    def as_framework_job(job: JobSpec, *, devices: tuple[str, ...]):
        """Adapt to JobManager/Supervisor after caller has reserved devices."""
        if job.resources.nodes != 1 or len(devices) != job.resources.gpus_per_node:
            raise ValueError("local allocation must match one-node resource request")
        if (
            isinstance(devices, str)
            or len(set(devices)) != len(devices)
            or any(
                not isinstance(d, str) or not d or any(c in d for c in ",\n\r\x00")
                for d in devices
            )
        ):
            raise ValueError("invalid CUDA device identifiers")
        from complexity.jobs import Job

        return Job(
            name=job.name,
            command=job.command,
            directory=job.directory,
            log_path=job.log_path,
            environment={"CUDA_VISIBLE_DEVICES": ",".join(devices)},
        )
