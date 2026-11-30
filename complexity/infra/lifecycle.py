"""Job contracts and explicit checkpoint-resume commands."""

import re
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path

from .resources import ResourceRequest


def safe_text(value: str) -> str:
    if not isinstance(value, str) or not value or any(c in value for c in "\x00\r\n"):
        raise ValueError("expected non-empty text without NUL or newlines")
    return value


@dataclass(frozen=True)
class JobSpec:
    name: str
    command: tuple[str, ...]
    directory: Path
    log_path: Path
    resources: ResourceRequest = field(default_factory=ResourceRequest)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", self.name
        ):
            raise ValueError("invalid job name")
        if isinstance(self.command, str) or not self.command:
            raise ValueError("command must be a non-empty argv sequence")
        object.__setattr__(
            self, "command", tuple(safe_text(arg) for arg in self.command)
        )
        for name in ("directory", "log_path"):
            path = Path(getattr(self, name))
            safe_text(str(path))
            if not path.is_absolute():
                raise ValueError(f"{name} must be absolute")
            object.__setattr__(self, name, path)


class JobState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class JobStatus:
    job_id: str
    state: JobState
    raw_state: str
    exit_code: str | None = None


def resume_job(
    job: JobSpec, checkpoint: str | Path, command: tuple[str, ...]
) -> JobSpec:
    """Build a new spec; the runner must explicitly support the supplied argv.

    Exactly one argv item must be {checkpoint}. Only existence is checked here;
    checkpoint compatibility and distributed restore belong to the trainer.
    """
    path = Path(checkpoint).resolve(strict=True)
    if isinstance(command, str) or command.count("{checkpoint}") != 1:
        raise ValueError(
            "resume command must contain one standalone {checkpoint} argument"
        )
    return replace(
        job,
        command=tuple(str(path) if arg == "{checkpoint}" else arg for arg in command),
    )
