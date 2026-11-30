"""GPU infrastructure contracts, capacity snapshots and execution adapters.

No torch, pandas, scheduler commands or GPU probes run at import time.
"""

from .inventory import GPU, Node, candidates, load_inventory
from .lifecycle import JobSpec, JobState, JobStatus, resume_job
from .resources import ResourceRequest

__all__ = [
    "GPU",
    "Node",
    "candidates",
    "load_inventory",
    "JobSpec",
    "JobState",
    "JobStatus",
    "resume_job",
    "ResourceRequest",
]
