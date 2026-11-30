"""Portable resource requests; allocation remains owned by the backend."""

from dataclasses import dataclass


def positive_integer(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class ResourceRequest:
    """One launcher task per node, typically running torchrun locally."""

    nodes: int = 1
    gpus_per_node: int = 1
    cpus_per_node: int = 8
    memory_gib_per_node: int = 32
    walltime_minutes: int = 60
    min_gpu_memory_gib: int = 0

    def __post_init__(self) -> None:
        for name in (
            "nodes",
            "gpus_per_node",
            "cpus_per_node",
            "memory_gib_per_node",
            "walltime_minutes",
        ):
            positive_integer(name, getattr(self, name))
        if type(self.min_gpu_memory_gib) is not int or self.min_gpu_memory_gib < 0:
            raise ValueError("min_gpu_memory_gib must be a non-negative integer")

    @property
    def world_size(self) -> int:
        return self.nodes * self.gpus_per_node

    def validate_plan(self, plan) -> None:
        """Validate an existing ClusterRunPlan without importing torch."""
        plan.validate()
        if plan.parallel.world_size != self.world_size:
            raise ValueError(
                "parallel plan world_size does not match requested GPU count"
            )
        if self.gpus_per_node % plan.parallel.tp_size:
            raise ValueError("tensor-parallel groups must fit evenly within each node")
