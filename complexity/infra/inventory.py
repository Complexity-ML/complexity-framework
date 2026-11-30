"""Static capacity snapshots; these do not reserve GPUs or discover live usage."""

import json
from dataclasses import dataclass
from pathlib import Path

from .resources import ResourceRequest, positive_integer


@dataclass(frozen=True)
class GPU:
    identifier: str
    memory_gib: int
    available: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.identifier, str) or not self.identifier.strip():
            raise ValueError("GPU identifier must be non-empty")
        positive_integer("memory_gib", self.memory_gib)
        if type(self.available) is not bool:
            raise ValueError("available must be a boolean")


@dataclass(frozen=True)
class Node:
    name: str
    gpus: tuple[GPU, ...]
    cpus: int
    memory_gib: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("node name must be non-empty")
        object.__setattr__(self, "gpus", tuple(self.gpus))
        positive_integer("cpus", self.cpus)
        positive_integer("memory_gib", self.memory_gib)
        if len({gpu.identifier for gpu in self.gpus}) != len(self.gpus):
            raise ValueError("duplicate GPU identifiers within a node")

    def fits(self, request: ResourceRequest) -> bool:
        count = sum(
            g.available and g.memory_gib >= request.min_gpu_memory_gib
            for g in self.gpus
        )
        return (
            count >= request.gpus_per_node
            and self.cpus >= request.cpus_per_node
            and self.memory_gib >= request.memory_gib_per_node
        )


def load_inventory(path: str | Path) -> tuple[Node, ...]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    nodes = tuple(
        Node(
            gpus=tuple(GPU(**gpu) for gpu in node["gpus"]),
            **{key: value for key, value in node.items() if key != "gpus"},
        )
        for node in payload["nodes"]
    )
    if len({node.name for node in nodes}) != len(nodes):
        raise ValueError("duplicate node names")
    return nodes


def candidates(nodes: tuple[Node, ...], request: ResourceRequest) -> tuple[Node, ...]:
    """Return compatible snapshot nodes, failing when capacity is insufficient."""
    matches = tuple(node for node in nodes if node.fits(request))
    if len(matches) < request.nodes:
        raise ValueError("insufficient compatible nodes in inventory snapshot")
    return matches
