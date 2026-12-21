"""Opt-in profiler for detector training steps.

Set ``COMPLEXITY_PROFILE_STEPS=SKIP:ACTIVE`` (for example ``40:20``) to skip
``SKIP`` batches of warm-up, profile the next ``ACTIVE`` batches with
``torch.profiler``, write a report to ``<output>/profile/`` and stop the run.
Without the variable every hook is a no-op.

The report answers "where does a training step go": wall time per phase
(waiting for the data loader, moving and augmenting the batch, forward, loss,
backward, reading the losses back, optimizer, EMA), host versus device time per
phase, and the most expensive operators. Host time close to wall time with low
device time means the step is bound by Python and kernel launches, not by the
GPU.
"""

from __future__ import annotations

import os
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import torch

ENV_NAME = "COMPLEXITY_PROFILE_STEPS"
SECTION_PREFIX = "step::"


def _parse(value: str) -> tuple[int, int]:
    skip, _, active = value.partition(":")
    skip_steps, active_steps = int(skip), int(active or 20)
    if skip_steps < 0 or active_steps <= 0:
        raise ValueError(f"{ENV_NAME} must be SKIP:ACTIVE with SKIP >= 0 and ACTIVE > 0")
    return skip_steps, active_steps


class StepProfiler:
    """Per-batch phase timer plus a bounded ``torch.profiler`` window."""

    def __init__(self, output: Path, *, is_main: bool, device: torch.device, spec: str | None):
        self.enabled = bool(spec)
        if not self.enabled:
            return
        self.skip, self.active = _parse(spec)
        self.output = Path(output) / "profile"
        self.is_main = is_main
        self.device = device
        self.batch = -1
        self.wall: dict[str, list[float]] = defaultdict(list)
        self._open: dict[str, float] = {}
        self._previous_end: float | None = None
        self._step_started: float | None = None
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        # Warm-up of 2 batches inside the profiler keeps its start-up cost out
        # of the measured window.
        self.profiler = torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(
                wait=max(self.skip - 2, 0), warmup=min(self.skip, 2), active=self.active
            ),
            record_shapes=False,
        )
        self.profiler.__enter__()

    @classmethod
    def from_env(cls, output: Path, *, is_main: bool, device: torch.device) -> "StepProfiler":
        return cls(output, is_main=is_main, device=device, spec=os.environ.get(ENV_NAME))

    @property
    def measuring(self) -> bool:
        return self.enabled and self.skip <= self.batch < self.skip + self.active

    def begin_batch(self) -> bool:
        """Call first thing in each batch. Returns True once profiling is complete."""
        if not self.enabled:
            return False
        now = time.perf_counter()
        if self.batch >= 0:
            self.profiler.step()
            if self.measuring and self._step_started is not None:
                self.wall["total step (wall)"].append(now - self._step_started)
        self.batch += 1
        if self.measuring and self._previous_end is not None:
            self.wall["data loader wait"].append(now - self._previous_end)
        self._step_started = now
        if self.batch >= self.skip + self.active:
            self._finish()
            return True
        return False

    def end_batch(self) -> None:
        if self.enabled:
            self._previous_end = time.perf_counter()

    def section(self, name: str):
        if not self.enabled:
            return nullcontext()
        return _Section(self, name)

    def _finish(self) -> None:
        self.profiler.__exit__(None, None, None)
        if not self.is_main:
            return
        self.output.mkdir(parents=True, exist_ok=True)
        lines = [
            f"Detector step profile: {self.active} batches after {self.skip} warm-up batches",
            f"device={self.device} torch={torch.__version__}",
            "",
            "Wall time per batch (host clock, ms):",
        ]
        total = sum(self.wall["total step (wall)"]) / max(len(self.wall["total step (wall)"]), 1)
        for name, values in sorted(self.wall.items(), key=lambda item: -sum(item[1])):
            mean = sum(values) / len(values) * 1000
            share = f"{100 * mean / (total * 1000):5.1f}%" if total else ""
            lines.append(f"  {name:<28} {mean:9.2f} ms  {share}")

        averages = self.profiler.key_averages()
        device_attr = "self_device_time_total"
        if not hasattr(next(iter(averages), None) or object(), device_attr):
            device_attr = "self_cuda_time_total"
        lines += ["", "Phases (profiler, per batch, ms): host total | device total"]
        for event in averages:
            if event.key.startswith(SECTION_PREFIX):
                host = event.cpu_time_total / 1000 / self.active
                device_total = getattr(event, "device_time_total", None)
                if device_total is None:
                    device_total = getattr(event, "cuda_time_total", 0)
                lines.append(
                    f"  {event.key[len(SECTION_PREFIX) :]:<20} {host:9.2f} | "
                    f"{device_total / 1000 / self.active:9.2f}"
                )
        lines += [
            "",
            "Kernel launches per batch: "
            f"{sum(e.count for e in averages if e.key in ('cudaLaunchKernel', 'cuLaunchKernel', 'cudaLaunchKernelExC')) / self.active:.0f}",
        ]
        sort_device = device_attr if self.device.type == "cuda" else "self_cpu_time_total"
        lines += [
            "",
            "Top operators by self host time:",
            averages.table(sort_by="self_cpu_time_total", row_limit=30),
        ]
        if self.device.type == "cuda":
            lines += [
                "",
                "Top operators by self device time:",
                averages.table(sort_by=sort_device, row_limit=30),
            ]
        report = "\n".join(lines)
        (self.output / "report.txt").write_text(report + "\n")
        try:
            self.profiler.export_chrome_trace(str(self.output / "trace.json"))
        except Exception:  # noqa: BLE001 - the text report is what matters
            pass
        print(report, flush=True)


class _Section:
    def __init__(self, profiler: StepProfiler, name: str):
        self.profiler = profiler
        self.name = name
        self.record = torch.profiler.record_function(SECTION_PREFIX + name)

    def __enter__(self):
        self.started = time.perf_counter()
        self.record.__enter__()
        return self

    def __exit__(self, *exc):
        self.record.__exit__(*exc)
        if self.profiler.measuring:
            self.profiler.wall[self.name].append(time.perf_counter() - self.started)
        return False
