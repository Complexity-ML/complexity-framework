# GPU infrastructure extension

`complexity.infra` adds resource contracts, static GPU inventory, local execution,
Slurm submission/status/cancellation, explicit resume commands, and offline pandas
telemetry summaries. It imports without torch or pandas; pandas is only needed
for telemetry analysis. Install pandas separately in the analysis environment.

## Preview and submit

```sh
python -m complexity.infra configs/infra/slurm.example.json
# After adapting the paths, partition/account and training entry point:
python -m complexity.infra configs/infra/slurm.example.json --submit
```

The default command only prints the sbatch argv and script. The example uses a
user-provided `/srv/complexity/train.py`, not a bundled training recipe. The
working directory, inputs, checkpoint paths and log parent must already exist
on the compute nodes. Slurm does not distribute these files.

```python
from pathlib import Path
from complexity.infra import JobSpec, ResourceRequest, resume_job
from complexity.infra.backends.slurm import SlurmBackend

request = ResourceRequest(nodes=1, gpus_per_node=2)
job = JobSpec("train", ("torchrun", "--standalone", "--nproc-per-node=2", "train.py"),
              Path("/srv/complexity"), Path("/srv/complexity/logs/train-%j.log"), request)
backend = SlurmBackend(partition="gpu")
preview = backend.prepare(job)  # no subprocess calls
# handle = backend.submit(job)
# status = backend.status(handle)
# backend.cancel(handle)
```

`prepare` requests one srun task per node, with all requested node GPUs assigned
to that launcher. The command must launch GPU workers itself. For multiple nodes,
the caller must provide a launcher configuring a shared rendezvous, unique node
ranks (e.g. from SLURM_PROCID), and matching torchrun worker counts. This extension
does not synthesize or validate that distributed launch command.

Slurm owns GPU allocation and CPU/RAM/time enforcement. Minimum GPU VRAM requires
a site-specific constraint whose GPU types actually satisfy that requirement.
The adapter cannot infer that mapping. No automatic retries or requeues occur.
Status checks query squeue first, then sacct; accounting delays return UNKNOWN.
Federated `jobid;cluster` handles retain their cluster for status and cancellation.

## Existing framework integration

Call `request.validate_plan(plan)` with the existing
`complexity.training.cluster_plan.ClusterRunPlan` to verify world size and
node-local tensor parallel group divisibility. This validates arithmetic, not
training performance or checkpoint compatibility.

`LocalBackend.run(job, devices=("0", "1"))` runs foreground argv with
CUDA_VISIBLE_DEVICES. It does not reserve GPUs or enforce CPU/RAM/time limits.
For existing Supervisor workflows, `LocalBackend.as_framework_job` converts the
specification to `complexity.jobs.Job`; callers supply their JobManager and must
already own those device assignments. Foreground stdout/stderr stay attached.

`resume_job(job, checkpoint, command)` checks local checkpoint existence and
replaces exactly one standalone `{checkpoint}` argv element. For example:

```python
resumed = resume_job(job, "/srv/checkpoints/step-100",
                     ("python", "train.py", "--resume", "{checkpoint}"))
```

The selected trainer must support that command and checkpoint format. This API
creates a new specification; it never alters checkpoints or submits a job.

## Inventory and pandas telemetry

`load_inventory(path)` reads JSON shaped as:

```json
{"nodes": [{"name": "gpu-01", "cpus": 64, "memory_gib": 512,
            "gpus": [{"identifier": "GPU-example", "memory_gib": 80,
                      "available": true}]}]}
```

`candidates(nodes, request)` checks snapshot CPU/RAM/GPU capacity, including VRAM.
Snapshots are not live scheduler reservations.

```python
import pandas as pd
from complexity.infra.telemetry import summarize_gpu_samples

samples = pd.read_parquet("gpu-samples.parquet")
summary = summarize_gpu_samples(samples)
```

Required columns: `timestamp`, `node`, `gpu_id`, `utilization_pct`,
`memory_used_mib`, `memory_total_mib`, `power_w`. Each timestamp/node/GPU tuple
must be unique. Summary includes sample count, observation period, average
utilization/power, and peak VRAM percentage. Averages are sample-weighted;
there is no energy integration, cost model, live scrape or DCGM collector.
Prometheus/DCGM exports need an upstream transformation into these columns.

## Validation and operational scope

CPU tests cover resource validation, plan consistency, shell quoting, mocked
Slurm commands, lifecycle state parsing, local GPU visibility, checkpoint argv,
and pandas aggregation. No real GPU, multi-node launch, Slurm installation,
checkpoint restore, Kubernetes integration or datacenter qualification is implied.

Protocol references: [sbatch](https://slurm.schedmd.com/sbatch.html),
[sacct](https://slurm.schedmd.com/sacct.html),
[scancel](https://slurm.schedmd.com/scancel.html).
