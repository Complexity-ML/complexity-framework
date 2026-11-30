"""Preview a JSON Slurm manifest; submission requires --submit."""

import argparse
import json
from pathlib import Path

from .backends.slurm import SlurmBackend
from .lifecycle import JobSpec
from .resources import ResourceRequest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--submit", action="store_true", help="actually call sbatch")
    args = parser.parse_args(argv)
    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    if set(payload) - {"job", "resources", "slurm"}:
        raise ValueError("unknown top-level manifest keys")
    job = JobSpec(
        **payload["job"], resources=ResourceRequest(**payload.get("resources", {}))
    )
    backend = SlurmBackend(**payload.get("slurm", {}))
    if args.submit:
        print(backend.submit(job))
    else:
        prepared = backend.prepare(job)
        print(json.dumps({"argv": prepared.argv, "script": prepared.script}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
