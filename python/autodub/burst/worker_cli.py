#!/usr/bin/env python3
"""Worker-side CLI for the burst tier (runs on the free GPU host).

    python -m autodub.burst.worker --job job.json --refs refs --out out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autodub.burst.worker import BurstJob, run_burst_job


def main() -> int:
    ap = argparse.ArgumentParser(description="AutoDub burst worker")
    ap.add_argument("--job", required=True, help="signed job.json")
    ap.add_argument("--refs", default="refs", help="reference clip directory")
    ap.add_argument("--out", default="out", help="output directory")
    args = ap.parse_args()

    job = BurstJob.from_dict(json.loads(Path(args.job).read_text(encoding="utf-8")))
    results = run_burst_job(job, Path(args.refs), Path(args.out))
    print(f"synthesized {len(results)} segments with {job.engine}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
