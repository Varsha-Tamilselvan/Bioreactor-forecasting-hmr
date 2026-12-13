"""Demo on SYNTHETIC data shaped like your export (decimal run times, run hours, double readings,
titer blank until day 5-8, 8-14 day batches). Writes demo_runs.csv, then runs the exact same
pipeline you will run on your own file.

    python scripts/run_demo.py --jobs 4              # ~ a few minutes
    python scripts/run_demo.py --jobs 4 --fast       # ~ 1-2 minutes

Open outputs/demo_runs.csv to see the layout your CSV needs.
"""
import argparse
import os

import run_csv
from hmr_forecast import make_realistic_bioreactor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "demo_runs.csv")
    make_realistic_bioreactor(a.batches, seed=0).to_csv(path, index=False)
    argv = ["--csv", path, "--batch-col", "batch_id", "--time-col", "run_hours",
            "--features", "temperature", "ph", "ammonia", "lactate", "--targets", "mab_titer", "viability",
            "--bin-width", "24", "--leading-fill", "mab_titer=0", "--indicators", "mab_titer",
            "--phase-mode", "column", "--phase-col", "planned_hours",
            "--bounds", '{"viability": [0, 100], "mab_titer": [0, null]}',
            "--horizon", "3", "--jobs", str(a.jobs), "--out", a.out]
    run_csv.main(argv + (["--fast"] if a.fast else []))


if __name__ == "__main__":
    main()
