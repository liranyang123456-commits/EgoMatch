"""Check that a benchmark run holds a method on every pair without an error, and fail when it does not, so that a job
cannot pass silently: the evaluation of an external matcher had stopped on a corrupt export file after 18 of 1500
pairs and the job had gone on.

    python tools/bench_check.py --run <results>/bench/scannet1500_ext --method mast3r --pairs 1500     every arm of one method
    python tools/bench_check.py --run <results>/bench/scannet1500_raw --all --pairs 1500                 the raw arm of every method

Exit status 1 when a checked method misses pairs or has errors, or is not in the run at all.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="a results directory of run_bench.py / bench_import.py (summary.json)")
    p.add_argument("--method", default=None, help="the method to check (default with --all: every method of the run)")
    p.add_argument("--all", action="store_true")
    p.add_argument("--arm", default=None, help="only this arm (default: every arm at roll 0)")
    p.add_argument("--pairs", type=int, required=True, help="pairs the run must hold")
    args = p.parse_args()
    run = Path(args.run)
    if not (run / "summary.json").is_file():
        sys.exit(f"{run}: no summary.json")
    summary = json.load(open(run / "summary.json"))["summary"]
    arm = args.arm or (None if args.method else "raw")                             # every arm of one method, or the raw arm of all
    checked = failed = 0
    for key, cell in summary.items():
        parts = [s.strip() for s in key.split("|")]
        if parts[0] != "all" or float(parts[1]) != 0.0:
            continue
        if (args.method and parts[2] != args.method) or (arm is not None and parts[3] != arm):
            continue
        checked += 1
        ok = cell.get("pairs") == args.pairs and cell.get("errors", 0) == 0
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {run.name}: {parts[2]:14s} {parts[3]:12s} pairs {cell.get('pairs')} of {args.pairs}, "
              f"errors {cell.get('errors', 0)}")
    if not checked:
        sys.exit(f"{run.name}: method {args.method!r} is not in the run")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
