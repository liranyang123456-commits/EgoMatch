"""Compact table of the model-arm benchmarks written by cloud/13_bench_decoupler.sh (one run = one checkpoint).

    python tools/decoupler_table.py /data/egomatch_work/results/decoupler                 # every run, side by side
    python tools/decoupler_table.py /data/egomatch_work/results/decoupler --bench scannet1500 --roll 0 --methods sp_lg

Reads <root>/<run>/<bench>/summary.json.  Per run, benchmark, roll, method and arm: the headline of the cell (pose
AUC@5, or homography accuracy on HPatches), MMA@3, the mean number of matches, and the decoupler's own rotation error
/ ego-flow EPE / gate of the records of the cell.  Cells come from summary.json, so a benchmark that is still
running shows what is there so far.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ARMS = ("raw", "deroll_model", "warp_model", "bias_model", "bias_model_iso", "bias_model_nogate")


def cell(agg):
    if "auc_poselib" in agg:
        head = agg["auc_poselib"]["auc@5"]
    elif "correct@3" in agg:
        head = 100.0 * agg["correct@3"]
    else:
        head = float("nan")
    return head


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--runs", nargs="*", default=None)
    p.add_argument("--bench", nargs="*", default=None)
    p.add_argument("--roll", type=float, nargs="*", default=None)
    p.add_argument("--methods", nargs="*", default=None)
    p.add_argument("--arms", nargs="*", default=list(ARMS))
    p.add_argument("--out", default=None, help="also write the table to this markdown file")
    args = p.parse_args()
    root = Path(args.root)
    runs = sorted(d.name for d in root.iterdir() if d.is_dir()) if args.runs is None else list(args.runs)
    lines = []
    for bench in args.bench or ["scannet1500", "megadepth1500", "hpatches", "tum"]:
        found = False
        for run in runs:
            path = root / run / bench / "summary.json"
            if not path.exists():
                continue
            summary = json.load(open(path))["summary"]
            keys = sorted(k.split(" | ") for k in summary)
            for group, roll, method, arm in keys:
                if group != "all" or (args.roll is not None and float(roll) not in args.roll) or \
                        (args.methods is not None and method not in args.methods) or arm not in args.arms:
                    continue
                if not found:
                    lines.append(f"\n### {bench}")
                    lines.append("| run | roll | method | arm | AUC@5 / H@3 | MMA@3 % | matches | dec rot deg | dec EPE px | gate | errors/pairs |")
                    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
                    found = True
                agg = summary[f"{group} | {roll} | {method} | {arm}"]
                lines.append(f"| {run} | {float(roll):g} | {method} | {arm} | {cell(agg):.1f} | {100 * agg.get('mma@3', float('nan')):.1f} | "
                             f"{agg.get('n_mean', 0):.0f} | {agg.get('dec_rot_err', float('nan')):.2f} | {agg.get('dec_epe', float('nan')):.2f} | "
                             f"{agg.get('dec_gate', float('nan')):.2f} | {agg.get('errors', 0)}/{agg.get('pairs', 0)} |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
