"""Selective de-roll, scored offline from the records of a finished benchmark run.

``deroll_model`` de-rolls every pair with the roll the EpiHDec reports.  A matcher copes with a small roll on its own, so
de-rolling an un-rotated pair only pays the resampling (and a wrong estimate).  This probe scores the rule "de-roll only
when |estimated roll| >= T" for several T without running a model: the gated arm is the ``deroll_model`` record of a pair
when the rule fires and its ``raw`` record otherwise.  Both are in the ``records.jsonl`` of tools/run_bench.py.

    python probes/gated_deroll.py results/decoupler/<run> [more runs] [--thresholds 5 10 15 20 30]

The numbers are those of the checkpoint that produced the records: a diagnostic of the rule, not a new benchmark.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from run_bench import aggregate, headline  # noqa: E402


def load(path: Path) -> dict:
    """{(roll, pair, method, arm): record} of one records.jsonl (the last record of a key wins, as in the runner).  The
    decoupler's own numbers are dropped: only the ``*_model`` records carry them, and a gated cell mixes arms."""
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[(float(r["roll"]), r["pair"], r["method"], r["arm"])] = \
                    {k: v for k, v in r.items() if not k.startswith("dec_") and k != "est_roll"} | {"est_roll": r.get("est_roll")}
    return out


def score(records: dict, thresholds: list[float]) -> dict:
    """Per (roll, method): raw, the full de-roll and the gated de-roll at every threshold, over the pairs whose ``raw``
    and ``deroll_model`` records both exist without error."""
    by_pair = defaultdict(dict)
    for (roll, pair, method, arm), r in records.items():
        by_pair[(roll, method)][(pair, arm)] = r
    out = {}
    for (roll, method), recs in sorted(by_pair.items()):
        both = []
        for (pair, arm), deroll in recs.items():
            raw = recs.get((pair, "raw"))
            if arm == "deroll_model" and raw is not None and "est_roll" in deroll \
                    and "error" not in deroll and "error" not in raw:
                both.append((raw, deroll, abs(float(deroll["est_roll"]))))
        if not both:
            continue
        est = sorted(e for _, _, e in both)
        row = {"pairs": len(both), "raw": aggregate([r for r, _, _ in both]), "full": aggregate([d for _, d, _ in both]),
               "abs_med": est[len(est) // 2], "abs_p90": est[int(0.9 * (len(est) - 1))], "gated": {}}
        for t in thresholds:
            fired = [e >= t for _, _, e in both]
            row["gated"][t] = (sum(fired) / len(fired),
                               aggregate([d if on else r for (r, d, _), on in zip(both, fired)]))
        out[(roll, method)] = row
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--thresholds", nargs="+", type=float, default=[5.0, 10.0, 15.0, 20.0, 30.0])
    args = p.parse_args(argv)
    for run in args.runs:
        for path in sorted(set(run.rglob("records.jsonl"))):
            table = score(load(path), args.thresholds)
            if not table:
                continue
            first = next(iter(table.values()))["raw"]
            cell = "AUC@5 pose" if "auc_poselib" in first else ("homography correct@3 %" if "correct@3" in first else "MMA@3 %")
            print(f"\n=== {run.name}/{path.parent.name}  (cell = {cell}; n = pairs with both arms; est = |estimated roll| in degrees)")
            print(f"{'method':12s} {'roll':>4s} {'n':>4s} {'med':>6s} {'p90':>6s} {'raw':>7s} {'all':>7s}"
                  + "".join(f"  >= {t:>3g} (fired)" for t in args.thresholds))
            for (roll, method), row in table.items():
                cells = "".join(f"  {headline(g):6.2f} ({100 * f:3.0f}%)" for f, g in row["gated"].values())
                print(f"{method:12s} {roll:4.0f} {row['pairs']:4d} {row['abs_med']:6.1f} {row['abs_p90']:6.1f} "
                      f"{headline(row['raw']):7.2f} {headline(row['full']):7.2f}{cells}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
