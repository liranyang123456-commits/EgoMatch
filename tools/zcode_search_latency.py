"""Idle-GPU cost of the test-time rotation search against the learned de-roll (zcode, 2026-12-11; audit).

    python tools/zcode_search_latency.py <out json> <data root> [--pairs 20]

The protocol of job 230 (latency_idle_a100.json): 20 MegaDepth-1500 and 20 ScanNet-1500 pairs, roll 60, one warm-up pass, three
timed passes, CUDA-synchronised.  Per candidate de-roll three parts are timed separately: the rotation of image B (with its depth
and validity mask, egomatch.bench.arms.deroll_pair), the matcher, the pose estimation (poselib) -- so the cost of a search with k
angles is k x (rotation + matcher + pose), against decoupler + matcher for the learned de-roll (the decoupler's own time is in
latency_idle_a100*.json of the same machine state).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomatch.bench import arms as A  # noqa: E402
from egomatch.bench import metrics as M  # noqa: E402
from egomatch.bench.matchers import Matchers  # noqa: E402
from egomatch.bench.pairs import load_pairs  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("out")
p.add_argument("data")
p.add_argument("--pairs", type=int, default=20)
p.add_argument("--roll", type=float, default=60.0)
p.add_argument("--methods", nargs="+", default=["sp_lg", "eloftr", "roma"])
p.add_argument("--grid", type=int, default=30)
args = p.parse_args()

import torch  # noqa: E402

torch.backends.cudnn.benchmark = False
out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "roll": args.roll, "grid": args.grid, "pairs": args.pairs, "search": {}}
SETS = {"megadepth1500": ("megadepth_1500", dict(step=10), "outdoor"), "scannet1500": ("scannet_1500", dict(step=10), "indoor")}
angles = list(range(0, 360, args.grid))


def sync():
    torch.cuda.synchronize()


def q(v):
    v = np.asarray(v, np.float64)
    return {"median_ms": float(np.median(v)), "mean_ms": float(np.mean(v)), "p90_ms": float(np.percentile(v, 90)), "n": int(v.size)}


for bench, (root, kw, variant) in SETS.items():
    pairs = load_pairs(bench, str(Path(args.data) / root), None, kw["step"], args.pairs, 4)
    pairs = [A.roll_pair(base, args.roll) if args.roll else base for base in pairs]
    suite = Matchers(args.methods, top_k=2048, roma_variant=variant, device="cuda")
    for m in args.methods:
        rec = {"rotate": [], "match": [], "pose": []}
        for rep in range(4):                                      # one warm-up, three timed
            for pair in pairs:
                for theta in angles:
                    sync()
                    t0 = time.perf_counter()
                    unrolled, back, valid = A.deroll_pair(pair, theta)
                    sync()
                    t1 = time.perf_counter()
                    k0, k1d = suite.match(m, unrolled.image0, unrolled.image1)
                    sync()
                    t2 = time.perf_counter()
                    keep = A.valid_at(valid, k1d)
                    M.pose_from_matches(k0[keep], A._apply(back, k1d[keep]), pair.K0, pair.K1, pair.T_0to1, estimators=("poselib",))
                    t3 = time.perf_counter()
                    if rep > 0:
                        rec["rotate"].append(1000.0 * (t1 - t0))
                        rec["match"].append(1000.0 * (t2 - t1))
                        rec["pose"].append(1000.0 * (t3 - t2))
        cell = {k: q(v) for k, v in rec.items()}
        per_candidate = np.asarray(rec["rotate"]) + np.asarray(rec["match"]) + np.asarray(rec["pose"])
        cell["candidate_total_ms"] = q(per_candidate)
        cell["search12_ms"] = q(len(angles) * per_candidate)
        cell["search4_ms"] = q(4 * per_candidate)
        out["search"][f"{bench}|{m}"] = cell
        print(bench, m, {k: round(v["median_ms"], 1) for k, v in cell.items() if isinstance(v, dict)}, flush=True)
Path(args.out).write_text(json.dumps(out, indent=1))
print(f"wrote {args.out}", flush=True)
