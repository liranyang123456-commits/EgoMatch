"""Test-time rotation search: a training-free alternative to a learned de-roll (zcode, 2026-12-10; audit tool, it changes
no file of the paper's pipeline).

    python tools/zcode_roll_search.py --bench scannet1500 --root <data>/scannet_1500 --step 10 --roma-variant indoor \\
        --roll 60 --grid 30 --methods sp_lg eloftr roma --out <results>/bench/search_sn_r60
    python tools/zcode_roll_search.py --bench hpatches --root <data>/hpatches/extracted --split all --step 8 --roll 60 90 \\
        --methods sp_lg eloftr roma --out <results>/bench/search_hp            (planar pairs: homography, corner error)
    python tools/zcode_roll_search.py --bench tum --root <data>/tum_rgbd --sequences freiburg2_desk --strides 5 --per-stride 0 \\
        --roll 60 --grid 30 --methods sp_lg eloftr --out <results>/bench/searchtraj_desk_r60
        followed by tools/traj_bench.py --records <out>/records.jsonl --root <data>/tum_rgbd   (trajectories of the search)

For every pair and roll, image B is de-rolled by every angle of a fixed grid (0, step, ..., 360 - step); the matcher runs
after each de-roll exactly as the ``deroll_oracle`` arm of run_bench.py does it (egomatch.bench.arms._deroll: un-roll,
match, carry the matches back into the given pair) and the pose -- on planar pairs the homography -- is estimated in the
given pixels (the ground truth of the rolled pair).  A test-time rule then keeps the de-roll whose matching has the most
RANSAC inliers; no ground truth enters the rule.

``--refine STEP RADIUS`` adds a second level around the angle the grid picked: STEP degrees apart out to RADIUS degrees,
re-centred while the best angle sits on the edge of the window (``--refine-passes``), so that a coarse grid reaches a roll
that lies between its candidates.

Files: ``<out>/search.jsonl`` holds one line per (roll, pair, method) with the numbers of every candidate (its angle is
the key: matches, inliers, pose error or corner error, the estimated pose ``R`` / ``t``, the level it was evaluated at);
``<out>/records.jsonl`` holds the same in the record format of run_bench.py, one record per arm -- ``raw`` (the 0 deg
candidate), ``exact`` (the candidate equal to the roll, when it was evaluated; an oracle), ``search_coarse`` (the rule over
the grid alone) and ``search`` (the rule over every candidate), each with ``est_R`` / ``est_t`` for tools/traj_bench.py
and ``theta``, the angle kept; ``<out>/summary.json`` the aggregates:

    raw / exact / rule / coarse_rule / oracle    AUC@5 (pose error in degrees; corner error in pixels on planar pairs) and success
    rule       per pair the candidate with the most inliers (ties: the one evaluated first)
    oracle     per pair the candidate with the smallest error -- the ceiling of any rule, NOT a method
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomatch.bench import arms as A  # noqa: E402
from egomatch.bench import metrics as M  # noqa: E402
from egomatch.bench.gpu_memory import guarded, load_with_room, transient_mib, vram_need_mib  # noqa: E402
from egomatch.bench.matchers import Matchers  # noqa: E402
from egomatch.bench.pairs import BENCHMARKS, load_pairs  # noqa: E402

INDOOR = ("scannet1500", "tum", "7scenes", "egodeform", "scared", "bonn", "stereomis")     # as tools/run_bench.py


trap = getattr(np, "trapezoid", None) or np.trapz          # the cloud's numpy has no trapezoid


def auc(errors, thr):
    """Area under the recall / error curve up to ``thr`` (percent); errors that are None or not finite count as failures."""
    e = np.sort(np.asarray([x for x in errors if x is not None and np.isfinite(x)], np.float64))
    n = len(errors)
    if n == 0:
        return float("nan")
    recall = np.arange(1, e.size + 1) / n if e.size else np.zeros(0)
    e, recall = np.r_[0.0, e], np.r_[0.0, recall]
    last = int(np.searchsorted(e, thr, side="right"))
    return float(trap(np.r_[recall[:last], recall[last - 1]], np.r_[e[:last], thr]) / thr * 100.0)


def success(errors, thr):
    return float(np.mean([x is not None and np.isfinite(x) and x <= thr for x in errors])) if len(errors) else float("nan")


def candidate(suite, method, pair, theta, planar):
    """Numbers of one de-roll: matches carried back into the given pair, pose (or homography) in the given pixels."""
    k0, k1 = A._deroll(suite, method, pair, theta)
    c = {"n": int(len(k0)), "ms": float(suite.last_ms)}
    if planar:
        h, w = pair.image0.shape[:2]
        H, n_inl = M.estimate_homography(k0, k1, return_inliers=True)
        err = float("inf") if H is None else M.homography_error(H, pair.H_0to1, h, w)
        c.update({"inliers": int(n_inl), "corner_err": None if not np.isfinite(err) else float(err)})
    else:
        m = M.pose_from_matches(k0, k1, pair.K0, pair.K1, pair.T_0to1, estimators=("poselib",), raw=True)
        c.update({"inliers": int(m.get("inliers_poselib", 0) or 0), "pose_err": float(m.get("pose_err_poselib", 90.0)),
                  "rot_err": float(m.get("rot_err_poselib", 90.0)), "t_err": float(m.get("t_err_poselib", 90.0))})
        if "est_R" in m:
            c["R"], c["t"] = m["est_R"], m["est_t"]
    return c


def record(roll, pair_name, method, arm, index, c, theta, runs, planar, picked=None):
    """A run_bench-style record of one kept candidate (tools/traj_bench.py reads ``est_R`` / ``est_t``)."""
    r = {"roll": roll, "pair": pair_name, "method": method, "arm": arm, "index": index, "n": c["n"],
         "theta": float(theta), "runs": runs, "ms": float(c.get("ms", 0.0))}
    if planar:
        err = c.get("corner_err")
        r.update({"h_inliers": int(c["inliers"]), "corner_err": err} | (M.homography_metrics(float("inf") if err is None else err)))
    else:
        r.update({"inliers_poselib": int(c["inliers"]), "pose_err_poselib": c["pose_err"], "rot_err_poselib": c["rot_err"],
                  "t_err_poselib": c["t_err"]})
        if "R" in c:
            r["est_R"], r["est_t"] = c["R"], c["t"]                  # absent when no pose was estimated: the tracker coasts
    if picked is not None:
        r["picked"] = picked
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", choices=sorted(BENCHMARKS), required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--size", type=int, nargs=2, default=None)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--max-pairs", type=int, default=None)
    p.add_argument("--split", default="v")
    p.add_argument("--sequences", nargs="*", default=None)
    p.add_argument("--calib", default=None, help="stereomis: the full release holding <P1|P2_k|P3>/StereoCalibration.ini")
    p.add_argument("--strides", type=int, nargs="*", default=(10, 25, 45))
    p.add_argument("--per-stride", type=int, default=50)
    p.add_argument("--per-scene", type=int, default=None)
    p.add_argument("--gaps", type=int, nargs=2, default=(30, 45))
    p.add_argument("--methods", nargs="+", default=["sp_lg", "eloftr", "roma"])
    p.add_argument("--roll", type=float, nargs="+", required=True)
    p.add_argument("--grid", type=int, default=30, help="step of the candidate grid in degrees")
    p.add_argument("--offset", type=float, default=0.0,
                   help="first angle of the grid: 0 puts the benchmark rolls 30/60/90/180 on the grid (best case), "
                        "15 leaves every roll 15 deg off the nearest candidate (worst case of a 30 deg grid)")
    p.add_argument("--refine", type=int, nargs=2, default=None, metavar=("STEP", "RADIUS"),
                   help="second level around the angle the grid kept: STEP degrees apart out to RADIUS degrees")
    p.add_argument("--refine-passes", type=int, default=2, help="how often the second level may be re-centred on a new best angle")
    p.add_argument("--top-k", type=int, default=2048)
    p.add_argument("--roma-variant", default="auto", choices=["auto", "outdoor", "indoor"])
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=10)
    args = p.parse_args()
    if "EGOMATCH_CPU_THREADS" in os.environ:                       # the light lanes of the cloud queue leave the cores to other jobs
        import torch
        torch.set_num_threads(int(os.environ["EGOMATCH_CPU_THREADS"]))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    variant = args.roma_variant if args.roma_variant != "auto" else ("indoor" if args.bench in INDOOR else "outdoor")
    pairs = load_pairs(args.bench, args.root, args.size, args.step, args.max_pairs, args.workers, split=args.split, sequences=args.sequences,
                       strides=tuple(args.strides), per_stride=args.per_stride, per_scene=args.per_scene, seed=args.seed, gaps=tuple(args.gaps),
                       calib_root=args.calib)
    if not pairs:
        sys.exit("no pairs loaded")
    if 360 % args.grid:
        sys.exit("--grid must divide 360")
    if args.refine and (args.refine[1] % args.refine[0] or args.refine[1] >= args.grid or args.refine[0] < 1):
        sys.exit("--refine wants STEP and RADIUS with STEP dividing RADIUS and RADIUS smaller than the grid")
    grid = [(args.offset + k * args.grid) % 360 for k in range(360 // args.grid)]
    planar = pairs[0].T_0to1 is None and pairs[0].H_0to1 is not None
    print(f"{len(pairs)} pairs of {args.bench} at {pairs[0].shape}, methods {args.methods}, rolls {args.roll}, grid {grid}, "
          f"refine {args.refine}, {'homography' if planar else 'pose'}", flush=True)
    config = vars(args) | {"roma_variant": variant, "size": list(pairs[0].shape), "grid": grid, "metric": "corner_err" if planar else "pose_err"}
    (out / "meta.json").write_text(json.dumps(config, default=str))

    path = out / "search.jsonl"
    done, recs = set(), []
    if path.exists():
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add((float(r["roll"]), r["pair"], r["method"]))
            recs.append(r)
        print(f"resuming: {len(done)} lines already in {path}", flush=True)
    if args.device.startswith("cuda"):                       # the shared card first needs room (measured 2026-12-11: 1.4-3.2 GB for one
        suite = load_with_room(lambda: Matchers(args.methods, top_k=args.top_k, roma_variant=variant, device=args.device),   # 1.4-3.2 GB light searches,
                               vram_need_mib(args.methods, pairs[0].shape), name=out.name, log=lambda s: print(s, flush=True))  # 10.3 GB the dense one

    else:
        suite = Matchers(args.methods, top_k=args.top_k, roma_variant=variant, device=args.device)
    key_of = lambda theta: f"{theta % 360:g}"  # noqa: E731
    n_new, t_start = 0, time.time()
    with open(path, "a") as sink:
        for roll in args.roll:
            for index, base in enumerate(pairs):
                pair = A.roll_pair(base, roll) if roll else base
                for method in args.methods:
                    if (roll, pair.name, method) in done:
                        continue
                    rec = {"roll": roll, "pair": pair.name, "method": method, "index": index, "cands": {}, "order": []}
                    cands, order = rec["cands"], rec["order"]

                    def evaluate(theta, level):
                        theta = float(theta) % 360.0
                        k = key_of(theta)
                        if k not in cands:
                            # a shared card that is full for a moment: wait for room, try again (no error record)
                            cands[k] = guarded(lambda: candidate(suite, method, pair, theta, planar), transient_mib(method), name=f"{out.name}-{method}") \
                                | {"level": level, "theta": theta}
                            order.append(k)

                    try:
                        for theta in grid:
                            evaluate(theta, 1)
                        if args.refine:
                            step, radius = args.refine
                            for _ in range(max(1, args.refine_passes)):
                                best = order[int(np.argmax([cands[k]["inliers"] for k in order]))]
                                window = [float(best) + s * step for s in range(-radius // step, radius // step + 1) if s != 0]
                                todo = [t for t in window if key_of(t) not in cands]
                                if not todo:
                                    break
                                for theta in todo:
                                    evaluate(theta, 2)
                                new = order[int(np.argmax([cands[k]["inliers"] for k in order]))]
                                if key_of(abs(float(new) - float(best))) != key_of(radius):      # the best left the edge of the window
                                    break
                    except Exception as error:  # noqa: BLE001
                        if "out of memory" in str(error).lower():
                            import torch
                            torch.cuda.empty_cache()
                        rec["error"] = f"{type(error).__name__}: {error}"[:300]
                    sink.write(json.dumps(rec) + "\n")
                    sink.flush()
                    recs.append(rec)
                    n_new += 1
                if (index + 1) % args.log_every == 0 or index == len(pairs) - 1:
                    print(f"roll {roll:g}: {index + 1}/{len(pairs)} pairs, {n_new} new lines, {time.time() - t_start:.0f} s", flush=True)

    # records in the format of run_bench.py, one per arm, from the complete lines
    lines = []
    for r in recs:
        if "error" in r or not r.get("order"):
            continue
        order, cands = r["order"], r["cands"]
        inl = [cands[k]["inliers"] for k in order]
        i_rule = int(np.argmax(inl))                                     # the first maximum: the coarse grid, then the smaller angle
        n_coarse = sum(1 for k in order if cands[k]["level"] == 1)
        arms = [("search", order[i_rule])]
        if n_coarse < len(order):
            arms.append(("search_coarse", order[int(np.argmax(inl[:n_coarse]))]))
        if key_of(0.0) in cands:
            arms.append(("raw", key_of(0.0)))
        if key_of(r["roll"]) in cands:
            arms.append(("exact", key_of(r["roll"])))
        for arm, k in arms:
            lines.append(record(r["roll"], r["pair"], r["method"], arm, r["index"], cands[k], cands[k]["theta"], len(order), planar))
    with open(out / "records.jsonl", "w") as sink:
        for line in lines:
            sink.write(json.dumps(line) + "\n")

    summary = {}
    err_of = lambda c: c.get("corner_err") if planar else c.get("pose_err")  # noqa: E731
    for roll in args.roll:
        for method in args.methods:
            rows = [r for r in recs if float(r["roll"]) == roll and r["method"] == method and r.get("order") and "error" not in r]
            if not rows:
                continue
            order = [r["order"] for r in rows]
            n_coarse = [sum(1 for k in o if r["cands"][k]["level"] == 1) for o, r in zip(order, rows)]
            inl = [np.array([r["cands"][k]["inliers"] for k in o], np.float64) for o, r in zip(order, rows)]
            err = [np.array([np.nan if err_of(r["cands"][k]) is None else err_of(r["cands"][k]) for k in o], np.float64) for o, r in zip(order, rows)]
            pick = lambda a: [e[i] for e, i in zip(err, a)]  # noqa: E731
            i_rule = [int(x.argmax()) for x in inl]
            i_coarse = [int(x[:n].argmax()) for x, n in zip(inl, n_coarse)]
            i_oracle = [int(np.nanargmin(np.where(np.isfinite(x), x, np.inf))) for x in err]
            i_exact = [o.index(key_of(roll)) if key_of(roll) in o else None for o in order]
            exact_err = [e[i] for e, i in zip(err, i_exact) if i is not None]
            i_raw = [o.index(key_of(0.0)) if key_of(0.0) in o else None for o in order]
            raw_err = [e[i] for e, i in zip(err, i_raw) if i is not None]
            runs = np.array([len(o) for o in order])
            chosen = [float(rows[r]["cands"][o[i]]["theta"]) for r, (o, i) in zip(range(len(rows)), zip(order, i_rule))]
            off = lambda theta: abs(((theta - roll + 180.0) % 360.0) - 180.0)  # noqa: E731
            cell = {
                "pairs": len(rows), "errors": sum(1 for r in recs if float(r["roll"]) == roll and r["method"] == method and "error" in r),
                "metric": "corner_err" if planar else "pose_err", "threshold": 5.0,
                "raw_auc5": auc(raw_err, 5.0) if raw_err else float("nan"), "raw_success5": success(raw_err, 5.0) if raw_err else float("nan"),
                "exact_pairs": len(exact_err), "exact_auc5": auc(exact_err, 5.0) if exact_err else float("nan"),
                "exact_success5": success(exact_err, 5.0) if exact_err else float("nan"),
                "coarse_auc5": auc(pick(i_coarse), 5.0) if any(n < len(o) for n, o in zip(n_coarse, order)) else float("nan"),
                "coarse_success5": success(pick(i_coarse), 5.0) if any(n < len(o) for n, o in zip(n_coarse, order)) else float("nan"),
                "rule_auc5": auc(pick(i_rule), 5.0), "rule_success5": success(pick(i_rule), 5.0),
                "oracle_auc5": auc(pick(i_oracle), 5.0),
                "rule_is_exact": float(np.mean([abs(off(c) - off(roll)) < 1e-6 for c in chosen])) if all(i is not None for i in i_exact) else float("nan"),
                "rule_off_by_deg": {f"{a:g}": int(c) for a, c in zip(*np.unique([off(c) for c in chosen], return_counts=True))},
                "matcher_runs_per_pair": float(runs.mean()), "matcher_runs_max": int(runs.max()),
                "ms_mean": float(np.mean([r["cands"][k]["ms"] for r, o in zip(rows, order) for k in o])),
            }
            summary[f"{roll:g} | {method}"] = cell
            print(f"roll {roll:g} {method:7s} n={len(rows)}: raw {cell['raw_auc5']:5.1f} | exact {cell['exact_auc5']:5.1f} ({cell['exact_pairs']} pairs) | "
                  f"coarse {cell['coarse_auc5']:5.1f} | rule {cell['rule_auc5']:5.1f} (success@5 {100 * cell['rule_success5']:4.1f} %) | "
                  f"oracle {cell['oracle_auc5']:5.1f} | {cell['matcher_runs_per_pair']:.1f} matcher runs per pair, {cell['ms_mean']:.0f} ms each", flush=True)
    (out / "summary.json").write_text(json.dumps({"config": config, "summary": summary}, indent=1, default=str))
    print(f"\nwrote {path} ({len(recs)} lines), {out / 'records.jsonl'} ({len(lines)} records) and {out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
