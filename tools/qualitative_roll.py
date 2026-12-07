"""Matches of chosen pairs without and with the de-roll, drawn for the paper (a few pairs, seconds on a CPU).

    python tools/qualitative_roll.py --bench megadepth1500 --root <data>/megadepth_1500 --step 5 --pick 12 40 --roll 90 \
        --methods sp_lg --arms raw deroll_sift deroll_model deroll_oracle --epihdec <checkpoint> --out <dir>

Every chosen pair is rolled as tools/run_bench.py rolls it (image B in place about the principal point, the ground truth
following).  Per matcher and arm the matches of the pair are drawn between the two images side by side: green where the
match lies within 3 px of the true correspondence, red where it does not, grey where the source pixel has no trustworthy
correspondence.  At most ``--max-draw`` matches are drawn, evenly over the list.  Written: <dir>/<bench>_<index>_r<roll>_
<method>_<arm>.png and <dir>/qualitative.json, the numbers of every panel (matches, MMA@3, pose error, estimated roll).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from egomatch.bench import arms as A  # noqa: E402
from egomatch.bench.arms import needs_model  # noqa: E402
from egomatch.bench.matchers import Matchers  # noqa: E402
from egomatch.bench.pairs import BENCHMARKS, load_pairs  # noqa: E402
import run_bench as RB  # noqa: E402  (dense_gt and evaluate: the same ground truth and numbers as the benchmark)

GREEN, RED, GREY = (60, 200, 60), (40, 40, 230), (200, 200, 200)                 # BGR


def correctness(k0, k1, gt, tol=3.0):
    """Per match: True / False where the source pixel has a trustworthy correspondence (``gt``), None elsewhere."""
    if gt is None or len(k0) == 0:
        return [None] * len(k0)
    uv1, reliable = gt
    k0 = np.asarray(k0, np.float64)
    h, w = reliable.shape
    x = np.clip(np.rint(k0[:, 0]), 0, w - 1).astype(int)
    y = np.clip(np.rint(k0[:, 1]), 0, h - 1).astype(int)
    inside = reliable[y, x] & (k0[:, 0] >= 0) & (k0[:, 0] < w) & (k0[:, 1] >= 0) & (k0[:, 1] < h)
    err = np.linalg.norm(np.asarray(k1, np.float64) - uv1[y, x], axis=1)
    return [None if not ins else bool(e <= tol) for ins, e in zip(inside, err)]


def draw(pair, k0, k1, ok, max_draw, text, path):
    h, w = pair.image0.shape[:2]
    canvas = cv2.cvtColor(np.concatenate([pair.image0, pair.image1], axis=1), cv2.COLOR_RGB2BGR)
    if len(k0):
        choose = np.unique(np.linspace(0, len(k0) - 1, min(max_draw, len(k0))).round().astype(int))
        for i in choose:
            a = tuple(np.round(np.asarray(k0[i], np.float64)).astype(int))
            b = tuple(np.round(np.asarray(k1[i], np.float64)).astype(int) + np.array([w, 0]))
            colour = GREY if ok[i] is None else (GREEN if ok[i] else RED)
            cv2.line(canvas, a, b, colour, 1, cv2.LINE_AA)
            cv2.circle(canvas, a, 2, colour, -1, cv2.LINE_AA)
            cv2.circle(canvas, b, 2, colour, -1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (2 * w - 1, 22), (255, 255, 255), -1)
    cv2.putText(canvas, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", choices=sorted(BENCHMARKS), required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--size", type=int, nargs=2, default=None, help="working size (H W); default the benchmark's")
    p.add_argument("--step", type=int, default=1, help="take every k-th pair")
    p.add_argument("--pick", type=int, nargs="+", required=True, help="indices of the pairs among those the step selects")
    p.add_argument("--split", default="v")
    p.add_argument("--sequences", nargs="*", default=None)
    p.add_argument("--strides", type=int, nargs="*", default=(10, 25, 45))
    p.add_argument("--per-stride", type=int, default=50)
    p.add_argument("--per-scene", type=int, default=None)
    p.add_argument("--gaps", type=int, nargs=2, default=(30, 45))
    p.add_argument("--roll", type=float, nargs="+", default=[90.0], help="camera rolls of image 1 (degrees)")
    p.add_argument("--methods", nargs="+", default=["sp_lg"])
    p.add_argument("--arms", nargs="+", default=["raw", "deroll_sift", "deroll_model", "deroll_oracle"])
    p.add_argument("--epihdec", default=None, help="trained EpiHDec checkpoint (the arms *_model need it)")
    p.add_argument("--epihdec-size", type=int, nargs=2, default=(512, 640))
    p.add_argument("--top-k", type=int, default=2048)
    p.add_argument("--max-draw", type=int, default=300)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    cv2.setNumThreads(4)

    pairs = load_pairs(args.bench, args.root, args.size, args.step, None, args.workers, split=args.split,
                       sequences=args.sequences, strides=tuple(args.strides), per_stride=args.per_stride,
                       per_scene=args.per_scene, seed=args.seed, gaps=tuple(args.gaps))
    missing = [i for i in args.pick if not 0 <= i < len(pairs)]
    if missing:
        sys.exit(f"indices outside the {len(pairs)} pairs the step selects: {missing}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runner = None
    if args.epihdec:
        from egomatch.bench.epihdec import EpiHDecRunner
        runner = EpiHDecRunner(args.epihdec, device=args.device, size=tuple(args.epihdec_size))
    suite_methods = list(args.methods)
    if {"deroll_sift", "warp_sift"} & set(args.arms) and "sift" not in suite_methods:
        suite_methods.append("sift")                 # the bootstrap arms estimate the roll from SIFT matches
    suite = Matchers(suite_methods, top_k=args.top_k, device=args.device)
    rows = []
    for index in args.pick:
        base = pairs[index]
        for roll in args.roll:
            pair = A.roll_pair(base, roll) if roll else base
            gt, priors = RB.dense_gt(pair), A.Priors(pair, np.random.default_rng([args.seed, index, int(roll * 10)]))
            est = None
            if runner is not None and any(needs_model(a) for a in args.arms):
                est = runner.run(pair, roll)
            for method in args.methods:
                for arm in args.arms:
                    if needs_model(arm) and est is None:
                        print(f"{pair.name} roll {roll:g}: no decoupler for arm {arm} -- skipped", flush=True)
                        continue
                    k0, k1 = A.run_arm(suite, method, arm, pair, roll, priors, est)
                    k0, k1 = np.asarray(k0, np.float64).reshape(-1, 2), np.asarray(k1, np.float64).reshape(-1, 2)
                    numbers = RB.evaluate(pair, k0, k1, gt, ("poselib",))
                    ok = correctness(k0, k1, gt)
                    name = f"{args.bench}_{index}_r{roll:g}_{method}_{arm}.png"
                    draw(pair, k0, k1, ok, args.max_draw,
                         f"{method} {arm}: {len(k0)} matches, MMA@3 {100 * numbers.get('mma@3', float('nan')):.0f} %, "
                         f"pose err {numbers.get('pose_err_poselib', float('nan')):.1f} deg", out / name)
                    rows.append({"bench": args.bench, "index": index, "pair": pair.name, "roll": roll, "method": method,
                                 "arm": arm, "file": name, "est_roll": None if est is None else est.get("roll"),
                                 **{k: numbers.get(k) for k in ("n", "mma@3", "pose_err_poselib")}})
                    r = rows[-1]
                    print(f"{pair.name} roll {roll:g} {method} {arm}: n {r['n']}, MMA@3 {r['mma@3']}, pose err "
                          f"{r['pose_err_poselib']}, est roll {r['est_roll']} -> {name}", flush=True)
    path = out / "qualitative.json"                                 # per benchmark: a later run replaces its own panels only
    old = json.loads(path.read_text()) if path.is_file() else {"config": {}, "panels": []}
    panels = [r for r in old["panels"] if r["bench"] != args.bench] + rows
    path.write_text(json.dumps({"config": old["config"] | {args.bench: vars(args)}, "panels": panels}, indent=1, default=str))


if __name__ == "__main__":
    main()
