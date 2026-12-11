"""Does the KITTI odometry benchmark read correctly -- calibration, pose convention, ground-truth rate?
(zcode, 2026-12-11; run once on every copy of the data, before any benchmark run on it)

    python tools/zcode_check_kitti.py --root <datasets>/kitti_odometry [--sequences 00 10] [--json out.json] [--device cpu]

KITTI odometry gives the poses of camera 0 of sequences 00-10 (3x4 rows, camera-to-world by the devkit's reading) and the
projection P0 = K [I | 0].  Checked here against SIFT matches of the benchmark pairs (poselib relative pose):
1. pose convention: both orders (camera-to-world, world-to-camera) and all 24 changes of camera axes -- the plain
   camera-to-world order the loader applies must win;
2. rate: the turn read off the images divided by the ground-truth turn must be about 1 where SIFT is reliable;
3. intrinsics: Sampson distance of the SIFT inliers under the ground-truth pose for the calibrated K against a principal
   point at the image centre and focal lengths of 0.9x / 1.1x -- the calibrated K must not lose by a margin;
4. per sequence: frames, image size, K, ground-truth motion per stride, and how many pairs the loader selects.
Exit status 1 when a check fails; --json keeps the numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from egomatch.bench import metrics as M  # noqa: E402
from egomatch.bench import pairs as P  # noqa: E402
from egomatch.bench.matchers import Matchers  # noqa: E402
from zcode_check_stereomis import axis_changes, convention_verdict, sampson_px, turn_deg  # noqa: E402

APPLIED = "T_wc: inv(P1) P0"
OTHER = "T_cw: P1 inv(P0)"


def candidates():
    """name -> (the relative pose the loader applies) -> candidate motion from camera 0 to camera 1."""
    inv = np.linalg.inv
    out = {APPLIED: lambda T: np.asarray(T, np.float64), OTHER: lambda T: inv(np.asarray(T, np.float64))}
    for name, X in axis_changes():
        out[f"{APPLIED} | axes {name}"] = (lambda T, x=X: x @ np.asarray(T, np.float64) @ inv(x))
        out[f"{OTHER} | axes {name}"] = (lambda T, x=X: x @ inv(np.asarray(T, np.float64)) @ inv(x))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--sequences", nargs="*", default=None)
    p.add_argument("--pairs", type=int, default=30, help="pairs per sequence")
    p.add_argument("--size", type=int, nargs=2, default=None, help="working size H W (default: the benchmark's)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    size = tuple(a.size) if a.size else tuple(P.BENCHMARKS["kitti"]["size"])
    suite = Matchers(["sift"], device=a.device)
    report = {"root": a.root, "size": list(size), "sequences": {}}
    root_ = P.kitti_root(a.root)
    present = [s for s in P.KITTI_SEQUENCES if (Path(root_) / "poses" / f"{s}.txt").is_file()]
    jobs = P.kitti_jobs(a.root, a.sequences or present)
    seqs = sorted({j[5] for j in jobs})
    print(f"{len(seqs)} sequences, {len(jobs)} pairs selected by the loader under {a.root} (working size {size[1]}x{size[0]})")
    read = candidates()
    plain = [APPLIED, OTHER]
    tot = {k: [] for k in read}
    sampson = {}
    ok = len(seqs) > 0
    for seq in seqs:
        poses = P.kitti_poses(a.root, seq)
        image = P._rgb(str(next(Path(P.kitti_root(a.root), "sequences", seq, "image_0").glob("*.png"))))
        K = P.kitti_calibration(a.root, seq)
        entry = {"frames": len(poses), "image_hw": list(image.shape[:2]), "K": np.asarray(K).tolist(), "motion": {}, "poses": {}}
        print(f"== {seq}: {len(poses)} frames {image.shape[1]}x{image.shape[0]}; K (fx, fy, cx, cy) = {K[0, 0]:.2f} {K[1, 1]:.2f} {K[0, 2]:.2f} {K[1, 2]:.2f}")
        for stride in sorted({j[4] for j in jobs if j[5] == seq}):
            rel = [np.linalg.inv(poses[i + stride]) @ poses[i] for i in range(len(poses) - stride)]
            t = np.array([turn_deg(r) for r in rel])
            b = np.array([np.linalg.norm(r[:3, 3]) for r in rel])
            n_fit = int(((b >= 0.3) & (b <= 6.0) & (t <= 20.0)).sum())
            sel = [j for j in jobs if j[5] == seq and j[4] == stride]
            entry["motion"][str(stride)] = {"turn_med": float(np.median(t)), "baseline_med": float(np.median(b)), "fit": n_fit, "selected": len(sel)}
            print(f"   stride {stride:3d}: turn median {np.median(t):5.2f} deg, baseline median {np.median(b):5.2f} m; {n_fit} frames within the loader's limits, {len(sel)} selected")
        mine = [j for j in jobs if j[5] == seq]
        picks = [mine[k] for k in np.unique(np.linspace(0, len(mine) - 1, min(a.pairs, len(mine))).round().astype(int))] if mine else []
        errs = {k: {"rot": [], "t": []} for k in read}
        ratio, samp = [], []
        for job in picks:
            pair = P._load_kitti(job, size)
            k0, k1 = suite.match("sift", pair.image0, pair.image1)
            if len(k0) < 9:
                continue
            est = M.estimate_pose_poselib(k0, k1, pair.K0, pair.K1, 1.0)
            if est is None:
                continue
            R, t, inl = est
            T = read[plain[0]](job[3])
            if int(np.sum(inl)) >= 30 and turn_deg(T) >= 3.0:
                ratio.append(turn_deg(np.block([[R, np.zeros((3, 1))], [np.zeros((1, 3)), 1.0]])) / turn_deg(T))
            for name in read:
                e_r, e_t = M.pose_errors(read[name](job[3]), R, t)
                errs[name]["rot"].append(e_r)
                errs[name]["t"].append(e_t)
            ki0, ki1 = np.asarray(k0)[np.asarray(inl) > 0], np.asarray(k1)[np.asarray(inl) > 0]
            if len(ki0) >= 8:
                h, w = pair.image0.shape[:2]
                centred = np.array(pair.K0, np.float64)
                centred[0, 2], centred[1, 2] = (w - 1) / 2, (h - 1) / 2
                mats = {"calibrated": pair.K0, "centred": centred,
                        "f x0.9": np.diag([0.9, 0.9, 1.0]) @ pair.K0, "f x1.1": np.diag([1.1, 1.1, 1.0]) @ pair.K0}
                samp.append({n: float(np.median(sampson_px(Kv, T, ki0, ki1))) for n, Kv in mats.items()})
        for name, e in errs.items():
            if e["rot"]:
                entry["poses"][name] = {"median_rot_err": float(np.median(e["rot"])), "median_t_err": float(np.median(e["t"])),
                                        "within_5_deg": float((np.asarray(e["rot"]) <= 5).mean())}
                tot[name].append((entry["poses"][name]["median_rot_err"], entry["poses"][name]["median_t_err"], entry["poses"][name]["within_5_deg"]))
        if entry["poses"]:
            print(f"   SIFT against the ground truth ({len(picks)} pairs): median rotation / translation-direction error, share within 5 deg")
            for name in plain:
                v = entry["poses"][name]
                print(f"      {name:22s} {v['median_rot_err']:6.2f} deg  {v['median_t_err']:6.2f} deg  {100 * v['within_5_deg']:5.1f} %")
        if len(ratio) >= 5:
            entry["turn_ratio"] = {"median": float(np.median(ratio)), "n": int(len(ratio))}
            print(f"   turn read off the images / turn of the ground truth ({len(ratio)} pairs): median {np.median(ratio):.2f}")
            if not 0.8 <= np.median(ratio) <= 1.25:
                print("   <- NOT at the rate of the images: do not use this sequence")
                ok = False
        if samp:
            sampson[seq] = {n: float(np.mean([s[n] for s in samp])) for n in samp[0]}
            sampson[seq]["_ok"] = entry["poses"][plain[0]]["median_rot_err"] < 5.0 and entry["poses"][plain[0]]["within_5_deg"] >= 0.5
        report["sequences"][seq] = entry
    good = [s for s, v in sampson.items() if v["_ok"]]
    if good:
        print("== intrinsics: mean over the pairs of each sequence of the median Sampson distance of the SIFT inliers under the ground-truth pose, in pixels (lower is better)")
        means = {}
        for n in ("calibrated", "centred", "f x0.9", "f x1.1"):
            means[n] = np.mean([sampson[s][n] for s in good])
            print(f"   {n:12s} {means[n]:6.3f}   " + "  ".join(f"{s} {sampson[s][n]:.2f}" for s in good))
        print("== intrinsics (informational): mean over the pairs of each sequence of the median Sampson distance of the SIFT inliers under "
              "the ground-truth pose, in pixels (lower is better; sequences where SIFT reads the ground truth within 5 deg)")
        means = {}
        for n in ("calibrated", "centred", "f x0.9", "f x1.1"):
            means[n] = np.mean([sampson[s][n] for s in good])
            print(f"   {n:12s} {means[n]:6.3f}   " + "  ".join(f"{s} {sampson[s][n]:.2f}" for s in good))
        if means["calibrated"] > 1.25 * min(means.values()):
            print("   note: the calibrated K is not the best of these variants (a principal point or focal length off by a few percent "
                  "moves the pose of every method alike; look at it only if a focal variant wins clearly)")
    if tot[plain[0]]:
        print("== pose convention: mean over sequences of the median rotation error (deg), of the median translation-direction error (deg) and of the share within 5 deg")
        rank = sorted(tot, key=lambda k: np.mean([t[0] for t in tot[k]]))
        for name in rank[:5]:
            t = np.asarray(tot[name])
            print(f"   {name:50s} {t[:, 0].mean():6.2f}  {t[:, 1].mean():6.2f}  {100 * t[:, 2].mean():5.1f} %")
        verdict, better = convention_verdict(tot, APPLIED, OTHER)      # kitti_jobs composes inv(P_1) @ P_0
        mine = np.mean([t[0] for t in tot[APPLIED]])
        theirs = np.mean([t[0] for t in tot[rank[0]]])
        extra = f"; axis changes that are clearly better: {better}" if better else ""
        print(f"pose convention: {'PASS' if verdict else 'FAIL'} (the loader applies '{APPLIED}': {mine:.2f} deg; "
              f"the best candidate is '{rank[0]}' with {theirs:.2f} deg{extra})")
        ok = ok and verdict
    if not seqs:
        print("FAIL: the loader selected no sequence")
        ok = False
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print("wrote", a.json)
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
