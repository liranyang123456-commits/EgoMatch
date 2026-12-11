"""Is the ground truth of this C3VD copy consistent with the frames?  (zcode, 2026-12-11; SIFT is too weak on this tissue
to tell: on 2026-12-11 its rotation was 3-10 deg off the ground truth with every reading alike)

    python tools/zcode_check_c3vd_dense.py --root <datasets>/c3vd [--sequences c1_cecum_t1_v4 ...] [--gaps 30 60]
                                          [--pairs 6] [--min-baseline 3] [--matchers eloftr sp_lg] [--device cpu]
                                          [--threads 4] [--json out.json]

1. pose structure: how many consecutive poses are the same, the step between consecutive poses (translation in mm, rotation
   in degrees); where two poses are the same the two frames must be the same too (mean absolute difference below 1 gray
   level) -- poses that are out of step with the frames differ there;
2. learned matchers give matches on pairs with a baseline of at least --min-baseline mm; their relative pose (poselib,
   RANSAC at 1 px) is compared with the ground truth the loader applies (C = M^T, T_0to1 = C_1^-1 C_0): with a high inlier
   ratio the rotation error and the Sampson distance of the inliers under the ground-truth pose must be small.  A ground
   truth that does not belong to the frames, or an undistortion that is no pinhole view, fails here with every matcher.
Exit status 1 when a check fails.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from egomatch.bench import metrics as M  # noqa: E402
from egomatch.bench import pairs as P  # noqa: E402
from egomatch.bench.matchers import Matchers  # noqa: E402
from zcode_check_c3vd import APPLIED, cheirality  # noqa: E402
from zcode_check_stereomis import sampson_px  # noqa: E402

SAME_T, SAME_R = 0.01, 0.01                                     # mm, degrees: the two poses are the same


def step_stats(poses):
    rel = np.array([np.linalg.inv(b) @ a for a, b in zip(poses[:-1], poses[1:])])       # motion from frame k to k + 1
    t, r = np.linalg.norm(rel[:, :3, 3], axis=1), np.array([M.rotation_error_deg(np.eye(3), x[:3, :3]) for x in rel])
    return t, r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--sequences", nargs="*", default=None)
    p.add_argument("--gaps", type=int, nargs="+", default=[30, 60])
    p.add_argument("--pairs", type=int, default=6, help="pairs per sequence, gap and matcher")
    p.add_argument("--min-baseline", type=float, default=3.0, help="mm")
    p.add_argument("--matchers", nargs="+", default=["eloftr", "sp_lg"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--json", default=None)
    a = p.parse_args()
    import torch

    torch.set_num_threads(a.threads)
    K = P.c3vd_K()
    folders = [Path(d) for d in P.c3vd_sequences(a.root)]
    if a.sequences:
        folders = [d for d in folders if any(s in d.name for s in a.sequences)]
    report, ok = {"root": a.root, "sequences": {}}, len(folders) > 0
    print(f"{len(folders)} sequences under {a.root}; device {a.device}, {a.threads} threads; matchers {a.matchers}")
    suite = Matchers(a.matchers, device=a.device, verbose=False)

    def frames(seq, i, j):
        return P.c3vd_frame(a.root, seq, i), P.c3vd_frame(a.root, seq, j)

    totals = {m: {"rot": [], "inlier": [], "sampson": [], "cheir": []} for m in a.matchers}
    for d in folders:
        poses = P.c3vd_poses(a.root, d.name)
        n = len(poses)
        t, r = step_stats(poses)
        entry = {"poses": int(n), "same_consecutive": int(((t < SAME_T) & (r < SAME_R)).sum()),
                 "step_t_med_mm": float(np.median(t)), "step_t_p90_mm": float(np.percentile(t, 90)), "step_r_med_deg": float(np.median(r))}
        report["sequences"][d.name] = entry
        print(f"== {d.name}: {n} poses; consecutive poses the same: {entry['same_consecutive']}; step median {np.median(t):.3f} mm / "
              f"{np.median(r):.3f} deg, 90 % {np.percentile(t, 90):.3f} mm / {np.percentile(r, 90):.3f} deg")
        rng = np.random.default_rng(0)
        same = [(i, j) for i in range(n - 1) for j in range(i + 1, min(n, i + 61))
                if np.linalg.norm(poses[j, :3, 3] - poses[i, :3, 3]) < SAME_T and M.rotation_error_deg(np.eye(3), (np.linalg.inv(poses[j]) @ poses[i])[:3, :3]) < SAME_R]
        if same:
            pick = [same[k] for k in rng.choice(len(same), min(6, len(same)), replace=False)]
            diff = []
            for i, j in pick:
                g0, g1 = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32) for x in frames(d.name, i, j))
                diff.append(float(np.abs(g0 - g1).mean()))
            entry["same_pose_frame_diff"] = diff
            verdict = float(np.median(diff)) < 1.0
            print(f"   {len(same)} pairs of frames with the same pose (up to 60 apart); {len(pick)} compared: mean absolute difference "
                  f"median {np.median(diff):.3f} gray levels -> {'PASS' if verdict else 'FAIL: the poses are the same but the frames differ'}")
            ok = ok and verdict
        picks = []
        for g in a.gaps:
            cand = [i for i in rng.permutation(n - g) if np.linalg.norm((np.linalg.inv(poses[i + g]) @ poses[i])[:3, 3]) >= a.min_baseline]
            picks += [(int(i), g) for i in cand[:a.pairs]]
        if not picks:
            print(f"   no pair with a baseline of {a.min_baseline} mm or more at gaps {a.gaps} -- nothing could be checked")
            ok = False
        rows = {m: [] for m in a.matchers}
        for i, g in picks:
            j = i + g
            f0, f1 = frames(d.name, i, j)
            T0 = np.linalg.inv(poses[j]) @ poses[i]
            for m in a.matchers:
                tic = time.time()
                k0, k1 = suite.match(m, f0, f1)
                if len(k0) < 9:
                    rows[m].append((g, len(k0), np.nan, np.nan, np.nan, np.nan))
                    continue
                est = M.estimate_pose_poselib(k0, k1, K, K, 1.0)
                if est is None:
                    rows[m].append((g, len(k0), np.nan, np.nan, np.nan, np.nan))
                    continue
                R, t_, inl = est
                ki0, ki1 = np.asarray(k0)[np.asarray(inl) > 0], np.asarray(k1)[np.asarray(inl) > 0]
                e_r, _ = M.pose_errors(T0, R, t_)
                samp = float(np.median(sampson_px(K, T0, ki0, ki1))) if len(ki0) >= 8 else np.nan
                rows[m].append((g, len(k0), float(np.mean(inl)), e_r, samp, cheirality(K, T0, ki0, ki1) if len(ki0) >= 30 else np.nan))
        entry["matchers"] = {}
        for m in a.matchers:
            x = np.array(rows[m], np.float64)
            if not len(x):
                continue
            good = np.isfinite(x[:, 2])
            if not good.any():
                print(f"   {m:8s}: no pair gave a pose")
                continue
            med = lambda c: float(np.nanmedian(x[good, c]))  # noqa: E731
            entry["matchers"][m] = {"pairs": int(good.sum()), "matches": med(1), "inlier_ratio": med(2), "rot_err_deg": med(3),
                                    "within_5_deg": float((x[good, 3] <= 5).mean()), "sampson_under_gt_px": med(4), "cheirality": med(5)}
            totals[m]["rot"].append(med(3))
            totals[m]["inlier"].append(med(2))
            totals[m]["sampson"].append(med(4))
            totals[m]["cheir"].append(med(5))
            print(f"   {m:8s}: {int(good.sum())} pairs, median {med(1):5.0f} matches, inlier ratio {med(2):.2f}; against the ground truth: "
                  f"rotation {med(3):5.2f} deg, Sampson {med(4):5.2f} px, in front of both cameras {100 * med(5):3.0f} %")
    print("== over all sequences (mean of the per-sequence medians)")
    consistent = {}
    for m in a.matchers:
        if totals[m]["rot"]:
            rot, inl, samp = (float(np.mean(totals[m][k])) for k in ("rot", "inlier", "sampson"))
            consistent[m] = inl >= 0.3 and rot <= 3.0 and samp <= 3.0
            print(f"   {m:8s}: inlier ratio {inl:.2f}, rotation error {rot:5.2f} deg, Sampson under the ground truth {samp:5.2f} px -> "
                  + ("the ground truth fits the frames" if consistent[m] else ("too few inliers to tell" if inl < 0.3 else
                                                                             "the ground truth does NOT fit the frames")))
            if inl >= 0.3:
                ok = ok and consistent[m]
    report["consistent"] = consistent
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print("wrote", a.json)
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
