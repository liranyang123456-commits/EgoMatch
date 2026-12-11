"""Trajectory reconstruction from the pose estimates of a tum bench run (asked for on 2026-12-06: prove the
motion-decoupling module at the TASK level -- camera trajectories against ground truth on public data with real
trajectories).  Two stages:

  1. tools/run_bench.py --bench tum --sequences <seq> --strides 3 --per-stride 0 (EVERY pair of the chain, not a
     random subset) --methods ... --arms ... --roll 0 60 --epihdec <ckpt> with EGOMATCH_DUMP_POSES=1: every
     record then carries the estimated relative pose of its pair ("est_R" / "est_t" of the poselib estimator; a
     failed pair has none).  The arms map matches back to the original image, so a chained pose is comparable to
     the ground truth whatever the arm did to the image.
  2. this tool: chains the relative poses of the consecutive pairs into a camera trajectory, aligns it to the
     ground-truth trajectory of the sequence (Sim(3), Umeyama with scale -- a two-view translation has no scale of
     its own; the monocular-VO convention of the TUM benchmark) and reports ATE RMSE, the estimated scale and the
     per-link rotation error.  A pair without a pose estimate makes the tracker coast (identity) and counts as a
     failure; a missing link between two records coasts the same way.

     python tools/traj_bench.py --records <run>/records.jsonl --root <tum_rgbd root> [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from egomatch.bench.pairs import tum_frames, tum_intrinsics              # noqa: E402  (rgb, depth, T of every frame)
from egomatch.bench.arms import roll_matrix                              # noqa: E402  (the roll of roll_pair, undone here)


def roll_of(theta_deg, K):
    """The camera-frame roll of arms.roll_pair (X_1' = Rz X_1); the chained pose of a rolled pair is estimated in
    the rolled camera, so the trajectory has to map it back with the inverse."""
    Rz = np.eye(4)
    Rz[:3, :3] = np.linalg.inv(K) @ roll_matrix(K, theta_deg)[1] @ K
    return Rz


def umeyama(P, Q):
    """The similarity (s, R, t) that maps the points P onto Q (both N x 3)."""
    mu_p, mu_q = P.mean(0), Q.mean(0)
    Pm, Qm = P - mu_p, Q - mu_q
    U, D, Vt = np.linalg.svd(Qm.T @ Pm / len(P))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    var_p = float((Pm ** 2).sum() / len(P))
    s = 1.0 if var_p < 1e-12 else float(np.trace(np.diag(D) @ S) / var_p)
    R = U @ S @ Vt
    return s, R, mu_q - s * R @ mu_p


def angle_of(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2.0, -1.0, 1.0))))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", required=True, help="records.jsonl of a tum bench run made with EGOMATCH_DUMP_POSES=1")
    p.add_argument("--root", required=True, help="the tum_rgbd root (the sequence folders inside)")
    p.add_argument("--json", default=None, help="optional output file for the table")
    args = p.parse_args()

    links = defaultdict(lambda: defaultdict(dict))    # (roll, method, arm) -> sequence -> i -> (j, R, t)
    n_pose = n_nopose = 0
    for line in open(args.records):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        seq, ij = r["pair"].rsplit("/", 1)
        i, j = (int(v) for v in ij.split("-"))
        cell = links[(float(r["roll"]), r["method"], r["arm"])][seq]
        if "est_R" in r:
            cell[i] = (j, np.asarray(r["est_R"], float), np.asarray(r["est_t"], float).reshape(3))
            n_pose += 1
        elif r.get("arm") != "model":                  # the decoupler's own record has no matches by design
            cell[i] = (j, None, None)
            n_nopose += 1
    if not links:
        sys.exit("no record carries a pose: run run_bench.py with EGOMATCH_DUMP_POSES=1")

    frames = {}
    out = []
    print(f"{'roll':>4} {'method':<8} {'arm':<13} {'links':>5} {'fail':>4} {'ATE m':>7} {'scale':>6} {'rot/link':>8}  sequence")
    for (roll, method, arm), per_seq in sorted(links.items()):
        for seq, cell in sorted(per_seq.items()):
            if not cell:                                          # a group of records without matches (e.g. the
                continue                                          # decoupler's own 'model' records) chains nothing
            if seq not in frames:
                frames[seq] = [f[2] for f in tum_frames(os.path.join(args.root, seq))]
            T = frames[seq]
            K = tum_intrinsics(os.path.join(args.root, seq))
            back = roll_of(roll, K) if roll % 360 else np.eye(4)           # rolled camera -> original camera
            order = sorted(cell)
            gt0 = T[order[0]]
            C = np.eye(4)                                        # the tracked camera in the frame of the first node
            est, gt = [np.zeros(3)], [np.zeros(3)]
            fails, gaps, rot_errs, node = 0, 0, [], order[0]
            for i in order:
                j, R, t = cell[i]
                if i < node:
                    continue                        # an overlapping pair (the bench evaluates every i): redundant for the chain
                if i > node:
                    gaps += 1                       # a chain link is missing: the tracker coasts over it
                step = np.eye(4)
                if R is None:
                    fails += 1
                else:
                    step[:3, :3], step[:3, 3] = R, t
                    step = np.linalg.inv(back) @ step                       # estimate in the rolled camera, if any
                    if j < len(T):
                        # TUM poses are camera-to-world: inv(T[i]) @ T[j] carries camera j into camera i; the estimate
                        # carries camera i into camera j, so the two rotations compose to the identity when the estimate
                        # is exact.  Fixed 2026-12-10: the first version transposed the estimate and read twice the true
                        # rotation of a link off a perfect tracker (3.5 degrees a link on freiburg2_desk for 1.7 of motion).
                        rot_errs.append(angle_of((np.linalg.inv(T[i]) @ T[j])[:3, :3] @ step[:3, :3]))
                C = C @ np.linalg.inv(step)
                node = j
                est.append(C[:3, 3].copy())
                # the centre of camera `node` in the frame of the first node = inv(T_first) @ T_node (camera-to-world poses);
                # the first version used T_first @ inv(T_node), which is right only while the camera keeps its orientation
                gt.append((np.linalg.inv(gt0) @ T[node])[:3, 3].copy() if node < len(T) else est[-1])
            E, G = np.asarray(est), np.asarray(gt)
            s, R, t = umeyama(E, G)
            aligned = (s * (R @ E.T)).T + t
            ate = float(np.sqrt(((aligned - G) ** 2).sum(1).mean()))
            row = {"roll": roll, "method": method, "arm": arm, "sequence": seq, "links": len(order),
                   "failures": fails, "gaps": gaps, "ate_rmse_m": ate, "scale": s,
                   "rot_err_per_link_deg": float(np.mean(rot_errs)) if rot_errs else None}
            out.append(row)
            print(f"{roll:4.0f} {method:<8} {arm:<13} {len(order):5d} {fails:4d} {ate:7.3f} {s:6.3f} "
                  f"{(row['rot_err_per_link_deg'] if row['rot_err_per_link_deg'] is not None else float('nan')):8.2f}  {seq}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=1))
        print("wrote", args.json)
    if n_nopose:
        print(f"{n_nopose} of {n_pose + n_nopose} usable records had no pose (the tracker coasts there)")


if __name__ == "__main__":
    main()
