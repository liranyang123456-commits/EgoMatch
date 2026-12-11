"""Trajectory errors over several links (audit of 2026-12-10).  The rotation error of ONE chained pose
(tools/traj_bench.py) is the error of a single two-view estimate on a short link -- every third / fifth frame of a
video, 1.2-2.6 degrees of true rotation on the TUM sequences -- so it is read next to the error of a tracker that
assumes no rotation at all.  This tool chains the same poses in the same way and reports, for horizons of 1, 2, 5,
10, 20, 50 links, the mean rotation error between the chained pose and the ground truth and the median relative
translation error, each next to its do-nothing reference (no rotation between the two frames; no motion between
them).  Unlike traj_bench.py it counts a link without a pose estimate (the tracker coasts) among the rotation errors.

    python tools/traj_horizon.py --records <run>/records.jsonl --root <tum_rgbd root> [--json out.json]
                                 [--horizons 1 2 5 10 20 50]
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
from egomatch.bench.pairs import tum_frames, tum_intrinsics              # noqa: E402
from egomatch.bench.arms import roll_matrix                              # noqa: E402


def roll_of(theta_deg, K):
    """The camera-frame roll of arms.roll_pair (X_1' = Rz X_1), as in tools/traj_bench.py."""
    Rz = np.eye(4)
    Rz[:3, :3] = np.linalg.inv(K) @ roll_matrix(K, theta_deg)[1] @ K
    return Rz


def angle_of(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2.0, -1.0, 1.0))))


def umeyama_scale(P, Q):
    """The scale of the similarity that maps P onto Q (both N x 3)."""
    Pm, Qm = P - P.mean(0), Q - Q.mean(0)
    U, D, Vt = np.linalg.svd(Qm.T @ Pm / len(P))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    var_p = float((Pm ** 2).sum() / len(P))
    return 1.0 if var_p < 1e-12 else float(np.trace(np.diag(D) @ S) / var_p)


def chain(cell, back):
    """The tracked camera after every link, as tools/traj_bench.py builds it (a link without a pose coasts).
    C maps the coordinates of camera k into those of camera 0; the ground truth does the same with inv(T_0) @ T_k."""
    C, node, poses, fails = np.eye(4), min(cell), [], 0
    for i in sorted(cell):
        j, R, t = cell[i]
        if i < node:
            continue                                   # an overlapping pair: not a link of the chain
        step = np.eye(4)
        if R is None:
            fails += 1
        else:
            step[:3, :3], step[:3, 3] = R, t
            step = np.linalg.inv(back) @ step            # estimate in the rolled camera, if any
        C = C @ np.linalg.inv(step)
        node = j
        poses.append((node, C.copy()))
    return poses, fails


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", required=True, help="records.jsonl of a tum bench run made with EGOMATCH_DUMP_POSES=1")
    p.add_argument("--root", required=True, help="the tum_rgbd root (the sequence folders inside)")
    p.add_argument("--json", default=None, help="optional output file")
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 5, 10, 20, 50])
    args = p.parse_args()

    links = defaultdict(lambda: defaultdict(dict))    # (roll, method, arm) -> sequence -> i -> (j, R, t)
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
        elif r.get("arm") != "model":
            cell[i] = (j, None, None)

    frames, out = {}, []
    print("links = chained two-view poses in the horizon; rot = mean rotation error (deg); no-rot = the same for a "
          "tracker that assumes no rotation; tr = median relative translation error; no-move = 1.00")
    for (roll, method, arm), per_seq in sorted(links.items()):
        for seq, cell in sorted(per_seq.items()):
            if not cell:
                continue
            if seq not in frames:
                frames[seq] = [f[2] for f in tum_frames(os.path.join(args.root, seq))]
            T = frames[seq]
            K = tum_intrinsics(os.path.join(args.root, seq))
            back = roll_of(roll, K) if roll % 360 else np.eye(4)
            poses, fails = chain(cell, back)
            nodes = [n for n, _ in poses]
            Cs = [C for _, C in poses]
            ok = [k for k, n in enumerate(nodes) if n < len(T)]
            E = np.array([Cs[k][:3, 3] for k in ok])
            G = np.array([(np.linalg.inv(T[nodes[0]]) @ T[nodes[k]])[:3, 3] for k in ok])   # TUM poses are camera-to-world
            s = umeyama_scale(E, G)
            row = {"roll": roll, "method": method, "arm": arm, "sequence": seq, "links": len(nodes),
                   "failures": fails, "scale": s, "horizons": {}}
            for n in args.horizons:
                rot, rot_none, tr = [], [], []
                for a in range(len(poses) - n):
                    b = a + n
                    if nodes[a] >= len(T) or nodes[b] >= len(T):
                        continue
                    Gt = np.linalg.inv(T[nodes[a]]) @ T[nodes[b]]           # camera b -> camera a (ground truth)
                    Et = np.linalg.inv(Cs[a]) @ Cs[b]                       # camera b -> camera a (estimated)
                    rot.append(angle_of(Gt[:3, :3] @ Et[:3, :3].T))
                    rot_none.append(angle_of(Gt[:3, :3]))
                    if np.linalg.norm(Gt[:3, 3]) > 1e-6:
                        tr.append(float(np.linalg.norm(s * Et[:3, 3] - Gt[:3, 3]) / np.linalg.norm(Gt[:3, 3])))
                if rot:
                    row["horizons"][str(n)] = {"windows": len(rot), "rot": float(np.mean(rot)),
                                               "rot_no_rotation": float(np.mean(rot_none)),
                                               "tr": float(np.median(tr)) if tr else None}
            out.append(row)
            cells = ""
            for n in args.horizons:
                h = row["horizons"].get(str(n))
                if h is None or h["tr"] is None:
                    continue
                cells += f"  {n:>2}: rot {h['rot']:6.2f} (no-rot {h['rot_no_rotation']:5.2f}, tr {h['tr']:.2f})"
            print(f"roll {roll:4.0f} {method:<7s} {arm:<13s} {seq[14:]:22s} links {len(nodes):4d} fail {fails:3d} | {cells}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=1))
        print("wrote", args.json)


if __name__ == "__main__":
    main()
