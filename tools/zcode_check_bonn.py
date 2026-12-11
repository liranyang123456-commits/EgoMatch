"""Does the Bonn RGB-D Dynamic dataset read correctly -- calibration, depth scale, pose convention?
(zcode, 2026-12-11; run once after the download, before any benchmark run on the data)

    python tools/zcode_check_bonn.py --root <datasets>/bonn/rgbd_bonn_dataset [--sequences balloon crowd] [--json out.json]

1. lists the sequence folders: frames with an image, a depth map and a ground-truth pose; image size; raw depth range; files.
2. depth scale: for the candidates 1000 / 5000 / 10000 the fraction of pixels of image 0 whose projection by the ground-truth
   motion agrees with the depth of image 1 within 5 % (egomatch.bench.metrics.gt_correspondence); the largest wins.
3. pose convention: the file holds Optitrack marker-body poses.  Seven readings of them are compared against the relative
   pose that SIFT matches read off the unrolled pairs (poselib): plain body poses, the hand-eye T_m alone, the frame change
   T_ROS alone, the dataset page's formula (both), with and without T_m's lever arm, and the inverted orders.  The page's
   formula -- what egomatch.bench.pairs.bonn_pose_fix applies -- must win or tie: otherwise exit 1.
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

from egomatch.bench import metrics as M  # noqa: E402
from egomatch.bench import pairs as P  # noqa: E402
from egomatch.bench.matchers import Matchers  # noqa: E402

DOCUMENTED = "page: T_m^-1 T_ROS . T_ROS T_m"


def readers():
    """name -> (P0, P1 file poses) -> motion from camera 0 to camera 1."""
    U, _, Vt = np.linalg.svd(P.BONN_T_M[:3, :3])
    Tm = np.eye(4)
    Tm[:3, :3], Tm[:3, 3] = U @ Vt, P.BONN_T_M[:3, 3]
    Tr = np.eye(4)
    Tr[:3, :3] = U @ Vt                                             # T_m without its lever arm
    X = P.bonn_pose_fix()
    inv = np.linalg.inv
    return {
        DOCUMENTED: lambda a, b: X @ (inv(b) @ a) @ inv(X),
        "T_m only": lambda a, b: inv(Tm) @ (inv(b) @ a) @ Tm,
        "T_ROS only": lambda a, b: P.BONN_T_ROS @ (inv(b) @ a) @ P.BONN_T_ROS,
        "page, without the lever arm": lambda a, b: inv(Tr) @ P.BONN_T_ROS @ (inv(b) @ a) @ P.BONN_T_ROS @ Tr,
        "body poses only": lambda a, b: inv(b) @ a,
        "page, inverted order": lambda a, b: X @ (b @ inv(a)) @ inv(X),
        "body poses, inverted order": lambda a, b: b @ inv(a),
    }


def consistency(depth0, depth1, K, T):
    """Fraction of the pixels of image 0 with a depth whose ground-truth projection agrees with image 1's depth."""
    uv1, rel = M.gt_correspondence(depth0, K, K, T, depth1, depth_tol=0.05)
    valid = np.isfinite(depth0) & (depth0 > 1e-9)
    return float(rel.sum() / max(1, int(valid.sum())))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--sequences", nargs="*", default=None)
    p.add_argument("--scales", type=float, nargs="+", default=[1000.0, 5000.0, 10000.0])
    p.add_argument("--strides", type=int, nargs="+", default=[10, 30])
    p.add_argument("--pairs", type=int, default=30, help="pairs per sequence and stride")
    p.add_argument("--device", default="cuda")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    size = tuple(P.BENCHMARKS["bonn"]["size"])
    suite = Matchers(["sift"], device=a.device)
    report = {"root": a.root, "size": list(size), "sequences": {}}
    dirs = sorted(d for d in Path(a.root).iterdir() if d.is_dir() and (d / "rgb").is_dir())
    if a.sequences:
        dirs = [d for d in dirs if any(s in d.name for s in a.sequences)]
    print(f"{len(dirs)} sequences under {a.root}")
    read = readers()
    totals = {k: [] for k in read}                                  # per sequence: (median rot err, median t err, share within 5 deg)
    ok = len(dirs) > 0
    for d in dirs:
        frames = P.tum_frames(str(d))
        if not frames:
            print(f"== {d.name}: no frame with image, depth and pose")
            ok = False
            continue
        K = P.tum_intrinsics(str(d))
        raw = P._depth_png(frames[0][1], 1.0)
        entry = {"frames": len(frames), "files": sorted(x.name for x in d.iterdir() if x.is_file()),
                 "raw_depth_percentiles": [float(x) for x in np.percentile(raw[raw > 0], [5, 50, 95])] if raw is not None and (raw > 0).any() else None,
                 "K": np.asarray(K).tolist(), "depth_consistent": {}, "poses": {}}
        print(f"== {d.name}: {len(frames)} frames; files {entry['files']}; raw depth 5 / 50 / 95 % = {entry['raw_depth_percentiles']}")
        picks = [(i, i + s) for s in a.strides for i in range(5, min(len(frames) - s - 5, 5 + 25 * a.pairs), 25)][:a.pairs]
        doc = readers()[DOCUMENTED]
        scale_best, cons = None, {}
        for s in a.scales:                                   # the page's pose; depth maps resized as make_pair does
            vals = []
            for i, j in picks:
                _, d0p, P0 = frames[i]
                _, d1p, P1 = frames[j]
                pr = P.make_pair(P._rgb(frames[i][0]), P._rgb(frames[j][0]), size, K, K, doc(P0, P1), P._depth_png(d0p, s), P._depth_png(d1p, s), name="x")
                vals.append(consistency(pr.depth0, pr.depth1, pr.K0, pr.T_0to1))
            cons[f"{s:g}"] = float(np.mean(vals))
            print(f"   depth scale {s:8g}: depth-consistent pixels {100 * cons[f'{s:g}']:5.1f} %  (min {100 * np.min(vals):5.1f} % over {len(vals)} pairs)")
        entry["depth_consistent"] = cons
        scale_best = max(a.scales, key=lambda s: cons[f"{s:g}"])
        errs = {k: {"rot": [], "t": [], "inl": [], "base": []} for k in read}
        for i, j in picks:
            _, d0p, P0 = frames[i]
            _, d1p, P1 = frames[j]
            pair = P.make_pair(P._rgb(frames[i][0]), P._rgb(frames[j][0]), size, K, K, None, P._depth_png(d0p, scale_best), P._depth_png(d1p, scale_best), name="x")
            k0, k1 = suite.match("sift", pair.image0, pair.image1)
            for name, fn in read.items():
                m = M.pose_from_matches(k0, k1, pair.K0, pair.K1, fn(P0, P1), estimators=("poselib",))
                errs[name]["rot"].append(m["rot_err_poselib"])
                errs[name]["t"].append(m["t_err_poselib"])
                errs[name]["inl"].append(m["inliers_poselib"])
            errs[DOCUMENTED]["base"].append(float(np.linalg.norm((np.linalg.inv(P1) @ P0)[:3, 3])))
        for name, e in errs.items():
            rot, tra, inl = np.asarray(e["rot"]), np.asarray(e["t"]), np.asarray(e["inl"])
            entry["poses"][name] = {"median_rot_err": float(np.median(rot)), "median_t_err": float(np.median(tra)),
                                    "within_5_deg": float((rot <= 5).mean()), "median_inliers": float(np.median(inl))}
            totals[name].append((float(np.median(rot)), float(np.median(tra)), float((rot <= 5).mean())))
        print(f"   SIFT against the ground truth ({len(picks)} pairs, scale {scale_best:g}): median rotation error / translation-direction error / share within 5 deg")
        for name, v in sorted(entry["poses"].items(), key=lambda kv: kv[1]["median_rot_err"]):
            print(f"      {name:30s} {v['median_rot_err']:6.2f} deg  {v['median_t_err']:6.2f} deg  {100 * v['within_5_deg']:5.1f} %   {v['median_inliers']:.0f} inliers"
                  + ("   <- what the benchmark applies" if name == DOCUMENTED else ""))
        entry["depth_scale"] = scale_best
        report["sequences"][d.name] = entry
    if totals[DOCUMENTED]:
        print("== over all sequences: mean of the per-sequence medians")
        rank = sorted(totals, key=lambda k: np.mean([t[0] for t in totals[k]]))
        for name in rank:
            t = np.asarray(totals[name])
            print(f"   {name:30s} rotation {t[:, 0].mean():6.2f} deg   translation {t[:, 1].mean():6.2f} deg   within 5 deg {100 * t[:, 2].mean():5.1f} %"
                  + ("   <- what the benchmark applies" if name == DOCUMENTED else ""))
        doc_rot = np.mean([t[0] for t in totals[DOCUMENTED]])
        best_rot = np.mean([t[0] for t in totals[rank[0]]])
        verdict = rank[0] == DOCUMENTED or doc_rot <= best_rot + 0.2
        print(f"pose convention: {'PASS' if verdict else 'FAIL'} (the page's formula ranks {rank.index(DOCUMENTED) + 1} of {len(rank)})")
        ok = ok and verdict
    if not dirs:
        print("FAIL: no sequence folder with an rgb/ directory under the root")
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print("wrote", a.json)
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
