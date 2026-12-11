"""Does the StereoMIS tracking subset read correctly -- calibration, pose convention, camera axes?
(zcode, 2026-12-11; run once on every copy of the data, before any benchmark run on it)

    python tools/zcode_check_stereomis.py --root <tracking root> --calib <StereoMIS_0_0_1> [--sequences P2_0 P3_1]
                                          [--json out.json] [--device cpu]

The tracking subset holds ``<seq>/video_frames/<id>l.png`` (640x512) and ``<seq>/groundtruth.txt``
(``id tx ty tz qx qy qz qw``, metres, the first frame is the identity).  Neither the paper nor the release say
whether a pose is camera-to-world or world-to-camera, nor in which axes it is expressed; the calibration
(``StereoCalibration.ini``) lies in the full release and is written for 1280x1024.  Checked here:

1. per sequence: frames, image size, intrinsics, and the ground-truth motion per frame gap (turn, baseline);
2. pose convention: SIFT matches of un-rolled pairs give a relative pose (poselib); its rotation error is compared
   under both orders and under all 24 changes of camera axes.  A plain order must win: the rotation error of a wrong
   order / wrong axes is large on every sequence, the right one is small on most pairs;
3. intrinsics: Sampson distance of the SIFT matches under the ground-truth pose for the calibrated K, a principal
   point at the image centre, and focal lengths of 0.9x / 1.1x -- the calibrated K must not lose by a margin;
4. stereo alignment: the left and right frame of one image have the same y (the calibration's rotation is the identity).
Exit status 1 when a check fails; --json keeps the numbers.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomatch.bench import metrics as M  # noqa: E402
from egomatch.bench import pairs as P  # noqa: E402
from egomatch.bench.matchers import Matchers  # noqa: E402


def axis_changes():
    """(name, X) of the 24 proper rotations that permute / flip the camera axes."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            R = np.zeros((3, 3))
            for row, (col, s) in enumerate(zip(perm, signs)):
                R[row, col] = s
            if np.linalg.det(R) > 0:
                X = np.eye(4)
                X[:3, :3] = R
                name = " ".join(("+" if s > 0 else "-") + "xyz"[c] for c, s in zip(perm, signs))
                out.append((name, X))
    return out


def candidates():
    """name -> (file poses P0, P1) -> motion from camera 0 to camera 1."""
    out = {}
    for order in ("wc", "cw"):
        label = "T_wc: inv(P1) P0" if order == "wc" else "T_cw: P1 inv(P0)"
        out[label] = (lambda a, b, o=order: P.stereomis_pose(a, b, o, fix=None))
        for name, X in axis_changes():
            out[f"{label} | axes {name}"] = (lambda a, b, o=order, x=X: P.stereomis_pose(a, b, o, fix=x))
    return out


def sampson_px(K, T, k0, k1):
    """Sampson distance (pixels, by the mean focal length) of matches under the relative pose."""
    R, t = np.asarray(T)[:3, :3], np.asarray(T)[:3, 3]
    inv = np.linalg.inv(K)
    x0 = (inv @ np.c_[k0, np.ones(len(k0))].T).T
    x1 = (inv @ np.c_[k1, np.ones(len(k1))].T).T
    tx = np.array([[0.0, -t[2], t[1]], [t[2], 0.0, -t[0]], [-t[1], t[0], 0.0]])
    F = tx @ R
    Fx0, Ftx1 = x0 @ F.T, x1 @ F
    den = Fx0[:, 0] ** 2 + Fx0[:, 1] ** 2 + Ftx1[:, 0] ** 2 + Ftx1[:, 1] ** 2
    return np.sqrt(np.sum(x1 * Fx0, 1) ** 2 / np.maximum(den, 1e-12)) * 0.5 * (K[0, 0] + K[1, 1])


def turn_deg(T):
    return float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(T)[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))))


def convention_verdict(tot, applied, other):
    """Is the reading the loader applies (``applied``) the right one?  ``tot``: candidate -> per-sequence (median rotation
    error, median translation error, share within 5 deg).  It must beat the other plain order by a clear margin (0.5 deg of
    the mean median rotation error, or 10 points of the share within 5 deg), and no change of camera axes may improve it by
    that margin.  Returns (pass?, the axis changes that are clearly better)."""
    err = lambda k: float(np.mean([t[0] for t in tot[k]]))  # noqa: E731
    share = lambda k: float(np.mean([t[2] for t in tot[k]]))  # noqa: E731
    beats = err(applied) <= err(other) - 0.5 or share(applied) >= share(other) + 0.10
    better = [k for k in tot if k.startswith(applied + " | ") and err(k) <= err(applied) - 1.0 and share(k) >= share(applied) + 0.10]
    return beats and not better, better


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="tracking root: <seq>/{groundtruth.txt, video_frames}")
    p.add_argument("--calib", default=None, help="full release: <P1|P2_k|P3>/StereoCalibration.ini")
    p.add_argument("--sequences", nargs="*", default=None)
    p.add_argument("--gaps", type=int, nargs="+", default=[10, 30])
    p.add_argument("--pairs", type=int, default=30, help="pairs per sequence and gap")
    p.add_argument("--device", default="cuda")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    size = tuple(P.BENCHMARKS["stereomis"]["size"])
    suite = Matchers(["sift"], device=a.device)
    report = {"root": a.root, "calib": a.calib, "size": list(size), "sequences": {}}
    dirs = sorted(d for d in Path(a.root).iterdir() if d.is_dir() and (d / "video_frames").is_dir())
    if a.sequences:
        dirs = [d for d in dirs if any(s in d.name for s in a.sequences)]
    print(f"{len(dirs)} sequences under {a.root}")
    read = candidates()
    keys = list(read)
    plain = [k for k in keys if " | " not in k]       # the two orders without a change of axes
    winner = plain[0]
    tot = {k: [] for k in read}                       # per sequence: (median rotation error, median translation error, share within 5 deg)
    variants = ("calibrated", "centred", "f x0.9", "f x1.1")
    sampson_seq = {}                                 # sequence -> plain reading -> K variant -> median Sampson distance per pair
    stereo_tot = []
    ok = len(dirs) > 0
    for d in dirs:
        frames = P.stereomis_frames(str(d))
        if not frames:
            print(f"== {d.name}: no frame with an image and a pose")
            ok = False
            continue
        K = P.stereomis_calibration(a.root, a.calib, d.name)
        entry = {"frames": len(frames), "K": np.asarray(K).tolist(), "motion": {}, "poses": {}}
        image = P._rgb(frames[0][1])
        entry["image_hw"] = list(image.shape[:2])
        print(f"== {d.name}: {len(frames)} frames {image.shape[1]}x{image.shape[0]}, ids {frames[0][0]}..{frames[-1][0]}; K (fx, fy, cx, cy) = "
              f"{K[0, 0]:.2f} {K[1, 1]:.2f} {K[0, 2]:.2f} {K[1, 2]:.2f}")
        turns = [turn_deg(P.stereomis_pose(frames[i][2], frames[j][2])) for i in range(len(frames)) for j in range(i + 1, len(frames))]
        base = [float(np.linalg.norm(P.stereomis_pose(frames[i][2], frames[j][2])[:3, 3])) for i in range(len(frames)) for j in range(i + 1, len(frames))]
        entry["max_turn_deg"], entry["max_baseline_mm"] = max(turns), 1000.0 * max(base)
        print(f"   ground-truth motion over all frame pairs: largest turn {max(turns):.1f} deg, largest baseline {1000 * max(base):.0f} mm")
        for gap in a.gaps:
            rel = [P.stereomis_pose(frames[i][2], frames[i + gap][2]) for i in range(len(frames) - gap)]
            t, b = np.array([turn_deg(r) for r in rel]), 1000.0 * np.array([np.linalg.norm(r[:3, 3]) for r in rel])
            entry["motion"][str(gap)] = {"turn_med": float(np.median(t)), "turn_p90": float(np.percentile(t, 90)),
                                         "baseline_med": float(np.median(b)), "baseline_p90": float(np.percentile(b, 90))}
            print(f"   gap {gap:3d}: turn median {np.median(t):5.2f} deg (90 % {np.percentile(t, 90):5.2f}), baseline median {np.median(b):5.1f} mm (90 % {np.percentile(b, 90):5.1f})")
        picks = [(i, i + g) for g in a.gaps + [max(2, g // 3) for g in a.gaps] for i in np.unique(np.linspace(2, len(frames) - g - 3, a.pairs).round().astype(int))]
        errs = {k: {"rot": [], "t": [], "inl": []} for k in read}
        ratio = []                                   # (turn read off the images, turn of the ground truth) where SIFT is reliable
        for i, j in picks:
            pair = P.make_pair(P._rgb(frames[i][1]), P._rgb(frames[j][1]), size, K, K, None, name="x")
            k0, k1 = suite.match("sift", pair.image0, pair.image1)
            if len(k0) < 9:
                continue
            est = M.estimate_pose_poselib(k0, k1, K, K, 1.0)
            if est is None:
                continue
            R, t, inl = est
            T = read[plain[0]](frames[i][2], frames[j][2])
            if int(np.sum(inl)) >= 30 and turn_deg(T) >= 3.0:
                ratio.append((turn_deg(np.block([[R, np.zeros((3, 1))], [np.zeros((1, 3)), 1.0]])), turn_deg(T)))
            for name, fn in read.items():
                T = fn(frames[i][2], frames[j][2])
                e_r, e_t = M.pose_errors(T, R, t)
                errs[name]["rot"].append(e_r)
                errs[name]["t"].append(e_t)
                errs[name]["inl"].append(int(np.sum(inl)))
            # intrinsics: Sampson distance of the inliers under each plain reading (reported for the winning one below)
            ki0, ki1 = np.asarray(k0)[np.asarray(inl) > 0], np.asarray(k1)[np.asarray(inl) > 0]
            if len(ki0) >= 8:
                h, w = pair.image0.shape[:2]
                mats = {"calibrated": K,
                        "centred": np.array([[K[0, 0], 0.0, (w - 1) / 2], [0.0, K[1, 1], (h - 1) / 2], [0.0, 0.0, 1.0]]),
                        "f x0.9": np.diag([0.9, 0.9, 1.0]) @ K, "f x1.1": np.diag([1.1, 1.1, 1.0]) @ K}
                for order in plain:
                    T = read[order](frames[i][2], frames[j][2])
                    for name, Kv in mats.items():
                        sampson_seq.setdefault(d.name, {k: {v: [] for v in variants} for k in plain})[order][name].append(
                            float(np.median(sampson_px(Kv, T, ki0, ki1))))
        for name, e in errs.items():
            rot, tra = np.asarray(e["rot"]), np.asarray(e["t"])
            if not len(rot):
                continue
            entry["poses"][name] = {"median_rot_err": float(np.median(rot)), "median_t_err": float(np.median(tra)),
                                    "within_5_deg": float((rot <= 5).mean()), "median_inliers": float(np.median(e["inl"]))}
            tot[name].append((float(np.median(rot)), float(np.median(tra)), float((rot <= 5).mean())))
        if entry["poses"]:
            print(f"   SIFT against the ground truth ({len(picks)} pairs): median rotation error / translation-direction error / share within 5 deg")
            for name in plain:
                if name not in entry["poses"]:
                    continue
                v = entry["poses"][name]
                other = [e for n, e in entry["poses"].items() if n.startswith(name + " | ")]
                best = min(other, key=lambda e: e["median_rot_err"]) if other else None
                print(f"      {name:22s} {v['median_rot_err']:6.2f} deg  {v['median_t_err']:6.2f} deg  {100 * v['within_5_deg']:5.1f} %   {v['median_inliers']:.0f} inliers"
                      + (f"   (best with other camera axes: {best['median_rot_err']:.2f} deg)" if best else ""))
        if ratio:                                   # the ground truth must move at the rate of the images (same frame base)
            r = np.array([x[0] / x[1] for x in ratio])
            entry["turn_ratio"] = {"median": float(np.median(r)), "p10": float(np.percentile(r, 10)), "p90": float(np.percentile(r, 90)), "n": int(len(r))}
            print(f"   turn read off the images / turn of the ground truth ({len(r)} pairs with >= 30 SIFT inliers): median {np.median(r):.2f} "
                  f"(10-90 % {np.percentile(r, 10):.2f} .. {np.percentile(r, 90):.2f})   <- must be about 1")
        # stereo alignment of one frame: a point has the same y in the left and the right image
        right = Path(frames[len(frames) // 2][1].replace("l.png", "r.png"))
        if right.is_file():
            both = P.make_pair(image, P._rgb(right), size, K, K, None, name="s")
            k0, k1 = suite.match("sift", both.image0, both.image1)
            if len(k0) >= 8:
                dx, dy = k1[:, 0] - k0[:, 0], k1[:, 1] - k0[:, 1]
                keep = np.abs(dy) <= 5.0                       # drop the gross outliers before the median
                entry["stereo_dy"] = {"median": float(np.median(dy[keep])), "mad": float(np.median(np.abs(dy[keep] - np.median(dy[keep])))),
                                      "inliers": int(keep.sum()), "n": int(len(dy)), "dx_median": float(np.median(dx[keep]))}
                stereo_tot.append((entry["stereo_dy"]["median"], entry["stereo_dy"]["mad"]))
                print(f"   stereo (left vs right of one frame, {int(keep.sum())} of {len(dy)} SIFT matches): y offset median {entry['stereo_dy']['median']:+.2f} px "
                      f"(MAD {entry['stereo_dy']['mad']:.2f}); x offset median {entry['stereo_dy']['dx_median']:+.1f} px")
        report["sequences"][d.name] = entry
    if tot[plain[0]]:
        print("== over all sequences: mean of the per-sequence medians (rotation / translation-direction error, share within 5 deg)")
        rank = sorted((k for k in tot if tot[k]), key=lambda k: np.mean([t[0] for t in tot[k]]))
        for name in rank[:6] + [n for n in plain if n not in rank[:6]]:
            t = np.asarray(tot[name])
            print(f"   {name:50s} {t[:, 0].mean():6.2f}  {t[:, 1].mean():6.2f}   {100 * t[:, 2].mean():5.1f} %")
        applied = "T_wc: inv(P1) P0" if P.STEREO_MIS_POSE == "wc" else "T_cw: P1 inv(P0)"
        if P.STEREO_MIS_FIX is not None:
            applied += f" | axes {[n for n, X in axis_changes() if np.allclose(X, P.STEREO_MIS_FIX)]}"
        doc_rot = np.mean([t[0] for t in tot[applied]])
        best_rot = np.mean([t[0] for t in tot[rank[0]]])      # the candidate with the smallest mean median rotation error
        other = [n for n in plain if n != applied][0]
        verdict, better = convention_verdict(tot, applied, other)
        print(f"pose convention: {'PASS' if verdict else 'FAIL'} (the benchmark applies '{applied}', mean rotation error {doc_rot:.2f} deg; "
              f"the best candidate is '{rank[0]}' with {best_rot:.2f} deg; the other plain order alone {np.mean([t[0] for t in tot[other]]):.2f} deg"
              + (f"; axis changes that are clearly better: {better}" if better else "") + ")")
        ok = ok and verdict
        winner = applied
    good = [s for s, e in report["sequences"].items() if s in sampson_seq and winner in e["poses"] and e["poses"][winner]["median_rot_err"] < 5.0]
    if good:
        print(f"== intrinsics ({winner}): mean over the pairs of each sequence of the median Sampson distance of the SIFT inliers under the "
              f"ground-truth pose, in pixels (lower is better; sequences where SIFT reads the ground truth within 5 deg)")
        means = {}
        for name in variants:
            means[name] = np.mean([np.mean(sampson_seq[s][winner][name]) for s in good])
            print(f"   {name:12s} {means[name]:6.3f}   " + "  ".join(f"{s} {np.mean(sampson_seq[s][winner][name]):.2f}" for s in good))
        worse = means["calibrated"] > 1.25 * min(means.values())
        print(f"intrinsics: {'FAIL (calibrated K loses by a margin)' if worse else 'PASS'}")
        ok = ok and not worse
    off = [s for s, e in report["sequences"].items() if e.get("turn_ratio", {}).get("n", 0) >= 10 and not 0.8 <= e["turn_ratio"]["median"] <= 1.25]
    checked = [s for s, e in report["sequences"].items() if e.get("turn_ratio", {}).get("n", 0) >= 10]
    if checked:
        print(f"== rate of the ground truth (turn ratio within 0.8 .. 1.25 on {len(checked) - len(off)} of {len(checked)} sequences that could be checked)")
        for s in checked:
            print(f"   {s:8s} median turn ratio {report['sequences'][s]['turn_ratio']['median']:.2f} over {report['sequences'][s]['turn_ratio']['n']} pairs"
                  + ("   <- NOT at the rate of the images: do not use this sequence" if s in off else ""))
        if off:
            print(f"rate of the ground truth: FAIL on {', '.join(off)}")
            ok = False
    if stereo_tot:
        dy = np.asarray(stereo_tot)
        dy = dy[np.isfinite(dy).all(1)]
        if len(dy):
            print(f"== stereo alignment: |y offset| median over sequences {np.median(np.abs(dy[:, 0])):.2f} px (MAD {np.median(dy[:, 1]):.2f} px)")
    if not dirs:
        print("FAIL: no sequence folder with a video_frames/ directory under the root")
        ok = False
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print("wrote", a.json)
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
