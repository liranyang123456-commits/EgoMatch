"""Does the C3VD benchmark read correctly -- pose convention, virtual pinhole view, rate of the ground truth?
(zcode, 2026-12-11; run once on every copy of the data, before any benchmark run on it)

    python tools/zcode_check_c3vd.py --root <datasets>/c3vd [--sequences c1_cecum_t1_v4 ...] [--pairs 24]
                                     [--gaps 10 30] [--device cuda] [--json out.json]

This copy holds rgb/NNNN.png (1350x1080) and pose.txt only.  Neither the release nor its example loader say in which
convention a pose line is to be read: 16 comma-separated numbers, reshape(4, 4), with the translation in the last row, and
points multiplied as ROW vectors (X_cam = X_world M).  Checked here:
1. per sequence: frames against pose lines, image size, the ground-truth motion per frame gap (turn, baseline in mm);
2. pose convention: SIFT matches of undistorted pairs give a relative pose (poselib); its rotation error is compared under
   the two orders x {transpose, as read} x all 24 changes of camera axes, and so is the share of the inliers that lie in
   front of both cameras when triangulated under the reading (the camera barely turns here: the direction of the motion
   tells the readings apart, not the rotation).  The loader applies C = M^T (camera-to-world) and T_0to1 = C_1^-1 C_0; that
   reading must be level with the best rotation and beat the other plain ones, or put at least 65 % of the inliers of the
   pairs with 30+ inliers in front of both cameras, 15 points more than the other plain readings (SIFT is weak on this
   tissue: on 2026-12-11 the rotation was 6 deg off for every reading alike, the shares were 79 % against 51 %);
3. the virtual pinhole view: Sampson distance of the SIFT inliers under the ground-truth pose for the model's focal and for
   0.9x / 1.1x of it -- a wrong undistortion or focal loses by a margin;
4. rate: the turn read off the images against the turn of the ground truth (must be about 1; few pairs qualify here, the
   camera barely turns);
5. frames against poses: the rank correlation of the ground-truth baseline with the displacement of the SIFT matches over the
   pairs of a sequence must be at least 0.3 (poses that are out of step with the frames give about 0).
Exit status 1 when a check fails; --json keeps the numbers.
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

from egomatch.bench import metrics as M  # noqa: E402
from egomatch.bench import pairs as P  # noqa: E402
from egomatch.bench.matchers import Matchers  # noqa: E402
from zcode_check_stereomis import axis_changes, sampson_px, turn_deg  # noqa: E402

APPLIED = "C = M^T: inv(C1) C0"


def cheirality(K, T, k0, k1):
    """Share of the matches that lie in front of both cameras when triangulated under the pose: the images' own answer to
    "which way did the camera move" (a reversed motion puts them behind the cameras)."""
    T = np.asarray(T)
    P0, P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))]), K @ T[:3, :]
    X = cv2.triangulatePoints(P0, P1, np.asarray(k0, np.float64).T, np.asarray(k1, np.float64).T)
    X = (X[:3] / X[3]).T                                     # (N, 3), in the frame of image 0
    X1 = X @ T[:3, :3].T + T[:3, 3]
    good = np.isfinite(X).all(1) & np.isfinite(X1).all(1)
    return float(((X[:, 2] > 0) & (X1[:, 2] > 0) & good).sum() / max(1, good.sum()))


def candidates():
    """name -> (file matrices M0, M1) -> motion from frame 0 to frame 1 (the two orders under both readings, with axis changes)."""
    out = {}
    for reading in ("transpose", "as read"):
        label = "C = M^T" if reading == "transpose" else "C = M"
        C = (lambda m, r=reading: m.T if r == "transpose" else m)  # noqa: E731
        out[f"{label}: inv(C1) C0"] = lambda a, b, c=C: np.linalg.inv(c(b)) @ c(a)
        out[f"{label}: C1 inv(C0)"] = lambda a, b, c=C: c(b) @ np.linalg.inv(c(a))
    plain = {k: v for k, v in out.items()}
    for name, fn in plain.items():
        for axis, X in axis_changes():
            out[f"{name} | axes {axis}"] = (lambda a, b, f=fn, x=X: x @ f(a, b) @ np.linalg.inv(x))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--sequences", nargs="*", default=None)
    p.add_argument("--gaps", type=int, nargs="+", default=[30, 60])
    p.add_argument("--pairs", type=int, default=24, help="pairs per sequence and gap")
    p.add_argument("--device", default="cuda")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    size = tuple(P.BENCHMARKS["c3vd"]["size"])
    K = P.c3vd_K()
    suite = Matchers(["sift"], device=a.device)
    read = candidates()
    plain = [k for k in read if " | " not in k]
    folders = [Path(d) for d in P.c3vd_sequences(a.root)]
    if a.sequences:
        folders = [d for d in folders if any(s in d.name for s in a.sequences)]
    report = {"root": a.root, "size": list(size), "K": K.tolist(), "sequences": {}}
    tot = {k: [] for k in read}
    ok = len(folders) > 0
    print(f"{len(folders)} sequences with rgb/ and pose.txt under {a.root}; virtual pinhole view {P.C3VD_OUT[0]}x{P.C3VD_OUT[1]}, "
          f"f {K[0, 0]:.1f}; working size {size[1]}x{size[0]}")
    for d in folders:
        poses = P.c3vd_poses(a.root, d.name)
        frames = len(list((d / "rgb").glob("*.png")))
        if len(poses) < max(a.gaps) + 11:
            print(f"== {d.name}: only {len(poses)} poses -- left out")
            ok = False
            continue
        first = P.c3vd_frame(a.root, d.name, 0)
        entry = {"poses": int(len(poses)), "frames": int(frames), "view_hw": list(first.shape[:2]), "motion": {}}
        report["sequences"][d.name] = entry
        print(f"== {d.name}: {len(poses)} poses, {frames} frames; virtual view {first.shape[1]}x{first.shape[0]}")
        if frames < len(poses):
            print("   <- fewer frames than poses")
            ok = False
        for gap in a.gaps:
            rel = [np.linalg.inv(poses[i + gap]) @ poses[i] for i in range(len(poses) - gap)]
            t, b = np.array([turn_deg(r) for r in rel]), np.array([np.linalg.norm(r[:3, 3]) for r in rel])
            entry["motion"][str(gap)] = {"turn_med": float(np.median(t)), "turn_p90": float(np.percentile(t, 90)),
                                         "baseline_med_mm": float(np.median(b)), "baseline_p90_mm": float(np.percentile(b, 90))}
            print(f"   gap {gap:3d}: turn median {np.median(t):5.2f} deg (90 % {np.percentile(t, 90):5.2f}), "
                  f"baseline median {np.median(b):6.1f} mm (90 % {np.percentile(b, 90):6.1f})")
        mats = np.array([np.array([float(v) for v in line.split(",")]).reshape(4, 4) for line in open(d / "pose.txt") if line.strip()])
        picks = [(i, i + g) for g in a.gaps + [max(2, g // 3) for g in a.gaps]
                 for i in np.unique(np.linspace(5, len(poses) - g - 6, a.pairs).round().astype(int))]
        errs = {k: {"rot": [], "t": [], "inl": [], "cheir": []} for k in read}
        ratio, samp, motion = [], {k: [] for k in ("f", "f x0.9", "f x1.1")}, []        # motion: (ground-truth baseline, image displacement)
        for i, j in picks:
            pair = P.make_pair(P.c3vd_frame(a.root, d.name, i), P.c3vd_frame(a.root, d.name, j), size, K, K, None, name="x")
            k0, k1 = suite.match("sift", pair.image0, pair.image1)
            if len(k0) < 9:
                continue
            est = M.estimate_pose_poselib(k0, k1, pair.K0, pair.K1, 1.0)
            if est is None:
                continue
            R, t, inl = est
            T0 = read[APPLIED](mats[i], mats[j])
            if len(errs[APPLIED]["rot"]) == 0:                 # a reading whose translation is exactly zero is no pose: dropped once
                if np.linalg.norm(T0[:3, 3]) < 1e-12:           # ... unless it is the one the loader applies: then that is a FAIL
                    print("   <- the applied reading has no translation at all: pose.txt is not what the loader assumes")
                    ok = False
                for name in [n for n, fn in read.items() if n != APPLIED and np.linalg.norm(fn(mats[i], mats[j])[:3, 3]) < 1e-12]:
                    read.pop(name)
                    errs.pop(name)
                    tot.pop(name, None)
            if int(np.sum(inl)) >= 30 and turn_deg(T0) >= 3.0:
                ratio.append(turn_deg(np.block([[R, np.zeros((3, 1))], [np.zeros((1, 3)), 1.0]])) / turn_deg(T0))
            ki0, ki1 = np.asarray(k0)[np.asarray(inl) > 0], np.asarray(k1)[np.asarray(inl) > 0]
            if len(ki0) >= 30:
                motion.append((float(np.linalg.norm(T0[:3, 3])), float(np.median(np.linalg.norm(ki1 - ki0, axis=1)))))
            for name, fn in list(read.items()):
                T = fn(mats[i], mats[j])
                e_r, e_t = M.pose_errors(T, R, t)
                errs[name]["rot"].append(e_r)
                errs[name]["t"].append(e_t)
                errs[name]["inl"].append(int(np.sum(inl)))
                errs[name]["cheir"].append(cheirality(pair.K0, T, ki0, ki1) if len(ki0) >= 30 else np.nan)   # few inliers: a coin toss
            if len(ki0) >= 8:
                for name, f in (("f", 1.0), ("f x0.9", 0.9), ("f x1.1", 1.1)):
                    samp[name].append(float(np.median(sampson_px(np.diag([f, f, 1.0]) @ pair.K0, T0, ki0, ki1))))
        def med(v):
            v = np.asarray(v, np.float64)
            return float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")

        entry["poses_checked"] = {n: {"median_rot_err": med(e["rot"]), "median_t_err": med(e["t"]),
                                      "within_5_deg": float((np.asarray(e["rot"]) <= 5).mean()), "median_inliers": float(np.median(e["inl"])),
                                      "cheirality": med(e["cheir"])}
                                  for n, e in errs.items() if e["rot"]}
        for n, e in errs.items():
            if e["rot"]:
                tot[n].append((med(e["rot"]), med(e["t"]), float((np.asarray(e["rot"]) <= 5).mean()), med(e["cheir"])))
        if entry["poses_checked"]:
            v = entry["poses_checked"][APPLIED]
            best = min((x["median_rot_err"], n) for n, x in entry["poses_checked"].items())
            print(f"   SIFT against the ground truth ({len(errs[APPLIED]['rot'])} pairs gave a pose; median {v['median_inliers']:.0f} inliers): "
                  f"applied reading {v['median_rot_err']:.2f} deg rotation error, {100 * v['within_5_deg']:.1f} % within 5 deg, "
                  f"in front of both cameras {100 * v['cheirality']:.0f} % of the inliers; best rotation of all readings {best[1]} with {best[0]:.2f} deg")
        if ratio:
            r = np.array(ratio)
            entry["turn_ratio"] = {"median": float(np.median(r)), "p10": float(np.percentile(r, 10)), "p90": float(np.percentile(r, 90)), "n": int(len(r))}
            print(f"   turn read off the images / turn of the ground truth ({len(r)} pairs): median {np.median(r):.2f} "
                  f"(10-90 % {np.percentile(r, 10):.2f} .. {np.percentile(r, 90):.2f})")
        if len(motion) >= 12:                                # the frames must move when the ground truth moves, and only then
            m = np.asarray(motion)
            rank = lambda v: np.argsort(np.argsort(v))  # noqa: E731
            corr = float(np.corrcoef(rank(m[:, 0]), rank(m[:, 1]))[0, 1])
            low = m[m[:, 0] <= np.percentile(m[:, 0], 25)]
            entry["motion_sync"] = {"rank_correlation": corr, "pairs": int(len(m)), "baseline_min_mm": float(m[:, 0].min()),
                                    "displacement_of_the_quarter_with_the_least_baseline_px": float(np.median(low[:, 1]))}
            print(f"   frames against poses ({len(m)} pairs): rank correlation of the ground-truth baseline with the image displacement "
                  f"{corr:+.2f} (must be clearly positive); the quarter with the least baseline ({low[:, 0].max():.1f} mm or less) moves "
                  f"{np.median(low[:, 1]):.1f} px (median)")
        if samp["f"]:
            entry["sampson"] = {k: float(np.mean(v)) for k, v in samp.items()}
            print("   Sampson distance of the inliers under the pose (px): " + "  ".join(f"{k} {entry['sampson'][k]:.2f}" for k in samp))
    plain = [k for k in tot if " | " not in k]              # the readings that survived (a degenerate one was dropped in the loop)
    if tot[APPLIED]:
        print("== over all sequences: mean of the per-sequence medians (rotation / translation-direction error, share within 5 deg)")
        err = lambda k: float(np.mean([t[0] for t in tot[k]]))  # noqa: E731
        share = lambda k: float(np.mean([t[2] for t in tot[k]]))  # noqa: E731
        rank = sorted((k for k in tot if tot[k]), key=err)
        cheir = lambda k: float(np.nanmean([t[3] for t in tot[k]]))  # noqa: E731
        for name in rank[:4] + [n for n in plain if n not in rank[:4] and tot[n]]:
            t = np.asarray(tot[name])
            print(f"   {name:50s} {t[:, 0].mean():6.2f}  {t[:, 1].mean():6.2f}   {100 * t[:, 2].mean():5.1f} %   in front of both cameras {100 * cheir(name):5.1f} %")
        best_name = rank[0]
        terr = lambda k: float(np.mean([t[1] for t in tot[k]]))  # noqa: E731
        level = err(APPLIED) <= err(best_name) + 0.3 or share(APPLIED) >= share(best_name) - 0.05
        others = [n for n in plain if n != APPLIED]
        beats = all(err(APPLIED) <= err(n) - 0.5 or share(APPLIED) >= share(n) + 0.10 for n in others)
        # a reading with the same rotation but another translation (the pose read backwards): the images' translation direction decides
        twins = [n for n in others if err(n) <= err(APPLIED) + 0.3]
        twin_ok = all(terr(APPLIED) <= terr(n) + 2.0 for n in twins)
        # the camera barely turns between two frames, so the rotation cannot tell the readings apart: the direction of the
        # motion does -- under the right reading the matches lie in front of both cameras, under a reversed one behind them
        others_cheir = [cheir(n) for n in others if tot[n]]
        direction = cheir(APPLIED) >= 0.65 and (not others_cheir or cheir(APPLIED) >= max(others_cheir) + 0.15)
        verdict = level and (beats or direction) and (twin_ok or direction)
        print(f"pose convention: {'PASS' if verdict else 'FAIL'} (the benchmark applies '{APPLIED}': rotation {err(APPLIED):.2f} deg, translation "
              f"direction {terr(APPLIED):.2f} deg, in front of both cameras {100 * cheir(APPLIED):.0f} % of the inliers; the best rotation of all "
              f"{len(rank)} readings is '{best_name}' with {err(best_name):.2f} deg"
              + (f"; readings with the same rotation: " + ", ".join(f"{n} {terr(n):.2f} deg / {100 * cheir(n):.0f} % in front" for n in twins) if twins else "")
              + (f"; the other plain readings have " + ", ".join(f"{100 * c:.0f} %" for c in others_cheir) + " in front" if others_cheir else "") + ")")
        report["convention"] = {"pass": bool(verdict), "applied": APPLIED, "best": best_name,
                                "mean_median_rot_err": {k: err(k) for k in plain if tot[k]},
                                "mean_median_t_err": {k: terr(k) for k in plain if tot[k]},
                                "mean_median_cheirality": {k: cheir(k) for k in plain if tot[k]}}
        ok = ok and verdict
    elif folders:
        print("FAIL: no pair gave a relative pose from SIFT -- nothing could be checked")
        ok = False
    off = [s for s, e in report["sequences"].items() if e.get("turn_ratio", {}).get("n", 0) >= 10 and not 0.8 <= e["turn_ratio"]["median"] <= 1.25]
    checked = [s for s, e in report["sequences"].items() if e.get("turn_ratio", {}).get("n", 0) >= 10]
    if checked:
        print(f"== rate of the ground truth (turn ratio within 0.8 .. 1.25 on {len(checked) - len(off)} of {len(checked)} sequences that could be checked)")
        for s in off:
            print(f"   {s}: median turn ratio {report['sequences'][s]['turn_ratio']['median']:.2f}   <- NOT at the rate of the images")
        if off:
            print(f"rate of the ground truth: FAIL on {', '.join(off)}")
            ok = False
    s_f = [e["sampson"]["f"] for e in report["sequences"].values() if "sampson" in e]
    if s_f:
        worst = max(e["sampson"]["f"] / min(e["sampson"].values()) for e in report["sequences"].values() if "sampson" in e)
        print(f"== virtual pinhole view: the model's focal is the best or within 15 % of the best on every sequence: "
              f"{'PASS' if worst <= 1.15 else 'FAIL'} (worst ratio {worst:.2f})")
        ok = ok and worst <= 1.15
    sync = {s: e["motion_sync"] for s, e in report["sequences"].items() if "motion_sync" in e}
    if sync:
        bad = [s for s, v in sync.items() if v["rank_correlation"] < 0.3]
        print(f"== frames against poses: rank correlation of baseline and displacement on {len(sync)} sequences: "
              + " ".join(f"{s.split('_')[0]}_{s.split('_')[1]} {v['rank_correlation']:+.2f}" for s, v in sync.items()))
        print("frames against poses: " + ("PASS" if not bad else f"FAIL on {', '.join(bad)} (the poses do not move with the frames)"))
        ok = ok and not bad
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print("wrote", a.json)
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
