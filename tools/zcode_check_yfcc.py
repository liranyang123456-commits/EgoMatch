"""Does the YFCC100M benchmark read correctly -- the standard pairs against the scene's own model, pose convention,
intrinsics, depth maps?  (zcode, 2026-12-11; run once on every copy of the data, before any benchmark run on it)

    python tools/zcode_check_yfcc.py --root <datasets>/imc_pt [--scenes buckingham_palace ...] [--pairs-file list]
                                     [--pairs 40] [--size H W] [--device cuda] [--json out.json]

1. per scene: the COLMAP model (camera models and sizes), the images on disk, the depth maps, and how many of the standard
   pairs (SuperGlue's yfcc_test_pairs_with_gt.txt) have both images in the model;
2. the model against the list: the rotation of the model's relative pose and the list's own come from the same
   reconstruction, so they must agree pair by pair (the list's calibration belongs to other image copies and is not used);
3. pose convention: SIFT + poselib on sampled pairs against the reading the loader applies (P1 inv(P0)) and the inverted one;
4. intrinsics: Sampson distance of the SIFT inliers under the ground-truth pose for the model's K, a principal point at the
   image centre, and focal lengths of 0.9x / 1.1x -- the model's K must not lose by a margin;
5. depth maps: size against the image, valid share, and the depth of image 1 where the valid pixels of image 0 land.
Exit status 1 when a check fails; --json keeps the numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomatch.bench import metrics as M  # noqa: E402
from egomatch.bench import pairs as P  # noqa: E402
from egomatch.bench.matchers import Matchers  # noqa: E402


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


def rot_between(Ra, Rb):
    """Angle of Ra Rb^T (stable for small angles, unlike arccos of the trace)."""
    R = np.asarray(Ra) @ np.asarray(Rb).T
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return float(np.degrees(np.arctan2(0.5 * np.linalg.norm(v), 0.5 * (np.trace(R) - 1.0))))


def depth_consistency(pair):
    """(median relative depth error, share within 10 %, share of the valid pixels of image 0 that land on a valid pixel of image 1)."""
    d0, d1 = pair.depth0, pair.depth1
    h, w = d0.shape
    ys, xs = np.nonzero(d0 > 0)
    if len(xs) < 500:
        return None
    X = (np.linalg.inv(pair.K0) @ np.c_[xs, ys, np.ones(len(xs))].T).T * d0[ys, xs][:, None]
    X1 = X @ pair.T_0to1[:3, :3].T + pair.T_0to1[:3, 3]
    z = X1[:, 2]
    ok = z > 0
    uv = (pair.K1 @ X1[ok].T).T
    uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-9)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
    u, v = np.rint(uv[inside, 0]).astype(np.int64), np.rint(uv[inside, 1]).astype(np.int64)      # nearest pixel
    hit = d1[np.clip(v, 0, h - 1), np.clip(u, 0, w - 1)]
    good = hit > 0
    if good.sum() < 500:
        return None
    rel = np.abs(hit[good] - z[ok][inside][good]) / np.maximum(hit[good], 1e-9)
    return float(np.median(rel)), float((rel < 0.1).mean()), float(good.sum() / len(xs))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--pairs-file", default=None, help="the standard list (default: next to the root, see pairs.YFCC_PAIRS_FILE)")
    p.add_argument("--scenes", nargs="*", default=None)
    p.add_argument("--pairs", type=int, default=40, help="pairs per scene for the image checks")
    p.add_argument("--size", type=int, nargs=2, default=None, help="working size H W (default: the benchmark's)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    size = tuple(a.size or P.BENCHMARKS["yfcc"]["size"])
    scenes = tuple(a.scenes or P.YFCC_SCENES)
    pairs_file = P.yfcc_pairs_file(a.root, a.pairs_file)
    listed = P.yfcc_pairs(pairs_file)
    own = {(s, x, y): (K0, K1, T) for s, x, y, K0, K1, T in listed}       # the list's calibration of its own image copies
    suite = Matchers(["sift"], device=a.device)
    report = {"root": a.root, "pairs_file": pairs_file, "size": list(size), "scenes": {}}
    ok = True
    print(f"{scenes} under {a.root}; pairs of {pairs_file}; working size {size[1]}x{size[0]}")
    for scene in scenes:
        folder = Path(a.root, scene, "dense")
        want = [x for x in listed if x[0] == scene]
        entry = {"pairs_listed": len(want)}
        report["scenes"][scene] = entry
        if not (folder / "sparse" / "images.bin").is_file():
            print(f"== {scene}: no COLMAP model under {folder}/sparse")
            entry["missing"] = True
            ok = False
            continue
        cams, imgs = P.colmap_model(str(folder / "sparse"))
        files = {q.name for q in (folder / "images").iterdir()} if (folder / "images").is_dir() else set()
        depth_dir = folder / "stereo" / P.YFCC_DEPTH_DIR
        depths = {q.name[:-3] for q in depth_dir.glob("*.h5")} if depth_dir.is_dir() else set()
        need = {n for x in want for n in x[1:3]}
        usable = [x for x in want if x[1] in imgs and x[2] in imgs]
        stems = {n[:-4] for n in need & set(imgs)}
        entry.update(images_model=len(imgs), images_in_folder=len(files), camera_models={str(k): v for k, v in Counter(c[0] for c in cams.values()).items()},
                     depth_maps=len(depths), images_needed=len(need), images_in_model=len(need & set(imgs)),
                     images_on_disk=len((need & set(imgs)) & files), images_with_depth=len(stems & depths), pairs_usable=len(usable))
        print(f"== {scene}: {len(imgs)} images in the model ({len(files)} on disk), camera models {entry['camera_models']}, {len(depths)} depth maps; "
              f"the standard list has {len(want)} pairs over {len(need)} images: {len(need & set(imgs))} in the model, "
              f"{entry['images_on_disk']} on disk, {entry['images_with_depth']} with a depth map -> {len(usable)} of {len(want)} pairs usable")
        if len(usable) < 0.9 * len(want):
            print("   <- less than 90 % of the standard pairs are usable")
            ok = False
        if entry["images_on_disk"] < len(need & set(imgs)):
            print("   <- images of the model are missing on disk")
            ok = False
        jobs = P.yfcc_jobs(a.root, a.pairs_file, (scene,))
        if not jobs:
            continue
        pick = [jobs[k] for k in np.unique(np.linspace(0, len(jobs) - 1, min(a.pairs, len(jobs))).round().astype(int))]
        first = P._load_yfcc(jobs[0], a.root, size)
        cam0, cam1 = cams[imgs[jobs[0][1]][2]], cams[imgs[jobs[0][2]][2]]
        shape0 = cv2.imread(str(Path(a.root, scene, "dense", "images", jobs[0][1]))).shape[:2]        # before the resize
        shape1 = cv2.imread(str(Path(a.root, scene, "dense", "images", jobs[0][2]))).shape[:2]
        entry["camera_size"] = [int(cam0[2]), int(cam0[1])]
        entry["image_size"] = [int(shape0[0]), int(shape0[1])]
        if (cam0[1], cam0[2]) != (shape0[1], shape0[0]) or (cam1[1], cam1[2]) != (shape1[1], shape1[0]):
            print(f"   <- the model's image size {cam0[1]}x{cam0[2]} / {cam1[1]}x{cam1[2]} is not the size of the images "
                  f"{shape0[1]}x{shape0[0]} / {shape1[1]}x{shape1[0]}")
            ok = False
        rot, inv, lst, agree, inl, samp, dep = [], [], [], [], [], {k: [] for k in ("model", "centred", "f x0.9", "f x1.1")}, []
        for job in pick:
            pair = P._load_yfcc(job, a.root, size)
            agree.append(rot_between(pair.T_0to1[:3, :3], own[(scene, job[1], job[2])][2][:3, :3]))
            k0, k1 = suite.match("sift", pair.image0, pair.image1)
            if len(k0) < 9:
                continue
            est = M.estimate_pose_poselib(k0, k1, pair.K0, pair.K1, 1.0)
            if est is None:
                continue
            R, t, mask = est
            inl.append(int(np.sum(mask)))
            rot.append(M.pose_errors(pair.T_0to1, R, t)[0])
            inv.append(M.pose_errors(np.linalg.inv(pair.T_0to1), R, t)[0])
            lst.append(M.pose_errors(own[(scene, job[1], job[2])][2], R, t)[0])
            ki0, ki1 = np.asarray(k0)[np.asarray(mask) > 0], np.asarray(k1)[np.asarray(mask) > 0]
            if len(ki0) >= 8:
                h, w = pair.image0.shape[:2]
                mats = {"model": pair.K0,
                        "centred": np.array([[pair.K0[0, 0], 0.0, (w - 1) / 2], [0.0, pair.K0[1, 1], (h - 1) / 2], [0.0, 0.0, 1.0]]),
                        "f x0.9": np.diag([0.9, 0.9, 1.0]) @ pair.K0, "f x1.1": np.diag([1.1, 1.1, 1.0]) @ pair.K0}
                for name, Kv in mats.items():
                    samp[name].append(float(np.median(sampson_px(Kv, pair.T_0to1, ki0, ki1))))
            if pair.depth0 is not None and pair.depth1 is not None:
                d = depth_consistency(pair)
                if d:
                    dep.append(d)
        agree = np.asarray(agree)
        entry["model_vs_list_rot_deg"] = {"median": float(np.median(agree)), "p90": float(np.percentile(agree, 90)), "n": int(len(agree))}
        print(f"   model against the list ({len(agree)} pairs): rotation between the two relative poses median {np.median(agree):.3f} deg "
              f"(90 % {np.percentile(agree, 90):.3f})")
        if np.median(agree) > 0.5:
            print("   <- the model's poses do not agree with the standard list: other reconstruction or other images")
            ok = False
        if rot:
            rot, inv, lst, inl = np.asarray(rot), np.asarray(inv), np.asarray(lst), np.asarray(inl)
            entry["pose"] = {"applied": {"median_rot_err": float(np.median(rot)), "within_5_deg": float((rot <= 5).mean())},
                             "inverted": {"median_rot_err": float(np.median(inv)), "within_5_deg": float((inv <= 5).mean())},
                             "list": {"median_rot_err": float(np.median(lst)), "within_5_deg": float((lst <= 5).mean())},
                             "median_inliers": float(np.median(inl)), "pairs": int(len(rot))}
            good = np.median(rot) <= 5.0 and (np.median(rot) <= np.median(inv) - 0.5 or (rot <= 5).mean() >= (inv <= 5).mean() + 0.10)
            print(f"   SIFT against the model pose ({len(rot)} of {len(pick)} pairs gave a pose; median {np.median(inl):.0f} inliers): "
                  f"rotation error median {np.median(rot):.2f} deg, within 5 deg {100 * (rot <= 5).mean():.1f} %; "
                  f"inverted reading {np.median(inv):.2f} deg, {100 * (inv <= 5).mean():.1f} %; "
                  f"the list's own pose {np.median(lst):.2f} deg, {100 * (lst <= 5).mean():.1f} %   {'ok' if good else 'FAIL'}")
            entry["pose"]["pass"] = bool(good)
            ok = ok and good
        if samp["model"]:
            entry["sampson"] = {k: float(np.mean(v)) for k, v in samp.items()}
            worse = entry["sampson"]["model"] > 1.5 * min(entry["sampson"].values())    # a wrong reading loses by far more
            print("   Sampson distance of the inliers under the pose (px): " + "  ".join(f"{k} {entry['sampson'][k]:.2f}" for k in samp)
                  + f"   {'FAIL (the model K loses by a margin)' if worse else 'ok'}")
            ok = ok and not worse
        if dep:
            dep = np.asarray(dep)
            entry["depth"] = {"pairs": int(len(dep)), "rel_err_median": float(np.median(dep[:, 0])), "within_10pct": float(np.mean(dep[:, 1])),
                              "landed_on_valid": float(np.mean(dep[:, 2]))}
            good = np.median(dep[:, 0]) < 0.10
            print(f"   depth maps ({len(dep)} pairs): relative depth error where image 0's valid pixels land in image 1: median "
                  f"{np.median(dep[:, 0]):.3f}, within 10 % {100 * np.mean(dep[:, 1]):.1f} %, landed on a valid pixel {100 * np.mean(dep[:, 2]):.0f} %"
                  f"   {'ok' if good else 'FAIL (depth and poses are not in one scale, or the maps do not belong to these images)'}")
            entry["depth"]["pass"] = bool(good)
            ok = ok and good
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print("wrote", a.json)
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
