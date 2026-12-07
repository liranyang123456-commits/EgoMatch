"""Prepare a two-view matching benchmark from SCARED (Allan et al., ICRA 2021: porcine cadaver laparoscopy, stereo
endoscope, per-frame endoscope poses, structured-light depth of one keyframe per video).

    python tools/prep_scared.py --src /data/.../SCARED --dst <datasets>/scared [--targets 12] [--workers 8]

For every ``<dataset>_<keyframe>`` that has ``data/frame_data.tar.gz`` (per-frame 4x4 camera poses) and
``left_depth_map.tiff`` the keyframe image is located in the video (the frame most similar to ``Left_Image.png``), and
``--targets`` other frames of the video are chosen so that they span the camera motion around the keyframe (frames on
both sides, at least 8 frames away).  The pose convention and the unit of the poses are not documented, so they are
measured: the keyframe depth is reprojected into every target with the four candidates {camera-to-world, world-to-camera}
x {poses in metres, in millimetres} and the candidate with the lowest photometric error wins; it has to agree over the
whole benchmark.  Output: ``<dst>/<dataset>_<keyframe>/`` with ``keyframe.png``, ``depth.npy`` (float16 metres, 0 =
invalid), ``frame_XXXXXX.png`` (left camera) and ``meta.json`` (K, poses, relative poses T_0to1 in metres, the check).
The source is only read.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import os.path as osp
import shutil
import sys
import tarfile
import traceback
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

cv2.setNumThreads(2)
SCALE = 8                                        # photometric check runs on images / 8
CANDIDATES = (("c2w_m", "c2w", 1.0), ("c2w_mm", "c2w", 1e-3), ("w2c_m", "w2c", 1.0), ("w2c_mm", "w2c", 1e-3))   # factor: pose unit -> metre


def read_poses(path):
    poses = {}
    with tarfile.open(path) as tf:
        for name in tf.getnames():
            with tf.extractfile(name) as f:
                d = json.load(f)
            poses[int(osp.basename(name)[10:-5])] = np.array(d["camera-pose"], np.float64)
    return poses


def read_calib(path):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    K = fs.getNode("M1").mat()
    fs.release()
    return np.asarray(K, np.float64)


def small_gray(img, size):
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA).astype(np.float32)


def warp_error(g0, d0, g1, K, T):
    """Mean absolute gray difference between image 0 and image 1 sampled where the depth of image 0 lands under T."""
    h, w = g0.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    ok = d0 > 1e-5
    z = np.where(ok, d0, 1.0)
    X = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)
    X1 = X @ T[:3, :3].T + T[:3, 3]
    z1 = X1[..., 2]
    zz = np.where(np.abs(z1) < 1e-9, 1e-9, z1)
    uu, vv = X1[..., 0] / zz * K[0, 0] + K[0, 2], X1[..., 1] / zz * K[1, 1] + K[1, 2]
    inb = ok & (z1 > 1e-5) & (uu >= 1) & (uu < w - 2) & (vv >= 1) & (vv < h - 2)
    if inb.sum() < 500:
        return float("nan"), float(inb.mean())
    s = cv2.remap(g1, uu.astype(np.float32), vv.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return float(np.abs(g0 - s)[inb].mean()), float(inb.mean())


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def process(job):
    src, dst, rel, n_targets = job
    kf = osp.join(src, rel)
    out = osp.join(dst, rel.replace("/", "_"))
    if osp.isfile(osp.join(out, "meta.json")):
        return rel, "exists", None
    try:
        poses = read_poses(osp.join(kf, "data", "frame_data.tar.gz"))
        K = read_calib(osp.join(kf, "endoscope_calibration.yaml"))
        img_k = cv2.imread(osp.join(kf, "Left_Image.png"))
        depth = cv2.imread(osp.join(kf, "left_depth_map.tiff"), cv2.IMREAD_UNCHANGED)
        depth = (depth[..., 0] if depth.ndim == 3 else depth).astype(np.float32)      # millimetres, NaN = invalid
        depth[~np.isfinite(depth)] = 0.0
        H, W = img_k.shape[:2]
        g_small = small_gray(img_k, (W // SCALE, H // SCALE))
        cap = cv2.VideoCapture(osp.join(kf, "data", "rgb.mp4"))
        n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        scores, i = [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[0] >= 2 * H:                               # left camera on top, right camera below
                s = small_gray(frame[:H], (W // SCALE, H // SCALE))
                scores.append(float(np.mean((s - s.mean()) * (g_small - g_small.mean())) / (s.std() * g_small.std() + 1e-6)))
            else:
                scores.append(-1.0)
            i += 1
        cap.release()
        if len(scores) < 10 or max(scores) < 0.6:
            return rel, f"keyframe not found in the video (best {max(scores) if scores else float('nan'):.3f})", None
        k = int(np.argmax(scores))
        P = {j: poses[j] for j in range(len(scores)) if j in poses}
        if k not in P:
            return rel, f"no pose for keyframe frame {k}", None
        base = {j: float(np.linalg.norm(P[j][:3, 3] - P[k][:3, 3])) for j in P}
        motion = {j: rot_deg(P[j][:3, :3].T @ P[k][:3, :3]) + 0.3 * base[j] for j in P}     # degrees + millimetres x 0.3 (poses in mm)
        targets = []
        for side in (lambda j: j < k, lambda j: j > k):                 # before and after the keyframe (usually at the video start)
            cand = sorted((j for j in P if side(j) and abs(j - k) >= 8 and motion[j] <= 40.0
                           and rot_deg(P[j][:3, :3].T @ P[k][:3, :3]) <= 30.0), key=lambda j: motion[j])
            if len(cand) > n_targets:
                cand = [cand[t] for t in np.unique(np.linspace(0, len(cand) - 1, n_targets).round().astype(int))]
            targets += cand
        cap = cv2.VideoCapture(osp.join(kf, "data", "rgb.mp4"))
        want, frames, i = set(targets), {}, 0
        while want:
            ok, frame = cap.read()
            if not ok:
                break
            if i in want:
                frames[i] = frame[:H] if frame.shape[0] >= 2 * H else frame
                want.discard(i)
            i += 1
        cap.release()
        os.makedirs(out, exist_ok=True)
        d_small = cv2.resize(depth, (W // SCALE, H // SCALE), interpolation=cv2.INTER_NEAREST)
        d_small = np.where((d_small > 3.0) & (d_small < 300.0), d_small, 0.0)   # millimetres; outliers (mm values in the thousands) are dropped
        K_small = K.copy()
        K_small[:2] = K_small[:2] / SCALE
        checks = {name: [] for name, _, _ in CANDIDATES}
        plain, rel_T, info = [], {}, {}
        for j, frame in sorted(frames.items()):
            g1 = small_gray(frame, (W // SCALE, H // SCALE))
            plain.append(float(np.abs(g_small - g1).mean()))
            for name, conv, s in CANDIDATES:
                T = np.linalg.inv(P[j]) @ P[k] if conv == "c2w" else P[j] @ np.linalg.inv(P[k])
                T = T.copy()
                T[:3, 3] *= s
                checks[name].append(warp_error(g_small, d_small / 1000.0, g1, K_small, T)[0])
            info[j] = {"rot_deg": rot_deg(P[j][:3, :3].T @ P[k][:3, :3]), "translation": base[j]}       # millimetres
        def score(name):
            v = np.asarray(checks[name], float)
            return float(np.nanmean(v)) if np.isfinite(v).any() else float("inf")      # nothing visible = worst
        best = min(checks, key=score)
        gains = [1.0 - w / u for w, u in zip(checks["w2c_mm"], plain) if np.isfinite(w) and u > 0]
        conv, s = next((c, sc) for name, c, sc in CANDIDATES if name == best)
        cv2.imwrite(osp.join(out, "keyframe.png"), img_k)
        depth[(depth < 3.0) | (depth > 300.0)] = 0.0
        np.save(osp.join(out, "depth.npy"), (depth / 1000.0).astype(np.float16))
        for j, frame in sorted(frames.items()):
            cv2.imwrite(osp.join(out, f"frame_{j:06d}.png"), frame)
            T = np.linalg.inv(P[j]) @ P[k] if conv == "c2w" else P[j] @ np.linalg.inv(P[k])
            T = T.copy()
            T[:3, 3] *= s                                                # metres, like the depth
            rel_T[j] = T.tolist()
        meta = {"sequence": rel, "keyframe_index": k, "video_frames": len(scores), "match_score": scores[k], "size": [W, H],
                "K": K.tolist(), "poses": {str(j): P[j].tolist() for j in [k] + sorted(frames)}, "T_0to1": {str(j): rel_T[j] for j in sorted(frames)},
                "T_unit": "metres", "convention": best, "photometric": {"unwarped": plain, **{n: [None if not np.isfinite(v) else v for v in vs] for n, vs in checks.items()}},
                "targets": {str(j): info[j] for j in sorted(frames)},
                "gt_median_gain": float(np.median(gains)) if gains else 0.0}            # < 0.1: the tracker was unreliable
        with open(osp.join(out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        summary = {n: round(float(np.nanmean(v)), 2) for n, v in checks.items()}
        return rel, f"ok: keyframe frame {k}/{len(scores)}, {len(frames)} targets, unwarped {np.mean(plain):.1f}, {summary}, best {best}", best
    except Exception:
        return rel, "FAILED " + traceback.format_exc()[-600:], None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--targets", type=int, default=12, help="frames per sequence (half before, half after the keyframe)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--only", default=None, help="comma-separated substrings: keep just these <dataset>/<keyframe>")
    args = p.parse_args()
    jobs = []
    for dataset in sorted(glob.glob(osp.join(args.src, "dataset_*"))):
        for kf in sorted(glob.glob(osp.join(dataset, "keyframe_*"))):
            if osp.isfile(osp.join(kf, "data", "frame_data.tar.gz")) and osp.isfile(osp.join(kf, "left_depth_map.tiff")):
                rel = osp.relpath(kf, args.src)
                if not args.only or any(o in rel for o in args.only.split(",")):
                    jobs.append((args.src, args.dst, rel, args.targets))
    os.makedirs(args.dst, exist_ok=True)
    print(f"{len(jobs)} sequences", flush=True)
    votes = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for rel, message, best in ex.map(process, jobs):
            print(f"{rel:22s} {message}", flush=True)
            votes[best] = votes.get(best, 0) + 1
    print("convention votes:", votes)
    with open(osp.join(args.dst, "conventions.json"), "w") as f:
        json.dump(votes, f, indent=1)
    if len(votes) != 1:
        sys.exit("the pose convention is not the same in every sequence -- inspect meta.json before using the data")


if __name__ == "__main__":
    main()
