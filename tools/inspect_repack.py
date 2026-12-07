"""Inspect the repackaged MegaDepth (image .jpg, depth .exr, camera .safetensor) and test its geometric consistency.

usage: python -I inspect_repack.py <scene_dir> [<scene_dir> ...]
"""
import glob
import json
import os
import struct
import sys

import cv2
import numpy as np


def read_camera(path):
    raw = open(path, "rb").read()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    body = raw[8 + n:]
    out = {}
    for name, meta in header.items():
        a, b = meta["data_offsets"]
        arr = np.frombuffer(body[a:b], dtype={"F64": np.float64, "F32": np.float32}[meta["dtype"]])
        out[name] = arr.reshape(meta["shape"])
    return out


def read_exr(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return None if img is None else np.asarray(img)


def list_images(scene):
    return sorted(glob.glob(os.path.join(scene, "*", "*.jpg.jpg")))


def gt_flow(depth0, K0, K1, T_0to1, shape):
    """Flow of image-0 pixels into image 1 under X_1 = T_0to1 @ X_0 (OpenCV camera axes)."""
    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    z = depth0.astype(np.float64)
    valid = np.isfinite(z) & (z > 0)
    x_n = (xs - K0[0, 2]) / K0[0, 0]
    y_n = (ys - K0[1, 2]) / K0[1, 1]
    pts = np.stack([x_n * z, y_n * z, z], -1)
    R, t = T_0to1[:3, :3], T_0to1[:3, 3]
    p1 = pts @ R.T + t
    z1 = p1[..., 2]
    u = p1[..., 0] / np.maximum(z1, 1e-9) * K1[0, 0] + K1[0, 2]
    v = p1[..., 1] / np.maximum(z1, 1e-9) * K1[1, 1] + K1[1, 2]
    flow = np.stack([u - xs, v - ys], -1)
    valid &= (z1 > 0) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    return flow, valid


def photometric(im0, im1, flow, valid):
    h, w = valid.shape
    grid = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x, map_y = grid[1] + flow[..., 0].astype(np.float32), grid[0] + flow[..., 1].astype(np.float32)
    warped = cv2.remap(im1, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if mask.sum() < 100:
        return float("nan"), int(mask.sum())
    g0 = cv2.cvtColor(im0, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g1 = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.abs(g0 - g1)[mask].mean()), int(mask.sum())


def main():
    for scene in sys.argv[1:]:
        files = list_images(scene)
        print(f"===== {scene}: {len(files)} images")
        cams = [read_camera(f[:-4] + ".safetensor") for f in files]
        c2w = np.stack([np.asarray(c["cam2world"], np.float64) for c in cams])
        K = np.stack([np.asarray(c["intrinsics"], np.float64) for c in cams])
        centers = c2w[:, :3, 3]
        print("  image sizes:", sorted({cv2.imread(f).shape[:2] for f in files[:: max(1, len(files) // 40)]}))
        print("  K[0]:\n", np.round(K[0], 2))
        print("  fx range", K[:, 0, 0].min().round(2), K[:, 0, 0].max().round(2), "| cx range", K[:, 0, 2].min().round(1), K[:, 0, 2].max().round(1),
              "| aspect fy/fx", (K[:, 1, 1] / K[:, 0, 0]).min().round(4), (K[:, 1, 1] / K[:, 0, 0]).max().round(4))
        print("  camera-center spread (m):", np.round(centers.max(0) - centers.min(0), 2), "| radius", np.round(np.linalg.norm(centers - centers.mean(0), axis=1).max(), 2))
        # last row of cam2world and orthonormality
        print("  c2w last row unique:", np.unique(np.round(c2w[:, 3, :], 5), axis=0)[:3])
        R0 = c2w[:, :3, :3]
        print("  R orthonormality err:", np.abs(np.einsum("nij,nkj->nik", R0, R0) - np.eye(3)).max().round(6), "| det min/max", np.round(np.linalg.det(R0).min(), 5), np.round(np.linalg.det(R0).max(), 5))
        # what the camera z axis looks like (world up?)
        zaxis = R0[:, :, 2]
        print("  optical-axis mean direction:", np.round(zaxis.mean(0), 3), "| spread", np.round(zaxis.std(0), 3))
        # depth stats on a sample
        depths = []
        for f in files[:: max(1, len(files) // 12)]:
            d = read_exr(f[:-4] + ".exr")
            depths.append((f, d))
        for f, d in depths[:3]:
            if d is None:
                print("  EXR unreadable:", f)
                continue
            dd = d if d.ndim == 2 else d[..., 0]
            fin = np.isfinite(dd)
            print(f"  depth {os.path.basename(f)[:28]:28s} shape={d.shape} dtype={d.dtype} min={np.nanmin(dd):.3f} p10={np.nanpercentile(dd[fin], 10):.2f} med={np.nanmedian(dd[fin]):.2f} p90={np.nanpercentile(dd[fin], 90):.2f} max={np.nanmax(dd):.2f} zero/neg={(dd <= 0).mean() * 100:.1f}% nan={(~fin).mean() * 100:.1f}%")
        # pair tests
        rng = np.random.default_rng(0)
        flip = np.diag([1.0, -1.0, -1.0, 1.0])
        results = {"cv": [], "gl": [], "cv_inv": [], "raw": []}
        depth_cache = {}
        n = len(files)
        for _ in range(24):
            i, j = rng.integers(0, n, 2)
            if i == j:
                continue
            im0, im1 = cv2.imread(files[i]), cv2.imread(files[j])
            for k in (i, j):
                if k not in depth_cache:
                    depth_cache[k] = read_exr(files[k][:-4] + ".exr")
            d0 = depth_cache[i]
            d0 = d0 if d0.ndim == 2 else d0[..., 0]
            base = photometric(im0, im1, np.zeros(d0.shape + (2,)), np.ones(d0.shape, bool))
            rot = np.degrees(np.arccos(np.clip((np.trace(c2w[i, :3, :3].T @ c2w[j, :3, :3]) - 1) / 2, -1, 1)))
            dist = np.linalg.norm(centers[i] - centers[j])
            for name, T in (("cv", np.linalg.inv(c2w[j]) @ c2w[i]),
                            ("gl", np.linalg.inv(flip @ c2w[j] @ flip) @ (flip @ c2w[i] @ flip)),
                            ("cv_inv", np.linalg.inv(np.linalg.inv(c2w[i]) @ c2w[j]))):
                flow, valid = gt_flow(d0, K[i], K[j], T, d0.shape)
                err, cnt = photometric(im0, im1, flow, valid)
                results[name].append((err, cnt))
            results["raw"].append((base, rot, dist))
        raw = np.nanmean([r[0] for r in results["raw"]])
        print(f"  photometric |A - B(p+f)| on covisible pixels (lower = correct geometry); unwarped = {raw:.2f}")
        for name in ("cv", "gl", "cv_inv"):
            errs = np.array([r[0] for r in results[name]])
            cov = np.array([r[1] for r in results[name]])
            print(f"    {name:7s}: median err {np.nanmedian(errs):.2f}  mean {np.nanmean(errs):.2f}  better-than-raw {np.nanmean(errs < raw) * 100:.0f}%  median covisible px {np.median(cov):.0f}")


if __name__ == "__main__":
    main()
