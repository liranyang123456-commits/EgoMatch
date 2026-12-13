# (ZCode, 2026-12-12) COPY of tools/prep_megadepth_repack.py: the loop of mine_pairs is written in blocks and, with
# REPACK_JOBS > 1, in forked workers (same arithmetic per point; compared bit for bit with the original on finished
# scenes: tip_extra/repack_fast_test.log).
"""Turn the repackaged MegaDepth (HF ``yslan/3dscene_megadepth``: ``<scene>/<sub>/<base>.jpg.jpg`` + ``.jpg.exr`` depth +
``.jpg.safetensor`` {cam2world, intrinsics}) into the training layout of ``egomatch.data.MegaDepthPairDataset``:

    <dst>/<scene>/<sub>/<base>.jpg.jpg     image (hard link)
    <dst>/<scene>/<sub>/<base>.npy         depth, float16, <= 0 = invalid
    <dst>/indices/<scene>.npz              image_paths, depth_paths, intrinsics, poses (world-to-camera), pair_infos

Pairs are mined by covisibility: points of image A with a valid depth are projected into B; they count when they
fall inside B and B's own depth agrees within ``--depth-tol`` (this removes occluded points).  ``overlap`` is the mean
of the two directions, and images with too little or degenerate depth are dropped.

usage: python tools/prep_megadepth_repack.py --src <megadepth_repack> --dst <megadepth_train> [--scenes 0015 0022]
"""
import argparse
import glob
import json
import os
import struct
import sys
import time

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")       # pip-built OpenCV decodes EXR only with this switch
import cv2  # noqa: E402
import numpy as np  # noqa: E402


import multiprocessing as mp
import os

_SHARED = None


def _cov_rows(a0):
    """Rows a0..a0+step of the covisibility matrix: the loop of the original mine_pairs for these rows."""
    R, t, Kk, pts_w, stack, rows, counts, shapes, depth_tol, wmax, hmax, step = _SHARED
    n = len(counts)
    a1 = min(n, a0 + step)
    hs = np.array([s[0] for s in shapes])[:, None]
    ws = np.array([s[1] for s in shapes])[:, None]
    pmax = int(counts.max()) if n else 1
    B = max(1, min(n, int(os.environ.get("REPACK_BLOCK_J", "1"))))   # target images a block; 1 measured fastest (bench_blocks_zcode.py)
    out = np.zeros((a1 - a0, n))
    for a in range(a0, a1):
        if counts[a] == 0:
            continue
        x = pts_w[a]                                      # (P, 3) in world
        for j0 in range(0, n, B):
            js = slice(j0, min(n, j0 + B))
            xc = np.einsum("jab,pb->jpa", R[js], x) + t[js, None, :]  # (B, P, 3) in camera j
            z = xc[..., 2]
            u = xc[..., 0] / np.maximum(z, 1e-9) * Kk[js, 0, 0, None] + Kk[js, 0, 2, None]
            v = xc[..., 1] / np.maximum(z, 1e-9) * Kk[js, 1, 1, None] + Kk[js, 1, 2, None]
            inside = (z > 0) & (u >= 1) & (u < ws[js] - 2) & (v >= 1) & (v < hs[js] - 2)
            ui = np.clip(np.rint(u).astype(np.int64), 0, wmax - 1)
            vi = np.clip(np.rint(v).astype(np.int64), 0, hmax - 1)
            dj = stack[rows[js], vi, ui]
            ok = inside & (dj > 0) & (np.abs(dj - z) <= np.maximum(depth_tol * z, 1e-6))
            out[a - a0, js] = ok.sum(1) / counts[a]
    return a0, out


def read_camera(path):
    raw = open(path, "rb").read()
    n = struct.unpack("<Q", raw[:8])[0]
    header, body, out = json.loads(raw[8:8 + n]), raw[8 + n:], {}
    for name, meta in header.items():
        a, b = meta["data_offsets"]
        out[name] = np.frombuffer(body[a:b], dtype=np.float64).reshape(meta["shape"])
    return out["cam2world"], out["intrinsics"]


def image_size(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size[1], im.size[0]                          # H, W


def mine_pairs(depths, K, w2c, keep, grid, depth_tol, min_overlap, max_per_image, rng):
    """Covisibility of every ordered pair among ``keep``; returns the list of (i, j, overlap, consistent points)."""
    n = len(keep)
    hmax = max(depths[k].shape[0] for k in keep)
    wmax = max(depths[k].shape[1] for k in keep)
    stack = np.zeros((n, hmax, wmax), np.float32)                # depth maps in one array for gather
    counts = np.zeros(n, np.int64)
    pts_w = [None] * n
    for a, k in enumerate(keep):
        stack[a, :depths[k].shape[0], :depths[k].shape[1]] = depths[k]
        d = depths[k]
        ys, xs = np.mgrid[0:d.shape[0]:grid, 0:d.shape[1]:grid]
        m = d[ys, xs] > 0
        xs, ys, z = xs[m].astype(np.float64), ys[m].astype(np.float64), d[ys, xs][m].astype(np.float64)
        counts[a] = len(xs)
        xc = np.stack([(xs - K[k][0, 2]) / K[k][0, 0] * z, (ys - K[k][1, 2]) / K[k][1, 1] * z, z], -1)
        c2w = np.linalg.inv(w2c[k])
        pts_w[a] = xc @ c2w[:3, :3].T + c2w[:3, 3]
    R = np.stack([w2c[k][:3, :3] for k in keep])
    t = np.stack([w2c[k][:3, 3] for k in keep])
    Kk = np.stack([K[k] for k in keep])
    shapes = [depths[k].shape for k in keep]
    cov = np.zeros((n, n))
    rows = np.arange(n)[:, None]
    # (ZCode, 2026-12-12) the rows of cov are independent: _cov_rows computes them with the arithmetic of the original
    # loop, the target images j in blocks; with REPACK_JOBS > 1 forked workers share the read-only arrays (no second copy).
    global _SHARED
    jobs = max(1, min(n, int(os.environ.get("REPACK_JOBS", "1"))))
    step = max(1, n // (8 * jobs))
    _SHARED = (R, t, Kk, pts_w, stack, rows, counts, shapes, depth_tol, wmax, hmax, step)
    if jobs > 1:
        with mp.get_context("fork").Pool(jobs) as pool:
            for a0, block in pool.imap_unordered(_cov_rows, range(0, n, step)):
                cov[a0:a0 + block.shape[0]] = block
    else:
        for a0 in range(0, n, step):
            _, block = _cov_rows(a0)
            cov[a0:a0 + block.shape[0]] = block
    overlap = 0.5 * (cov + cov.T)
    pairs = []
    for a in range(n):
        for b in range(a + 1, n):
            if overlap[a, b] >= min_overlap:
                pairs.append((a, b, float(overlap[a, b]), int(cov[a, b] * counts[a] + cov[b, a] * counts[b])))
    per_image = {}
    for p in pairs:
        per_image.setdefault(p[0], []).append(p)
        per_image.setdefault(p[1], []).append(p)
    # bound the pairs per image so that a few densely photographed viewpoints do not dominate the mixture
    chosen, seen = set(), {}
    order = np.argsort(-np.array([p[2] for p in pairs]))
    for idx in order:
        p = pairs[idx]
        if seen.get(p[0], 0) >= max_per_image or seen.get(p[1], 0) >= max_per_image:
            continue
        chosen.add(idx)
        seen[p[0]] = seen.get(p[0], 0) + 1
        seen[p[1]] = seen.get(p[1], 0) + 1
    return [pairs[i] for i in sorted(chosen, key=lambda i: (pairs[i][0], pairs[i][1]))]


def process_scene(src, dst, scene, args):
    t0 = time.time()
    subs = sorted(d for d in glob.glob(os.path.join(src, scene, "*")) if os.path.isdir(d))
    images = []
    for sub in subs:
        for f in sorted(glob.glob(os.path.join(sub, "*.jpg.jpg"))):
            base = f[:-len(".jpg.jpg")]
            if os.path.isfile(base + ".jpg.exr") and os.path.isfile(base + ".jpg.safetensor"):
                images.append((os.path.basename(sub), base))
    depths, K, w2c, valid, dropped = [], [], [], [], []
    for sub, base in images:
        c2w, k = read_camera(base + ".jpg.safetensor")
        d = cv2.imread(base + ".jpg.exr", cv2.IMREAD_UNCHANGED)
        d = d if d.ndim == 2 else d[..., 0]
        d = np.where(np.isfinite(d) & (d > 0), d, 0.0).astype(np.float32)
        pos = d[d > 0]
        good = pos.size >= 0.10 * d.size and pos.size > 0 and np.std(pos) > 1e-3 * np.median(pos)
        depths.append(d)
        K.append(k)
        w2c.append(np.linalg.inv(c2w))
        valid.append(bool(good))
        if not good:
            dropped.append(os.path.basename(base))
    keep = [i for i in range(len(images)) if valid[i]]
    print(f"  {scene}: {len(images)} images in {len(subs)} sub-scenes, {len(keep)} with usable depth ({time.time() - t0:.0f}s)", flush=True)
    pairs = mine_pairs(depths, K, w2c, keep, args.grid, args.depth_tol, args.min_overlap, args.max_per_image, args.rng)
    print(f"  {scene}: {len(pairs)} pairs with overlap >= {args.min_overlap} (<= {args.max_per_image} per image) ({time.time() - t0:.0f}s)", flush=True)
    # layout + index
    rel_img, rel_dep, intr, poses, pair_infos, stats = [], [], [], [], [], []
    for a, (sub, base) in enumerate(images):
        if not valid[a]:
            continue
        out_dir = os.path.join(dst, scene, sub)
        os.makedirs(out_dir, exist_ok=True)
        name = os.path.basename(base)
        img_dst = os.path.join(out_dir, name + ".jpg")
        if not os.path.isfile(img_dst):
            os.link(base + ".jpg.jpg", img_dst)
        dep_dst = os.path.join(out_dir, name + ".npy")
        if not os.path.isfile(dep_dst):
            np.save(dep_dst, depths[a].astype(np.float16))
        rel_img.append(f"{scene}/{sub}/{name}.jpg")
        rel_dep.append(f"{scene}/{sub}/{name}.npy")
        intr.append(K[a])
        poses.append(w2c[a])
    # ``pairs`` index the kept images; the file lists below are written in the same (kept) order.
    for a, b, ov, n in pairs:
        pair_infos.append([[a, b], float(ov), int(n)])
        ka, kb = keep[a], keep[b]
        rot = np.degrees(np.arccos(np.clip((np.trace(w2c[ka][:3, :3].T @ w2c[kb][:3, :3]) - 1) / 2, -1, 1)))
        ca, cb = np.linalg.inv(w2c[ka])[:3, 3], np.linalg.inv(w2c[kb])[:3, 3]
        zmed = np.median(depths[ka][depths[ka] > 0])
        stats.append((rot, float(np.linalg.norm(ca - cb) / zmed), ov))
    os.makedirs(os.path.join(dst, "indices"), exist_ok=True)
    np.savez(os.path.join(dst, "indices", f"{scene}.npz"),
             image_paths=np.array(rel_img, dtype=object), depth_paths=np.array(rel_dep, dtype=object),
             intrinsics=np.stack(intr), poses=np.stack(poses), pair_infos=np.array(pair_infos, dtype=object))
    s = np.array(stats) if stats else np.zeros((0, 3))
    summary = {"scene": scene, "images": len(rel_img), "dropped": dropped, "pairs": len(pair_infos),
               "overlap_p10/50/90": np.percentile(s[:, 2], [10, 50, 90]).round(3).tolist() if len(s) else [],
               "rot_deg_p10/50/90/max": np.percentile(s[:, 0], [10, 50, 90, 100]).round(2).tolist() if len(s) else [],
               "baseline_over_depth_p10/50/90": np.percentile(s[:, 1], [10, 50, 90]).round(3).tolist() if len(s) else [],
               "seconds": round(time.time() - t0, 1)}
    print("  " + json.dumps(summary), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--scenes", nargs="+", default=["0015", "0022"])
    ap.add_argument("--grid", type=int, default=8, help="grid stride (px) of the covisibility test points")
    ap.add_argument("--depth-tol", type=float, default=0.10, help="relative depth agreement of a covisible point")
    ap.add_argument("--min-overlap", type=float, default=0.2)
    ap.add_argument("--max-per-image", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.rng = np.random.default_rng(args.seed)
    os.makedirs(args.dst, exist_ok=True)
    summaries = [process_scene(args.src, args.dst, s, args) for s in args.scenes]
    out = os.path.join(args.dst, "indices", "repack_summary.json")
    json.dump(summaries, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    sys.exit(main())
