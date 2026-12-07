"""Deeper look at the repackaged MegaDepth: EXR header, depth value histogram, cross-view depth consistency.

usage: python -I inspect_repack2.py <scene_dir>
"""
import glob
import os
import struct
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inspect_repack import gt_flow, read_camera  # noqa: E402


def exr_header(path):
    raw = open(path, "rb").read(4096)
    assert raw[:4] == b"\x76\x2f\x31\x01", "not an EXR"
    pos, attrs = 8, {}
    while raw[pos] != 0:
        end = raw.index(b"\0", pos)
        name = raw[pos:end].decode()
        pos = end + 1
        end = raw.index(b"\0", pos)
        typ = raw[pos:end].decode()
        pos = end + 1
        size = struct.unpack("<i", raw[pos:pos + 4])[0]
        pos += 4
        attrs[name] = (typ, raw[pos:pos + size])
        pos += size
        if name == "channels":
            ch, p = [], 0
            while attrs[name][1][p] != 0:
                e = attrs[name][1].index(b"\0", p)
                ch.append(attrs[name][1][p:e].decode())
                p = e + 1 + 16
            attrs["channel_list"] = ch
    box = lambda b: struct.unpack("<4i", b)  # noqa: E731
    out = {"channels": attrs.get("channel_list"), "displayWindow": box(attrs["displayWindow"][1]),
           "dataWindow": box(attrs["dataWindow"][1]), "attribute_names": [k for k in attrs if k != "channel_list"]}
    for k in attrs:
        if k not in ("channels", "displayWindow", "dataWindow", "channel_list") and isinstance(attrs[k], tuple):
            v = attrs[k][1]
            out[k] = struct.unpack("<f", v)[0] if len(v) == 4 else v[:200]
    return out


def main():
    scene = sys.argv[1]
    files = sorted(glob.glob(os.path.join(scene, "*", "*.jpg.jpg")))
    print(f"===== {scene}: {len(files)} images")
    print("EXR header:", {k: v for k, v in exr_header(files[0][:-4] + ".exr").items()})
    cams = [read_camera(f[:-4] + ".safetensor") for f in files]
    c2w = np.stack([np.asarray(c["cam2world"], np.float64) for c in cams])
    K = np.stack([np.asarray(c["intrinsics"], np.float64) for c in cams])
    depths = {}
    for f in files:
        d = cv2.imread(f[:-4] + ".exr", cv2.IMREAD_UNCHANGED)
        depths[f] = d if d is None else (d if d.ndim == 2 else d[..., 0])
    rng = np.random.default_rng(1)
    picks = [files[k] for k in rng.choice(len(files), 6, replace=False)]
    for f in picks:
        d = depths[f]
        fin = d[np.isfinite(d)]
        neg = (fin <= -0.999).mean() * 100
        zero = (fin == 0).mean() * 100
        pos = fin[fin > 1e-6]
        print(f"  {os.path.basename(f)[:30]:30s} ==-1: {neg:5.1f}%  ==0: {zero:5.1f}%  >0: {pos.size / fin.size * 100:5.1f}%"
              + (f"  >0 range [{pos.min():.4g}, {pos.max():.4g}] p5/50/95 = {np.percentile(pos, 5):.3g}/{np.median(pos):.3g}/{np.percentile(pos, 95):.3g}" if pos.size else ""))
    # cross-view depth consistency on the pair with the most covisible valid pixels among random pairs
    best = None
    centers = c2w[:, :3, 3]
    stats = []
    for _ in range(300):
        i, j = rng.integers(0, len(files), 2)
        if i == j:
            continue
        d0, d1 = depths[files[i]], depths[files[j]]
        T = np.linalg.inv(c2w[j]) @ c2w[i]
        flow, valid = gt_flow(d0, K[i], K[j], T, d0.shape)
        valid &= d0 > 1e-6
        if valid.sum() < 2000:
            continue
        xs = (np.arange(d0.shape[1])[None] + flow[..., 0])
        ys = (np.arange(d0.shape[0])[:, None] + flow[..., 1])
        z1 = (flow[..., 1] + ys) * 0  # placeholder
        # depth of the projected 3-D point in camera 1
        h, w = d0.shape
        gy, gx = np.mgrid[0:h, 0:w].astype(np.float64)
        pts = np.stack([(gx - K[i][0, 2]) / K[i][0, 0] * d0, (gy - K[i][1, 2]) / K[i][1, 1] * d0, d0], -1)
        p1 = pts @ T[:3, :3].T + T[:3, 3]
        d1s = cv2.remap(d1.astype(np.float32), xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_NEAREST)
        m = valid & (np.abs(p1[..., 2]) > 1e-6)
        ratio = d1s[m] / p1[..., 2][m]
        good = np.isfinite(ratio) & (ratio > 0)
        if good.sum() < 2000:
            continue
        r = ratio[good]
        med = float(np.median(r))
        cons = float(np.mean(np.abs(np.log(np.clip(r, 1e-6, 1e6))) < np.log(1.1)))
        rot = np.degrees(np.arccos(np.clip((np.trace(c2w[i, :3, :3].T @ c2w[j, :3, :3]) - 1) / 2, -1, 1)))
        dist = float(np.linalg.norm(centers[i] - centers[j]))
        stats.append((int(good.sum()), med, cons, rot, dist, os.path.basename(files[i])[:22], os.path.basename(files[j])[:22], float(np.median(d0[d0 > 0])), float(np.median(d1[d1 > 0]))))
    stats.sort(key=lambda s: -s[0])
    print("  cross-view depth check (top-10 pairs by number of valid covisible samples):")
    print("    samples  median(z_B / z_proj)  frac within 10%   rot(deg)  baseline   depth_med(A)  depth_med(B)")
    for s in stats[:10]:
        print(f"    {s[0]:7d}  {s[1]:12.4f}          {s[2] * 100:5.1f}%      {s[3]:6.2f}  {s[4]:7.3f}   {s[7]:8.3f}      {s[8]:8.3f}   {s[5]} | {s[6]}")
    if stats:
        print("  median ratio over all tested pairs:", np.round(np.median([s[1] for s in stats]), 4), "| n pairs:", len(stats))


if __name__ == "__main__":
    main()
