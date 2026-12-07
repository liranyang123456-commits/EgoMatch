"""Why are UFM and XFeat weak on MegaDepth-1500 in the bench (pose AUC@5 37.8 / 34.9)?
    1. UFM: MMA, pose AUC@5 and error by flow magnitude of four ways to turn its dense flow into matches.
    2. XFeat / XFeat*: RGB against BGR inputs (the repository's examples feed OpenCV images).
    <main venv python> diag_sparse.py <bench> <root> <step> <n pairs>"""
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, "/data/coding/egomatch")
sys.path.insert(0, "/data/coding/egomatch/tools")
from egomatch.bench import metrics as M  # noqa: E402
from egomatch.bench import pairs as P  # noqa: E402
from egomatch.bench.matchers import Matchers  # noqa: E402
from run_bench import dense_gt  # noqa: E402

bench, root, step, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
pairs = P.load_pairs(bench, root, step=step)[:n]
print(f"{bench}: {len(pairs)} pairs", flush=True)
suite = Matchers(["xfeat", "ufm"], top_k=2048, roma_variant="indoor" if bench == "scannet1500" else "outdoor")
cv2.setNumThreads(4)


def ufm_variants(img0, img1):
    h, w = img0.shape[:2]
    t0 = torch.from_numpy(np.ascontiguousarray(img0)).to(suite.device)
    t1 = torch.from_numpy(np.ascontiguousarray(img1)).to(suite.device)
    with torch.inference_mode():
        out = suite.models["ufm"].predict_correspondences_batched(source_image=t0, target_image=t1)
    flow = out.flow.flow_output[0].float().cpu().numpy()
    covis = out.covisibility.mask[0].float().cpu().numpy()
    res = {}
    for name, spacing, thr, cap in (("s17 cap 2048 (bench)", max(4, min(h, w) // 48), 0.5, 2048), ("s14 > 0.5", 14, 0.5, None),
                                    ("s8 > 0.5", 8, 0.5, None), ("s14 > 0.3", 14, 0.3, None), ("s14 > 0.7", 14, 0.7, None)):
        ys, xs = np.arange(spacing // 2, h, spacing), np.arange(spacing // 2, w, spacing)
        gx, gy = (a.ravel() for a in np.meshgrid(xs, ys))
        scores = covis[gy, gx]
        idx = np.where(scores > thr)[0]
        if len(idx) < 20:
            idx = np.argsort(-scores)[:200]
        elif cap and len(idx) > cap:
            idx = idx[np.argsort(-scores[idx])[:cap]]
        x0, y0 = gx[idx].astype(np.float32), gy[idx].astype(np.float32)
        fx, fy = flow[0, gy[idx], gx[idx]], flow[1, gy[idx], gx[idx]]
        res[name] = (np.stack([x0, y0], 1), np.stack([x0 + fx, y0 + fy], 1))
    return res


stats, by_mag = {}, {}


def add(name, pair, k0, k1, gt):
    uv1, rel = gt
    m = M.mma(k0, k1, uv1, rel)
    pose = M.pose_from_matches(k0, k1, pair.K0, pair.K1, pair.T_0to1, estimators=("poselib",))
    s = stats.setdefault(name, {"n": [], "mma1": [], "mma3": [], "e": [], "rot": [], "t": []})
    s["n"].append(m["n_matches"]); s["mma1"].append(m["mma@1"] if m["n_eval"] else np.nan); s["mma3"].append(m["mma@3"] if m["n_eval"] else np.nan)
    s["e"].append(pose["pose_err_poselib"]); s["rot"].append(pose["rot_err_poselib"]); s["t"].append(pose["t_err_poselib"])
    if name.startswith("s8"):
        x = np.clip(np.rint(k0[:, 0]).astype(int), 0, rel.shape[1] - 1); y = np.clip(np.rint(k0[:, 1]).astype(int), 0, rel.shape[0] - 1)
        r = rel[y, x]
        err = np.linalg.norm(k1 - uv1[y[r], x[r]], axis=1)
        mag = np.linalg.norm(k1[r] - k0[r], axis=1)
        by_mag.setdefault(name, [[], []])
        by_mag[name][0].extend(err.tolist()); by_mag[name][1].extend(mag.tolist())


t0 = time.time()
for i, pair in enumerate(pairs):
    gt = dense_gt(pair)
    for name, (k0, k1) in ufm_variants(pair.image0, pair.image1).items():
        add("ufm " + name, pair, k0, k1, gt)
    for method in ("xfeat", "xfeat_star"):
        for label, (a, b) in (("rgb", (pair.image0, pair.image1)), ("bgr", (np.ascontiguousarray(pair.image0[..., ::-1]), np.ascontiguousarray(pair.image1[..., ::-1])))):
            with torch.inference_mode():
                k0, k1 = suite.match(method, a, b)
            add(f"{method} {label}", pair, k0, k1, gt)
    if (i + 1) % 20 == 0:
        print(f"  {i + 1}/{len(pairs)} pairs, {time.time() - t0:.0f} s", flush=True)

print("variant | n mean | mma@1 | mma@3 | pose AUC@5 | rot<5 % | t<5 % | rot med | t med")
for name, s in stats.items():
    e = np.array(s["e"], float); e = e[np.isfinite(e)]
    rot, t = np.array(s["rot"], float), np.array(s["t"], float)
    print(f"{name:22s} | {np.mean(s['n']):6.0f} | {100 * np.nanmean(s['mma1']):5.1f} | {100 * np.nanmean(s['mma3']):5.1f} | {M.pose_auc(e, (5.0,))['auc@5']:5.1f} | "
          f"{100 * np.mean(rot < 5):5.1f} | {100 * np.mean(t < 5):5.1f} | {np.nanmedian(rot):5.2f} | {np.nanmedian(t):5.2f}")
for name, (err, mag) in by_mag.items():
    err, mag = np.array(err), np.array(mag)
    q = np.quantile(mag, [0, 0.25, 0.5, 0.75, 1.0])
    print(f"{name}: error by flow-magnitude quartile (px):", " | ".join(f"{np.median(err[(mag >= q[j]) & (mag <= q[j + 1])]):.2f} (n={int(((mag >= q[j]) & (mag <= q[j + 1])).sum())})" for j in range(4)),
          f"| within 3 px by quartile:", " | ".join(f"{100 * np.mean(err[(mag >= q[j]) & (mag <= q[j + 1])] <= 3):.0f} %" for j in range(4)))
