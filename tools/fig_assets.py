"""Clean PNG assets for the HTML-composed framework figure (Figure 2): thumbnails and the signature module
overlays, rendered from a real pair by EpiHDec.  Job 209 writes them to results/figures/assets/.

  imgA.png        image A (840x840 crop-free, downscaled to 420)
  imgB.png        image B rolled by 90 degrees
  imgB_derolled.png  image B after the estimated de-roll
  overlay.png     transparent overlay for image B: the anisotropic search ellipses along the epipolar rays
                  (the prior EpiHDec computes), full 840x840 resolution, alpha background
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from egomatch.bench import arms as A                                    # noqa: E402
from egomatch.bench.epihdec import EpiHDecRunner                        # noqa: E402
from egomatch.bench.pairs import load_pairs                             # noqa: E402

ACCENT = (43 / 255, 108 / 255, 176 / 255)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--index", type=int, default=18)
    p.add_argument("--roll", type=float, default=90.0)
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    def tonp(x):
        return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x, np.float32)

    os.makedirs(args.out, exist_ok=True)
    pairs = load_pairs("megadepth1500", args.root, (840, 840), step=1, workers=2, max_pairs=args.index + 1)
    pair = pairs[args.index]
    rolled = A.roll_pair(pair, args.roll)
    est = EpiHDecRunner(args.ckpt, device="cuda", size=(512, 640)).run(rolled, args.roll)
    prior = est["prior"]
    derolled = A.roll_pair(rolled, -float(est["roll"]))

    for name, img in (("imgA", pair.image0), ("imgB", rolled.image1), ("imgB_derolled", derolled.image1)):
        fig = plt.figure(figsize=(4.2, 4.2), dpi=200)
        a = fig.add_axes([0, 0, 1, 1]); a.imshow(img); a.axis("off")
        fig.savefig(os.path.join(args.out, name + ".png"), transparent=False)
        plt.close(fig)

    # the transparent overlay: cells of A, their targets on B, anisotropic ellipses along the rays
    flow = tonp(prior.flow)[0].transpose(1, 2, 0)
    H, W = flow.shape[:2]
    lvp = tonp(prior.log_var_perp)[0, 0]
    lva = tonp(prior.log_var_para)[0, 0]
    step = 26
    ys, xs = np.mgrid[8:H:step, 8:W:step]
    cells = np.stack([xs.ravel(), ys.ravel()], -1).astype(np.float32)
    targets = cells + flow[ys, xs].reshape(-1, 2)
    sp = np.clip(np.sqrt(np.exp(lvp[ys, xs].ravel())), 2, 40)
    sl = np.clip(np.sqrt(np.exp(lva[ys, xs].ravel())), 2, 60)

    from matplotlib.patches import Ellipse
    fig = plt.figure(figsize=(8.4, 8.4), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off"); ax.set_aspect("equal")
    n = 0
    for (cx, cy), (tx, ty), s0, s1 in zip(cells, targets, sp, sl):
        if not (12 < tx < W - 12 and 12 < ty < H - 12):
            continue
        ang = np.degrees(np.arctan2(ty - cy, tx - cx))
        ax.plot([cx, tx], [cy, ty], c=ACCENT, lw=0.7, alpha=0.35)
        ax.add_patch(Ellipse((tx, ty), max(s1, 9), max(s0, 5), angle=ang, fill=False, ec=ACCENT, lw=1.1, alpha=0.95))
        n += 1
        if n >= 260:
            break
    fig.savefig(os.path.join(args.out, "overlay.png"), transparent=True)
    plt.close(fig)
    print("wrote 4 assets to", args.out, "| ellipses", n, "| roll est", float(est["roll"]))


if __name__ == "__main__":
    main()
