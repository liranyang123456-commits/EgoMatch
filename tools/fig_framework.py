"""The framework figure of the paper (Figure 2), rendered from real data: a TIP-style two-tier pipeline whose
modules carry rendered content -- the actual image pair, a DINOv2 token grid, a CNN feature pyramid, the
association blocks with the geometry token, the closed-form solver, the epipolar-parallax prior ACTUALLY computed
by EpiHDec on the pair (anisotropic search ellipses along the epipolar rays on image B), the roll dial with the
estimated angle, the de-rolled canonical frame of the extractor path and the search-space constraint of the
matcher path, ending in the frozen matchers.  Run on the cloud (job 208).

    python tools/fig_framework.py --root <megadepth_1500> --ckpt <s3 checkpoint> --out <figures dir>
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

EDGE, STAGE, RESULT, ACCENT = "#4A5568", "#EEF3FA", "#E9F4EC", "#2B6CB0"


def box(ax, x, y, w, h, title, fill=STAGE, ts=6.0):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.008",
                                fc=fill, ec=EDGE, lw=0.7, zorder=1))
    ax.text(x + w / 2, y + h - 0.010, title, ha="center", va="top", fontsize=ts, fontweight="bold", zorder=5,
            linespacing=1.15)


def arrow(ax, x0, y0, x1, y1, lw=1.0, color=EDGE, rad=0.0):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=lw,
                                 color=color, zorder=2, connectionstyle=f"arc3,rad={rad}"))


def snowflake(ax, x, y, r=0.011):
    for a in (0, 60, 120):
        t = np.radians(a)
        ax.plot([x - r * np.cos(t), x + r * np.cos(t)], [y - r * np.sin(t), y + r * np.sin(t)],
                c=ACCENT, lw=0.8, zorder=6)


def pyramid(ax, x, y, w=0.034, h=0.026):
    from matplotlib.patches import Polygon
    for dx, dy, f in ((0, 0, 1.0), (0.010, 0.013, 0.8), (0.019, 0.026, 0.62)):
        ax.add_patch(Polygon([[x + dx, y + dy], [x + dx + w * f, y + dy], [x + dx + w * f, y + dy + h * f],
                              [x + dx, y + dy + h * f]], closed=True, fc="#DCE7F5", ec=EDGE, lw=0.5, zorder=3))


def prior_render(ax, x, y, w, h, image, cells, targets, s_perp, s_para, title_below=""):
    """Image B inside the box, with the anisotropic search ellipses EpiHDec predicts (image coordinates in)."""
    from matplotlib.patches import Ellipse
    H, W = image.shape[:2]
    ax.imshow(image, extent=(x, x + w, y, y + h), zorder=3)
    sx, sy = w / W, h / H
    n = 0
    for (cx, cy), (tx, ty), sp, sl in zip(cells, targets, s_perp, s_para):
        px, py = x + cx * sx, y + h - cy * sy
        qx, qy = x + tx * sx, y + h - ty * sy
        if not (x + 0.02 * w < qx < x + 0.98 * w and y + 0.02 * h < qy < y + 0.98 * h):
            continue
        ang = np.degrees(np.arctan2(-(qy - py), qx - px))
        major = 0.006 + 0.009 * min(sl / 60.0, 1.0)                       # visual size, anisotropy kept
        minor = 0.003 + 0.003 * min(sp / 40.0, 1.0)
        ax.plot([px, qx], [py, qy], c=ACCENT, lw=0.35, alpha=0.45, zorder=4)
        ax.add_patch(Ellipse((qx, qy), major, minor, angle=ang, fill=False, ec=ACCENT, lw=0.55, zorder=4))
        n += 1
        if n >= 60:
            break
    if title_below:
        ax.text(x + w / 2, y - 0.012, title_below, ha="center", va="top", fontsize=5.8, zorder=5)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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

    pairs = load_pairs("megadepth1500", args.root, (840, 840), step=1, workers=2, max_pairs=args.index + 1)
    pair = pairs[args.index]
    rolled = A.roll_pair(pair, args.roll)
    runner = EpiHDecRunner(args.ckpt, device="cuda", size=(512, 640))
    est = runner.run(rolled, args.roll)
    prior = est["prior"]
    derolled = A.roll_pair(rolled, -float(est["roll"]))

    # the prior in full-image coordinates (the tensors come as (1, C, H, W))
    flow = tonp(prior.flow)[0].transpose(1, 2, 0)                        # (H, W, 2)
    H, W = flow.shape[:2]
    lvp = tonp(prior.log_var_perp)[0, 0]
    lva = tonp(prior.log_var_para)[0, 0]
    step = 30
    ys, xs = np.mgrid[8:H:step, 8:W:step]
    cells = np.stack([xs.ravel(), ys.ravel()], -1).astype(np.float32)
    targets = cells + flow[ys, xs].reshape(-1, 2)
    sp = np.clip(np.sqrt(np.exp(lvp[ys, xs].ravel())), 2, 40)
    sl = np.clip(np.sqrt(np.exp(lva[ys, xs].ravel())), 2, 60)

    fig = plt.figure(figsize=(7.16, 4.9), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # ---- top tier: the EpiHDec pipeline ----------------------------------------------------------
    box(ax, 0.004, 0.64, 0.105, 0.32, "image pair")
    a = fig.add_axes([0.016, 0.850, 0.082, 0.078]); a.imshow(pair.image0); a.axis("off")
    a.text(0.02, 0.84, "$I_A$", transform=a.transAxes, color="white", fontsize=6.5,
           bbox=dict(fc="black", alpha=0.55, pad=1))
    b = fig.add_axes([0.016, 0.676, 0.082, 0.078]); b.imshow(rolled.image1); b.axis("off")
    b.text(0.02, 0.84, "$I_B$", transform=b.transAxes, color="white", fontsize=6.5,
           bbox=dict(fc="black", alpha=0.55, pad=1))
    ax.text(0.056, 0.660, r"$\mathbf{K}_A,\mathbf{K}_B$", ha="center", fontsize=6.0, zorder=5)

    box(ax, 0.122, 0.64, 0.135, 0.32, "hybrid encoder")
    ax.imshow(pair.image0[:230, :310], extent=(0.130, 0.182, 0.835, 0.905), zorder=3)
    g = np.linspace(0, 1, 5)
    ax.scatter((0.130 + 0.052 * g[1:-1]).repeat(3), 0.835 + 0.070 * np.tile(g[1:-1], 3),
               s=1.0, c=ACCENT, zorder=4)
    ax.text(0.156, 0.922, "frozen DINOv2", ha="center", fontsize=5.4, zorder=5)
    snowflake(ax, 0.240, 0.918)
    pyramid(ax, 0.128, 0.700)
    ax.text(0.170, 0.715, "local CNN\nstrides 4/8/16", ha="left", va="center", fontsize=5.4, zorder=5)
    ax.text(0.188, 0.668, "1x1 fusion on the 1/16 grid", ha="center", fontsize=5.4, zorder=5)

    box(ax, 0.270, 0.64, 0.150, 0.32, "global matcher\n(1/16 grid)")
    ax.scatter(0.284 + 0.030 * g[1:-1].repeat(3), 0.822 - 0.045 * np.tile(g[1:-1], 3), s=1.0, c="#7B8794", zorder=3)
    ax.scatter(0.340 + 0.030 * g[1:-1].repeat(3), 0.822 - 0.045 * np.tile(g[1:-1], 3), s=1.0, c="#7B8794", zorder=3)
    for t in np.linspace(0.2, 0.8, 4):
        ax.plot([0.296, 0.348], [0.822 - 0.03 * t, 0.780 - 0.03 * t], c=EDGE, lw=0.4, alpha=0.7, zorder=3)
    ax.text(0.372, 0.802, "association\nblocks x4", ha="center", va="center", fontsize=5.4, zorder=5)
    ax.text(0.372, 0.752, "2-D rotary\nembeddings", ha="center", va="center", fontsize=5.4, zorder=5)
    ax.plot([0.372], [0.712], marker="D", ms=3.5, c=ACCENT, zorder=4)
    ax.text(0.372, 0.696, "geometry token", ha="center", fontsize=5.4, zorder=5)

    box(ax, 0.433, 0.64, 0.115, 0.32, "closed-form\ngeometry")
    ax.text(0.484, 0.822, r"$\mathbf{H}$" "\n" "(weighted LM)", ha="center", va="top",
            fontsize=5.8, zorder=5, linespacing=1.25)
    ax.text(0.484, 0.762, r"5-DoF $\mathbf{E}$, LM", ha="center", fontsize=5.8, zorder=5)
    ax.text(0.484, 0.742, "94 seeds", ha="center", fontsize=5.0, color="#7B8794", zorder=5)
    ax.text(0.524, 0.810, r"$\Sigma_5$", fontsize=6.5, color=ACCENT, zorder=5)

    box(ax, 0.561, 0.64, 0.150, 0.32, "epipolar-ray\nsweep, 1/8")
    prior_render(ax, 0.571, 0.652, 0.130, 0.170, rolled.image1, cells, targets, sp, sl)
    ax.text(0.636, 0.868, "17 hypotheses\nalong every ray", ha="center", va="top", fontsize=5.0, zorder=5,
            linespacing=1.25)

    box(ax, 0.726, 0.64, 0.270, 0.32, "ego-motion prior\n(once per pair)", fill=RESULT, ts=6.0)
    ax.text(0.737, 0.896, r"roll $\theta$   rotation $\mathbf{R}$   direction $\mathbf{u}$   gate $g$",
            fontsize=5.8, va="top", zorder=5)
    ax.text(0.737, 0.868, r"per cell: target $\hat{\mathbf{q}}$, $\sigma_\perp$, $\sigma_\parallel$, rigidity",
            fontsize=5.8, va="top", zorder=5)
    cx, cy, r = 0.945, 0.752, 0.034
    th = np.linspace(0, 2 * np.pi, 64)
    ax.plot(cx + r * np.cos(th), cy + r * np.sin(th), c=EDGE, lw=0.7, zorder=5)
    a0 = np.radians(90 - est["roll"])
    ax.plot([cx, cx + r * np.cos(a0)], [cy, cy + r * np.sin(a0)], c=ACCENT, lw=1.1, zorder=5)
    ax.text(cx, cy - 0.045, rf"$\theta={est['roll']:.0f}^\circ$", ha="center", fontsize=5.8, zorder=5)

    for x in (0.109, 0.257, 0.420, 0.548):
        arrow(ax, x, 0.80, x + 0.012, 0.80)
    arrow(ax, 0.711, 0.80, 0.724, 0.80)

    # ---- bottom tier: the two conditioning paths --------------------------------------------------
    box(ax, 0.10, 0.05, 0.36, 0.46, "extractor in a canonical frame")
    a2 = fig.add_axes([0.115, 0.275, 0.150, 0.150]); a2.imshow(pair.image0); a2.axis("off")
    d2 = fig.add_axes([0.115, 0.095, 0.150, 0.150]); d2.imshow(derolled.image1); d2.axis("off")
    ax.text(0.190, 0.432, "$I_A$", ha="center", fontsize=6.0, zorder=5)
    ax.text(0.190, 0.082, "de-rolled $I_B$", ha="center", fontsize=6.0, zorder=5)
    ax.text(0.290, 0.32, "de-roll by $\\theta$\nrotate by $\\mathbf{H}_\\infty$\ncanonical frame",
            ha="left", va="center", fontsize=5.8, zorder=5)
    ax.text(0.290, 0.15, "no resampling of\nthe matcher's input", ha="left", va="center", fontsize=5.8,
            color="#7B8794", zorder=5)

    box(ax, 0.50, 0.05, 0.36, 0.46, "matcher under the prior")
    prior_render(ax, 0.515, 0.255, 0.150, 0.160, rolled.image1, cells, targets, sp, sl,
                 title_below="the search space of every cell of $I_A$, on $I_B$")
    ax.text(0.690, 0.32, "epipolar bias $b_{ij}$ from\n$\\sigma_\\perp, \\sigma_\\parallel$, rigidity\n"
            "weights $w_i$, gate $g$", ha="left", va="center", fontsize=5.8, zorder=5)

    box(ax, 0.895, 0.05, 0.100, 0.46, "frozen matchers", fill="#F7F7F5")
    for i, name in enumerate(("SP+LG", "ELoFTR", "UFM", "RoMa")):
        y = 0.400 - i * 0.075
        ax.text(0.945, y, name, ha="center", fontsize=5.8, zorder=5)
        snowflake(ax, 0.945, y - 0.018, r=0.008)
    arrow(ax, 0.860, 0.28, 0.893, 0.28)

    arrow(ax, 0.80, 0.64, 0.42, 0.515, rad=0.10)
    arrow(ax, 0.88, 0.64, 0.64, 0.515, rad=-0.06)
    arrow(ax, 0.86, 0.64, 0.93, 0.515, rad=-0.04)

    os.makedirs(args.out, exist_ok=True)
    fig.savefig(os.path.join(args.out, "framework_new.pdf"))
    fig.savefig(os.path.join(args.out, "framework_new.png"))
    print("wrote", os.path.join(args.out, "framework_new.pdf"), "| prior grid", len(cells), "cells")


if __name__ == "__main__":
    main()
