"""Figure 1 of the paper: what ego-motion decoupling does to feature extraction and matching.
Rendered from real data on the cloud (run by job 207_fig_intro):

  row A -- the decomposition of Eq. (1) made visible: on a MegaDepth-1500 pair with ground-truth
           depth and pose, the exact ego-motion flow (dominant, global) and the residual flow
           (local, small; amplified 8x to be visible at all) as quiver fields on image A;
  row B -- the same pair with image B rolled by 90 degrees: the frozen EfficientLoFTR matches
           without a prior (collapse) and behind the EpiHDec de-roll (restored), with the
           measured pose error and the decoupler's roll estimate annotated.

    python tools/fig_intro.py --root <megadepth_1500> --ckpt <s3 checkpoint> --out <figures dir>
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from egomatch.bench import arms as A                                    # noqa: E402
from egomatch.bench import metrics as M                                 # noqa: E402
from egomatch.bench.epihdec import EpiHDecRunner                        # noqa: E402
from egomatch.bench.matchers import Matchers                            # noqa: E402
from egomatch.bench.pairs import load_pairs                             # noqa: E402
from run_bench import dense_gt                                          # noqa: E402


def quiver(ax, image, flow, step=36, scale=1.0, color="map", clim=(0, 120), title=""):
    gy, gx = np.mgrid[0:image.shape[0], 0:image.shape[1]]
    u, v = flow[..., 0], flow[..., 1]
    mag = np.hypot(u, v)
    ax.imshow(image)
    sl = np.s_[step // 2::step, step // 2::step]
    q = dict(scale=900 * scale, scale_units="width", width=0.0030, angles="xy")
    if color == "map":
        ax.quiver(gx[sl], gy[sl], u[sl], v[sl], mag[sl], cmap="turbo", clim=clim, **q)
    else:
        ax.quiver(gx[sl], gy[sl], u[sl], v[sl], color=color, **q)
    ax.set_title(title, fontsize=8)
    ax.set_axis_off()


def matches(ax, image0, image1, k0, k1, K0, K1, T, title):
    """Two images side by side with the correspondences drawn across the gap."""
    ax.imshow(np.concatenate([image0, image1], axis=1))
    est = M.pose_from_matches(np.asarray(k0), np.asarray(k1), K0, K1, T, raw=True) if len(k0) else {}
    if "est_R" in est:
        w = np.asarray(image0).shape[1]
        for p0, p1 in zip(np.asarray(k0)[::3], np.asarray(k1)[::3]):
            ax.plot([p0[0], p1[0] + w], [p0[1], p1[1]], c=(0.10, 0.60, 0.95, 0.55), lw=0.35, zorder=1)
        ax.scatter(np.asarray(k0)[::3, 0], np.asarray(k0)[::3, 1], s=1.1, c="yellow", zorder=2)
        ax.scatter(np.asarray(k1)[::3, 0] + w, np.asarray(k1)[::3, 1], s=1.1, c="yellow", zorder=2)
    err = est.get("pose_err_poselib", 90.0)
    ax.set_title(f"{title} -- {len(k0)} matches, pose err {err:.1f}$^\\circ$", fontsize=8)
    ax.set_axis_off()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="megadepth_1500")
    p.add_argument("--ckpt", required=True, help="a trained EpiHDec checkpoint")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--index", type=int, default=18)
    p.add_argument("--roll", type=float, default=90.0)
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = load_pairs("megadepth1500", args.root, (840, 840), step=1, workers=2, max_pairs=args.index + 1)
    pair = pairs[args.index]
    uv1, reliable = dense_gt(pair)                                     # the full motion, from depth + pose
    ego, _ = A.ego_flow(pair)                                          # the camera term, exact from depth + pose
    gy, gx = np.mgrid[0:pair.image0.shape[0], 0:pair.image0.shape[1]]
    grid = np.stack([gx, gy], -1).astype(np.float32)
    residual = (uv1 - grid) - ego
    residual[~reliable] = 0

    rolled = A.roll_pair(pair, args.roll)
    suite = Matchers(["eloftr"], device="cuda")
    runner = EpiHDecRunner(args.ckpt, device="cuda", size=(512, 640))
    est = runner.run(rolled, args.roll)
    priors = A.Priors(rolled, np.random.default_rng([0, 0, int(args.roll * 10)]))
    k0_raw, k1_raw = A.run_arm(suite, "eloftr", "raw", rolled, args.roll, priors)
    k0_ours, k1_ours = A.run_arm(suite, "eloftr", "deroll_model", rolled, args.roll, priors, est=est)

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.6), dpi=300)
    # the decoupler's roll estimate, annotated inside the restored panel
    axes[1, 1].text(0.02, 0.03, f"estimated roll {est['roll']:.1f}$^\circ$ (true {args.roll:.0f}$^\circ$), gate {est['gate']:.2f}",
                    transform=axes[1, 1].transAxes, fontsize=8, color="white",
                    bbox=dict(facecolor="black", alpha=0.55, pad=2))
    quiver(axes[0, 0], pair.image0, ego, title=r"camera ego-motion $\mathbf{f}_{\mathrm{ego}}$ (exact)")
    quiver(axes[0, 1], pair.image0, residual, scale=1 / 64, color="crimson",
           title=r"residual $\mathbf{f}_{\mathrm{res}}$ (amplified $64\times$)")
    matches(axes[1, 0], rolled.image0, rolled.image1, k0_raw, k1_raw, rolled.K0, rolled.K1, rolled.T_0to1,
            title=f"frozen ELoFTR, $B$ rolled {args.roll:.0f}$^\\circ$")
    matches(axes[1, 1], rolled.image0, rolled.image1, k0_ours, k1_ours, rolled.K0, rolled.K1, rolled.T_0to1,
            title=f"+ EpiHDec de-roll (est.\\ roll {est['roll']:.1f}$^\\circ$)")
    fig.tight_layout(pad=0.4)
    os.makedirs(args.out, exist_ok=True)
    fig.savefig(os.path.join(args.out, "fig_intro.pdf"))
    fig.savefig(os.path.join(args.out, "fig_intro.png"))
    print("wrote", os.path.join(args.out, "fig_intro.pdf"), "| decoupler roll est", est["roll"], "gate", est["gate"])


if __name__ == "__main__":
    main()
