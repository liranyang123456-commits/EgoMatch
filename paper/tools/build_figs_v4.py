"""Figures of the TIP manuscript (v4): every plotted number is read from the server records/summaries."""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from recs import per_pair_value, pose_auc5  # noqa: E402
from sota_final import BENCHES, method_cells  # noqa: E402

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figures")
QUAL = os.path.join(FIG, "qual_x")            # rendered on the server with the final EpiHDec-X checkpoint


def qual_meta():
    """file name -> panel record (n, mma@3, pose error) written by tools/qualitative_roll.py"""
    out = {}
    for sub in ("md", "sn", "sim"):
        d = json.load(open(os.path.join(QUAL, sub, "qualitative.json")))
        for p in d["panels"]:
            out[p["file"]] = dict(p, sub=sub)
    return out


QM = qual_meta()


def qpath(fn):
    return os.path.join(QUAL, QM[fn]["sub"], fn)


def badge_of(fn, long=False):
    p = QM[fn]
    mma = p.get("mma@3")
    mma_s = "--" if mma is None or mma != mma else f"{100 * mma:.0f}%"
    if long:
        return f"{p['n']:,} matches, error {p['pose_err_poselib']:.1f}$^\\circ$"
    return f"{p['n']:,} / {mma_s} / {p['pose_err_poselib']:.1f}$^\\circ$"
S = json.load(open(os.path.join(HERE, "sota_final.json")))
ROLLS = [0, 30, 60, 90, 135, 180]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.8, "legend.fontsize": 6.4,
    "xtick.labelsize": 6.6, "ytick.labelsize": 6.6, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "grid.linewidth": 0.4, "grid.alpha": 0.35, "grid.linestyle": "--",
})

# Okabe-Ito palette, one colour per method across every figure
STY = {
    "roma|ours":    dict(c="#009E73", lw=1.9, ls="-", m="o", label="RoMa + EpiHDec-X (ours)"),
    "eloftr|ours":  dict(c="#56B4E9", lw=1.5, ls="-", m="^", label="ELoFTR + EpiHDec-X (ours)"),
    "eloftr|sel":   dict(c="#0072B2", lw=1.3, ls=(0, (4, 1.5)), m="s", label="ELoFTR + EpiHDec-X + Sel (ours)"),
    "romav2|raw":   dict(c="#CC79A7", lw=1.3, ls=(0, (5, 2)), m="P", label="RoMa v2 (retrained)"),
    "loma_r|raw":   dict(c="#E69F00", lw=1.3, ls="-.", m="v", label="LoMa-R (retrained)"),
    "roma|vggt":    dict(c="#D55E00", lw=1.2, ls=":", m="D", label="RoMa + VGGT prior"),
    "roma|raw":     dict(c="#8C8C8C", lw=1.1, ls=(0, (2, 1.5)), m="x", label="RoMa (frozen)"),
    "eloftr|raw":   dict(c="#BDBDBD", lw=1.0, ls=(0, (2, 1.5)), m="x", label="ELoFTR (frozen)"),
}
NAMES = {"md": "MegaDepth-1500", "sn": "ScanNet-1500", "tum": "TUM RGB-D", "7s": "7-Scenes", "sim": "Endoscopy (EgoDeform)",
         "hp": "HPatches"}


def crop_strip(path):
    """drop the white caption strip the server renderer writes on top of each match image"""
    im = np.asarray(Image.open(path).convert("RGB"))
    rows = np.where(im.mean(axis=(1, 2)) < 235)[0]
    top = 0
    for r in range(min(40, im.shape[0])):
        if im[r].mean() > 235:
            top = r + 1
    return im[top + 1:]


# ------------------------------------------------------------------------------------------------ Fig. 1
def fig_intro():
    fig = plt.figure(figsize=(3.5, 3.05))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.80, 0.80, 1.50], hspace=0.22)

    # (a) rendered decomposition: apparent motion = camera ego-motion + scene residual (schematic vector fields)
    axa = fig.add_subplot(gs[0])
    axa.set_xlim(-0.35, 10.1)
    axa.set_ylim(-0.05, 2.55)
    axa.axis("off")
    rng = np.random.default_rng(3)
    gx, gy = np.meshgrid(np.linspace(-1, 1, 6), np.linspace(-0.75, 0.75, 4))
    th = np.deg2rad(22)
    ego_u = (np.cos(th) - 1) * gx - np.sin(th) * gy
    ego_v = np.sin(th) * gx + (np.cos(th) - 1) * gy
    res_u = 0.06 * np.sin(2.4 * gx + 1.1) * (gy > -0.3) + 0.02 * rng.standard_normal(gx.shape)
    res_v = 0.05 * np.cos(2.0 * gy) * (gx > 0.2) + 0.02 * rng.standard_normal(gx.shape)
    tiles = [(0.0, ego_u + res_u, ego_v + res_v, "#333333", "pixel motion"),
             (3.55, ego_u, ego_v, "#0072B2", "camera ego-motion"),
             (7.1, res_u * 3, res_v * 3, "#D55E00", "scene residual ($\\times$3)")]
    for x0, u, v, col, lab in tiles:
        box = FancyBboxPatch((x0, 0.46), 2.9, 1.85, boxstyle="round,pad=0.02,rounding_size=0.12",
                             fc="#F7F7F7", ec="#BBBBBB", lw=0.6)
        axa.add_patch(box)
        px = x0 + 1.45 + gx * 1.05
        py = 1.38 + gy * 0.95
        axa.quiver(px, py, u * 1.05, v * 0.95, color=col, angles="xy", scale_units="xy", scale=1.0, width=0.0055,
                   headwidth=2.6, headlength=2.8, headaxislength=2.5, minlength=0.2)
        axa.text(x0 + 1.45, 0.16, lab, ha="center", va="center", fontsize=6.6, color=col)
    axa.text(3.22, 1.38, "=", ha="center", va="center", fontsize=12, color="#333333")
    axa.text(6.78, 1.38, "+", ha="center", va="center", fontsize=12, color="#333333")
    axa.text(-0.33, 2.45, "(a)", ha="left", va="top", fontsize=7.6, fontweight="bold")

    # (b) the same frozen matcher before / after one EpiHDec pass (real outputs, MegaDepth-1500, 90 deg roll)
    gsb = gs[1].subgridspec(1, 2, wspace=0.06)
    shots = [("megadepth1500_0_r90_eloftr_raw.png", "frozen ELoFTR", "#B2182B"),
             ("megadepth1500_0_r90_eloftr_deroll_model.png", "EpiHDec-X + same ELoFTR", "#1B7837")]
    for i, (fn, title, col) in enumerate(shots):
        badge = badge_of(fn, long=True)
        ax = fig.add_subplot(gsb[i])
        ax.imshow(crop_strip(qpath(fn)))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(col)
            sp.set_linewidth(1.1)
        ax.set_title(title, fontsize=6.8, color=col, pad=1.5)
        ax.text(0.5, 0.04, badge, transform=ax.transAxes, ha="center", va="bottom", fontsize=6.0, color="white",
                bbox=dict(boxstyle="round,pad=0.15", fc=col, ec="none", alpha=0.9))
        if i == 0:
            ax.text(-0.075, 1.02, "(b)", transform=ax.transAxes, ha="left", va="bottom", fontsize=7.6, fontweight="bold")

    # (c) MegaDepth-1500 roll sweep on identical pairs
    ax = fig.add_subplot(gs[2])
    pr = S["per_roll"]["md"]
    order = ["eloftr|raw", "roma|raw", "roma|vggt", "romav2|raw", "loma_r|raw", "eloftr|ours", "roma|ours"]
    ends = {}
    for k in order:
        st = STY[k]
        y = pr[k]
        ax.plot(ROLLS, y, ls=st["ls"], color=st["c"], lw=st["lw"], marker=st["m"], ms=2.6, zorder=3 if "ours" in k else 2)
        ends[k] = y[-1]
    short = {"eloftr|raw": "ELoFTR", "roma|raw": "RoMa", "roma|vggt": "RoMa+VGGT", "romav2|raw": "RoMa v2",
             "loma_r|raw": "LoMa-R", "eloftr|ours": "ELoFTR+ours", "roma|ours": "RoMa+ours"}
    # label line ends without a legend box, nudged apart
    ys = sorted(((ends[k], k) for k in order), key=lambda t: t[0])
    placed = []
    for y, k in ys:
        yy = y
        for p in placed:
            if abs(yy - p) < 5.8:
                yy = p + 5.8
        placed.append(yy)
        ax.text(184, yy, short[k], fontsize=6.0, color=STY[k]["c"], va="center", ha="left",
                fontweight="bold" if "ours" in k else "normal")
    ax.set_xlim(-5, 182)
    ax.set_xticks(ROLLS)
    ax.set_xticklabels([f"{r}$^\\circ$" for r in ROLLS])
    ax.set_ylim(-3, 90)
    ax.set_ylabel("Pose AUC@5 (%)")
    ax.set_xlabel("In-plane camera roll of image $B$", labelpad=1)
    ax.grid(True, axis="y")
    ax.text(0.02, 0.99, "MegaDepth-1500, same 150 pairs for every method", transform=ax.transAxes, fontsize=5.8,
            color="#555555", ha="left", va="top")
    ax.text(-0.135, 1.0, "(c)", transform=ax.transAxes, ha="left", va="bottom", fontsize=7.6, fontweight="bold")
    fig.subplots_adjust(left=0.115, right=0.79, top=0.995, bottom=0.09)
    fig.savefig(os.path.join(FIG, "fig_intro.pdf"))
    fig.savefig(os.path.join(FIG, "fig_intro.png"), dpi=260)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ Fig. SOTA
BEST_COMP = {"md": "loma_r|raw", "sn": "romav2|raw", "tum": "romav2|raw", "7s": "romav2|raw", "sim": "romav2|raw", "hp": "romav2|raw"}


def forest_stats():
    """rolled-mean difference (ours - strongest retrained competitor) with 95% pair-bootstrap CI"""
    rng = np.random.default_rng(0)
    out = {}
    for b in BENCHES:
        hp = b == "hp"
        cells = {r: method_cells(b, float(r)) for r in ROLLS[1:]}
        P = sorted(set.intersection(*[set(c) for r in cells for c in cells[r].values()]))
        n = len(P)
        comp = BEST_COMP[b]
        ec = [per_pair_value(cells[r][comp], P, hp) for r in ROLLS[1:]]
        for ours in ("roma|ours", "eloftr|ours"):
            ea = [per_pair_value(cells[r][ours], P, hp) for r in ROLLS[1:]]

            def rm(arrs, idx):
                return float(np.mean([100.0 * np.mean(a[idx] <= 3.0) if hp else pose_auc5(a[idx]) for a in arrs]))
            allidx = np.arange(n)
            d = rm(ea, allidx) - rm(ec, allidx)
            bs = [rm(ea, i) - rm(ec, i) for i in (rng.integers(0, n, n) for _ in range(2000))]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            out[(b, ours)] = (d, lo, hi, n)
    return out


def fig_sota():
    fig = plt.figure(figsize=(7.16, 3.25))
    gs = fig.add_gridspec(2, 1, hspace=0.55)
    top = gs[0].subgridspec(1, 4, wspace=0.30)
    bot = gs[1].subgridspec(1, 4, wspace=0.62, width_ratios=[1.0, 1.0, 0.92, 0.92])
    order = ["eloftr|raw", "roma|raw", "roma|vggt", "romav2|raw", "loma_r|raw", "eloftr|sel", "eloftr|ours", "roma|ours"]
    letters = "abcdef"
    pos = [top[0], top[1], top[2], top[3], bot[0], bot[1]]
    handles = {}
    for i, b in enumerate(BENCHES):
        ax = fig.add_subplot(pos[i])
        pr = S["per_roll"][b]
        for k in order:
            y = pr.get(k)
            if y is None or all(v is None for v in y):
                continue
            st = STY[k]
            yv = [np.nan if v is None else v for v in y]
            h, = ax.plot(ROLLS, yv, ls=st["ls"], color=st["c"], lw=st["lw"], marker=st["m"], ms=2.3,
                         zorder=3 if "ours" in k or "sel" in k else 2, label=st["label"])
            handles[k] = h
        ax.set_title(f"({letters[i]}) {NAMES[b]}  ($n$={S['n'][b]})", loc="left", fontsize=7.2, pad=2)
        ax.set_xticks(ROLLS)
        ax.set_xticklabels([str(r) for r in ROLLS], fontsize=6.0)
        ax.set_xlim(-6, 186)
        ax.grid(True, axis="y")
        if i in (0, 4):
            ax.set_ylabel("Pose AUC@5 (%)")
        if b == "hp":
            ax.set_ylabel("Corner Correct@3 (%)")
        if i >= 2:
            pass
        ax.set_xlabel("roll ($^\\circ$)", labelpad=0.5, fontsize=6.4)

    # (g) forest plot
    fs = forest_stats()
    ax = fig.add_subplot(bot[2])
    short_b = {"md": "MD", "sn": "SN", "tum": "TUM", "7s": "7S", "sim": "Endo", "hp": "HP"}
    short_c = {"loma_r|raw": "LoMa-R", "romav2|raw": "RoMa v2"}
    yl = []
    for j, b in enumerate(BENCHES):
        for o, (ours, mk, off) in enumerate((("roma|ours", "o", -0.17), ("eloftr|ours", "^", 0.17))):
            d, lo, hi, n = fs[(b, ours)]
            col = "#1B7837" if lo > 0 else ("#B2182B" if hi < 0 else "#7F7F7F")
            ax.errorbar(d, j + off, xerr=[[d - lo], [hi - d]], fmt=mk, color=col, ms=3.3 if o == 0 else 3.0,
                        mfc=col if o == 0 else "white", capsize=1.5, lw=0.9)
        yl.append(f"{short_b[b]} vs {short_c[BEST_COMP[b]]}")
    ax.axvline(0, color="#333333", lw=0.7)
    ax.set_yticks(range(len(BENCHES)))
    ax.set_yticklabels(yl, fontsize=5.7)
    ax.invert_yaxis()
    ax.set_xlim(-38, 17)
    ax.set_xlabel("$\\Delta$ rolled-mean accuracy (points)", fontsize=6.4, labelpad=1)
    ax.set_title("(g) Ours $-$ strongest retrained", loc="left", fontsize=7.2, pad=2)
    ax.grid(True, axis="x")

    # (h) average rank over six domains (pool shared with the SOTA table)
    ax = fig.add_subplot(bot[3])
    RK = json.load(open(os.path.join(HERE, "avg_rank.json")))
    lab = {"romav2|raw": "RoMa v2", "roma|sel": "RoMa+ours+Sel", "roma|ours": "RoMa+ours", "eloftr|sel": "ELoFTR+ours+Sel",
           "loma_r|raw": "LoMa-R", "eloftr|ours": "ELoFTR+ours", "loma|raw": "LoMa", "steerers|raw": "Steerers",
           "affsteer|raw": "Aff. Steerers", "roma|raw": "RoMa (frozen)", "sp_lg|ours": "SP+LG+ours",
           "eloftr|raw": "ELoFTR (frozen)", "sp_lg|raw": "SP+LG (frozen)"}
    show = sorted(RK, key=lambda k: RK[k])[:10]
    vals = [RK[k] for k in show]
    cols = ["#009E73" if ("ours" in k or "sel" in k) else "#9E9E9E" for k in show]
    ax.barh(range(len(show)), vals, color=cols, height=0.62)
    for j, v in enumerate(vals):
        ax.text(v + 0.15, j, f"{v:.1f}", va="center", fontsize=5.6)
    ax.set_yticks(range(len(show)))
    ax.set_yticklabels([lab[k] for k in show], fontsize=5.8)
    ax.invert_yaxis()
    ax.set_xlabel("average rank over six domains $\\downarrow$", fontsize=6.6, labelpad=1)
    ax.set_title("(h) Overall robustness", loc="left", fontsize=7.2, pad=2)
    ax.set_xlim(0, max(vals) + 1.8)
    ax.grid(True, axis="x")

    keys = ["roma|ours", "eloftr|ours", "eloftr|sel", "romav2|raw", "loma_r|raw", "roma|vggt", "roma|raw", "eloftr|raw"]
    fig.legend([handles[k] for k in keys if k in handles], [STY[k]["label"] for k in keys if k in handles],
               loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.005), columnspacing=1.1,
               handlelength=2.2, fontsize=6.3)
    fig.subplots_adjust(left=0.065, right=0.995, top=0.865, bottom=0.10)
    fig.savefig(os.path.join(FIG, "fig_sota.pdf"))
    fig.savefig(os.path.join(FIG, "fig_sota.png"), dpi=240)
    plt.close(fig)
    json.dump({f"{k[0]}|{k[1]}": v for k, v in fs.items()}, open(os.path.join(HERE, "forest.json"), "w"), indent=1)
    print("forest", {f"{k[0]}|{k[1]}": tuple(round(x, 2) for x in v[:3]) for k, v in fs.items()})


# ------------------------------------------------------------------------------------------------ qualitative
def fig_qualitative():
    rows = [
        ("MegaDepth, 90$^\\circ$\n(ELoFTR)", "megadepth1500_0_r90_eloftr"),
        ("ScanNet, 60$^\\circ$\n(ELoFTR)", "scannet1500_0_r60_eloftr"),
        ("Endoscopy, 135$^\\circ$\n(ELoFTR)", "egodeform_0_r135_eloftr"),
    ]
    arms = ["raw", "deroll_sift", "deroll_model", "deroll_oracle"]
    titles = ["(a) frozen matcher", "(b) + SIFT bootstrap", "(c) + EpiHDec-X (ours)", "(d) + exact roll (oracle)"]
    fig, axes = plt.subplots(3, 4, figsize=(7.16, 2.78), gridspec_kw={"wspace": 0.03, "hspace": 0.06})
    for r, (lab, stem) in enumerate(rows):
        for c, arm in enumerate(arms):
            ax = axes[r, c]
            fn = f"{stem}_{arm}.png"
            im = crop_strip(qpath(fn))
            im = np.asarray(Image.fromarray(im).resize((640, 300), Image.Resampling.LANCZOS))
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            good = QM[fn]["pose_err_poselib"] <= 10.0
            col = "#1B7837" if good else "#B2182B"
            badges = [badge_of(f"{stem}_{a}.png") for a in arms]
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#1B7837" if c == 2 else "#C8C8C8")
                sp.set_linewidth(1.3 if c == 2 else 0.5)
            ax.text(0.5, 0.03, badges[c], transform=ax.transAxes, ha="center", va="bottom", fontsize=5.9, color="white",
                    bbox=dict(boxstyle="round,pad=0.14", fc=col, ec="none", alpha=0.88))
            if r == 0:
                ax.set_title(titles[c], fontsize=7.2, pad=2.5, color="#1B7837" if c == 2 else "black")
            if c == 0:
                ax.set_ylabel(lab, fontsize=6.6, labelpad=3)
    fig.subplots_adjust(left=0.075, right=0.998, top=0.935, bottom=0.005)
    fig.savefig(os.path.join(FIG, "fig_qualitative.pdf"), dpi=260)
    fig.savefig(os.path.join(FIG, "fig_qualitative.png"), dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["intro", "sota", "qual"]
    if "intro" in which:
        fig_intro()
    if "sota" in which:
        fig_sota()
    if "qual" in which:
        fig_qualitative()
    print("done", which)
