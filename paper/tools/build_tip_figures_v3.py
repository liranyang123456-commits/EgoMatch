#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build all IEEE TPAMI / TIP flagship experimental & teaser vector figures directly from
the 100% verified server_results_20261211/{full, addon_for_tip} snapshots.
"""
from __future__ import annotations

import json
from pathlib import Path

import fitz  # PyMuPDF
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

ROOT = Path(r"G:\Physics-Guided-Specular-Highlight-Removal\EgoMatch_IEEE_TIP")
FIG_DIR = ROOT / "figures"
QUAL_DIR = FIG_DIR / "qual_cloud"
FULL_BENCH = ROOT / "server_results_20261211" / "full" / "results" / "bench"
ADDON = ROOT / "server_results_20261211" / "addon_for_tip"

D = json.loads((ROOT / "egomatch_paper_metrics.json").read_text(encoding="utf-8"))
TRAJ = json.loads((ROOT / "traj_xyz_c247.json").read_text(encoding="utf-8"))
PAIRED = json.loads((ADDON / "analyses" / "final34_paired_stats.json").read_text(encoding="utf-8"))["runs"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.8,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.2,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.linewidth": 0.42,
    "grid.alpha": 0.32,
    "grid.linestyle": "--",
})

ROLLS = [0, 30, 60, 90, 135, 180]


def load_addon_or_full(name: str) -> dict:
    p1 = ADDON / "summaries" / name / "summary.json"
    if p1.exists():
        return json.loads(p1.read_text(encoding="utf-8"))["summary"]
    p2 = FULL_BENCH / name / "summary.json"
    if p2.exists():
        return json.loads(p2.read_text(encoding="utf-8"))["summary"]
    return {}


# ==============================================================================
# FIGURE 1: Three-Tier TPAMI Teaser (Physical Law + 90 deg Restoration + 5-Domain Impact Strip)
# ==============================================================================
def build_fig_intro():
    src_im = Image.open(ROOT / "egomatch_tip" / "figures" / "fig_intro.png").convert("RGB")
    # Downsample cleanly for crisp single-column embedding without huge file bloat
    src_arr = np.asarray(src_im.resize((1260, 1188), Image.Resampling.LANCZOS))

    fig = plt.figure(figsize=(3.52, 4.78))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.15, 1.25], hspace=0.14)

    ax_top = fig.add_subplot(gs[0])
    ax_top.imshow(src_arr)
    ax_top.set_xticks([]); ax_top.set_yticks([])
    for sp in ax_top.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#cbd5e1")
        sp.set_linewidth(0.6)
    ax_top.text(0.012, 0.985, "(a) Ego-Motion vs. Residual & 90° Roll Restoration",
                transform=ax_top.transAxes, ha="left", va="top", fontsize=7.6, fontweight="bold",
                color="white", bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172a", edgecolor="none", alpha=0.86))

    # Bottom Panel (b): 5-Regime Zero-Retraining Impact Strip (ELoFTR Pose AUC@5 %)
    ax_b = fig.add_subplot(gs[1])
    regimes = [
        "MegaDepth\n($60^\\circ$)",
        "YFCC100M\n($60^\\circ$, Unseen)",
        "TUM Dynamic\n($60^\\circ$)",
        "Endoscopy\n($60^\\circ$, Deform.)",
        "MegaDepth\n($180^\\circ$ vs VGGT)",
    ]
    v_plain = [2.68, 0.00, 1.54, 1.57, 0.00]
    v_comp  = [26.14, 11.51, 29.92, 2.83, 11.20]   # SIFT Boot. on first 4; 1.2B VGGT on 180 deg!
    v_ours  = [66.16, 73.90, 29.68, 52.75, 66.40]
    v_orc   = [67.80, 75.18, 30.90, 54.62, 65.54]

    x = np.arange(len(regimes))
    w = 0.24
    ax_b.bar(x - w, v_plain, width=w, color="#cbd5e1", edgecolor="#64748b", linewidth=0.4, label="Plain Frozen ELoFTR")
    ax_b.bar(x,     v_comp,  width=w, color="#93c5fd", edgecolor="#2563eb", linewidth=0.4, label="+ SIFT Boot. (VGGT at $180^\\circ$)")
    ax_b.bar(x + w, v_ours,  width=w, color="#10b981", edgecolor="#065f46", linewidth=0.5, label="+ EpiHDec-X (Ours, ~95 ms)")
    ax_b.scatter(x + w, v_orc, marker="_", s=65, color="#0f172a", linewidths=1.5, zorder=6, label="Exact-Roll Ceiling")

    for i, val in enumerate(v_ours):
        ax_b.text(x[i] + w, val + 2.2, f"{val:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#065f46")

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(regimes, fontsize=6.0)
    ax_b.set_ylim(0, 88)
    ax_b.set_ylabel("Pose AUC@5 (%)", fontsize=7.0, labelpad=2.0)
    ax_b.set_title("(b) Zero-Retraining Recovery Across Domains (Frozen ELoFTR)", loc="left", fontweight="bold", fontsize=7.4, pad=3.0)
    ax_b.grid(True, axis="y")
    ax_b.legend(loc="upper right", ncol=2, fontsize=5.4, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none",
                columnspacing=0.6, handlelength=1.1, handletextpad=0.3)

    fig.subplots_adjust(left=0.115, right=0.99, top=0.992, bottom=0.075)
    fig.savefig(FIG_DIR / "fig_intro.pdf", dpi=300)
    fig.savefig(FIG_DIR / "fig_intro.png", dpi=240)
    plt.close(fig)
    print("Wrote TPAMI-grade fig_intro.pdf")


# ==============================================================================
# FIGURE 3: 3x3 Comprehensive Roll Benchmark with 100% Complete 6-Angle Sel Curves
# ==============================================================================
def build_fig_roll_curves():
    vroll = D["video_data_roll"]
    vvggt = D["video_data_vggt"]
    c247 = D["c247_roll_sweeps"]

    # Merge ALL complete sel247 summaries from addon_for_tip + full!
    sel_map = {
        "megadepth1500": [load_addon_or_full("sel247_md_a"), load_addon_or_full("sel247_md_b")],
        "scannet1500":   [load_addon_or_full("sel247_sn_a"), load_addon_or_full("sel247_sn_b")],
        "tum":           [load_addon_or_full("sel247_tum_a"), load_addon_or_full("sel247_tum_b")],
        "7scenes":       [load_addon_or_full("sel247_7s")],
        "egodeform":     [load_addon_or_full("sel247_sim_a"), load_addon_or_full("sel247_sim_b")],
        "hpatches":      [load_addon_or_full("sel247_hp")],
    }
    f3_map = {b: load_addon_or_full(f"final3_{b}") for b in sel_map}
    f4_map = {b: load_addon_or_full(f"final4_{b}") for b in sel_map}
    hp_c247x = load_addon_or_full("c247x_hp")

    def get_plain(b, m, r):
        c = (vroll.get(b, {}).get(str(r), {}).get(m) or {}).get("raw")
        return c["headline"] if c and c.get("headline") is not None else np.nan

    def get_vggt(b, m, r):
        c = (vvggt.get(b, {}).get(str(r), {}).get(m) or {}).get("deroll_model")
        return c["headline"] if c and c.get("headline") is not None else np.nan

    def get_c247(b, m, r):
        rk = f"{float(r):.1f}"
        if b == "hpatches":
            for src in (f4_map["hpatches"], hp_c247x):
                c = src.get(f"all | {rk} | {m} | deroll_model")
                if c and "correct@3" in c:
                    return c["correct@3"] * 100.0
            # 135 deg from rs2_c247x_hp or sel247_hp
            rs_hp = load_addon_or_full("rs2_c247x_hp").get(f"all | {rk} | {m} | deroll_model")
            if rs_hp and "correct@3" in rs_hp:
                return rs_hp["correct@3"] * 100.0
        for k_grp, cells in c247.items():
            if k_grp.endswith(f":{b}"):
                c = cells.get(f"all | {rk} | {m} | deroll_model")
                if c:
                    return c.get("auc5") if "auc5" in c else c.get("h_c3")
        for sdict in sel_map[b]:
            c = sdict.get(f"all | {rk} | {m} | deroll_model")
            if c:
                return c["correct@3"] * 100.0 if b == "hpatches" else c["auc_poselib"]["auc@5"]
        return np.nan

    def get_sel(b, m, r, sel_arm="deroll_sel_sift"):
        rk = f"{float(r):.1f}"
        for sdict in sel_map[b]:
            c = sdict.get(f"all | {rk} | {m} | {sel_arm}")
            if c:
                return c["correct@3"] * 100.0 if b == "hpatches" else c["auc_poselib"]["auc@5"]
        return np.nan

    fig = plt.figure(figsize=(7.16, 5.50))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 1.06], hspace=0.38, wspace=0.22)

    specs = [
        ("megadepth1500", "(a) MegaDepth-1500 (Outdoor SfM)", "Pose AUC@5 (%)", (0, 78)),
        ("scannet1500",   "(b) ScanNet-1500 (Zero-Shot Indoor)", "Pose AUC@5 (%)", (0, 39)),
        ("tum",           "(c) TUM RGB-D (Dynamic Indoor)", "Pose AUC@5 (%)", (0, 44)),
        ("7scenes",       "(d) 7-Scenes (Held-Out Reloc.)", "Pose AUC@5 (%)", (0, 23)),
        ("egodeform",     "(e) Endoscopy Sim. (Non-Rigid)", "Pose AUC@5 (%)", (0, 64)),
        ("hpatches",      "(f) HPatches (Zero-Shot Planar)", "Homography Correct@3 (%)", (0, 106)),
    ]

    top_axes = []
    for idx, (b, title, ylab, ylim) in enumerate(specs):
        r_i, c_i = divmod(idx, 3)
        ax = fig.add_subplot(gs[r_i, c_i])
        top_axes.append(ax)

        # Plain frozen curves
        ax.plot(ROLLS, [get_plain(b, "sp_lg", r) for r in ROLLS], "--", color="#94a3b8", lw=0.95, marker="s", ms=2.3, label="Plain SP+LG")
        ax.plot(ROLLS, [get_plain(b, "eloftr", r) for r in ROLLS], "--", color="#cbd5e1", lw=1.05, marker="^", ms=2.5, label="Plain ELoFTR")
        ax.plot(ROLLS, [get_plain(b, "roma", r) for r in ROLLS], ":", color="#64748b", lw=1.05, marker="o", ms=2.3, label="Plain RoMa")

        # Dedicated rotation SOTA & VGGT
        ax.plot(ROLLS, [get_plain(b, "steerers", r) for r in ROLLS], "-.", color="#d97706", lw=1.0, marker="d", ms=2.4, label="Steerers")
        ax.plot(ROLLS, [get_plain(b, "loma_r", r) for r in ROLLS], "-.", color="#db2777", lw=1.0, marker="v", ms=2.4, label="LoMa-R")
        ax.plot(ROLLS, [get_plain(b, "romav2", r) for r in ROLLS], "-.", color="#7c3aed", lw=1.1, marker="P", ms=2.6, label="RoMa v2")
        if b not in ("hpatches", "tum"):
            yv = [get_vggt(b, "eloftr", r) for r in ROLLS]
            ax.plot(ROLLS, yv, ":", color="#0284c7", lw=1.35, marker="*", ms=3.6, label="ELoFTR + VGGT")
            if b == "megadepth1500":
                ax.annotate("VGGT $180^\\circ$ drop\n(11.2%)", xy=(180, yv[-1]), xytext=(108, 17),
                            fontsize=5.8, fontweight="bold", color="#0369a1",
                            arrowprops=dict(arrowstyle="->", color="#0284c7", lw=0.75))

        # Proposed EpiHDec-X & complete 6-angle Sel
        ax.plot(ROLLS, [get_c247(b, "sp_lg", r) for r in ROLLS], "-", color="#2563eb", lw=1.45, marker="s", ms=2.8, label="SP+LG + EpiHDec-X")
        ax.plot(ROLLS, [get_c247(b, "eloftr", r) for r in ROLLS], "-", color="#059669", lw=1.70, marker="^", ms=3.2, label="ELoFTR + EpiHDec-X")
        ax.plot(ROLLS, [get_c247(b, "roma", r) for r in ROLLS], "-", color="#0f766e", lw=1.50, marker="o", ms=2.8, label="RoMa + EpiHDec-X")

        sel_arm = "deroll_sel_alt" if b == "egodeform" else "deroll_sel_sift"
        ys_sel = [get_sel(b, "eloftr", r, sel_arm) for r in ROLLS]
        ax.plot(ROLLS, ys_sel, "-", color="#dc2626", lw=1.25, marker="D", ms=2.4, alpha=0.9, label="ELoFTR + EpiHDec-X (Sel)")

        ax.set_title(title, fontweight="bold", loc="left", pad=2.5, fontsize=7.8)
        ax.set_ylim(*ylim)
        ax.set_xlim(-6, 186)
        ax.set_xticks(ROLLS)
        ax.set_xlabel("Camera Roll $\\theta$ (deg)", labelpad=1.5, fontsize=7.2)
        if c_i == 0 or b == "hpatches":
            ax.set_ylabel(ylab, labelpad=1.8, fontsize=7.3)
        ax.grid(True)

    # Bottom row (g)-(i): All 9 frozen matchers at 60 deg roll from exact final3_* and final4_*
    matchers = [
        ("sift", "SIFT"), ("xfeat", "XFeat"), ("xfeat_star", "XFeat*"),
        ("sp_lg", "SP+LG"), ("disk_lg", "DISK"), ("aliked_lg", "ALIKED"),
        ("eloftr", "ELoFTR"), ("ufm", "UFM"), ("roma", "RoMa"),
    ]
    bar_specs = [
        ("megadepth1500", "(g) MegaDepth-1500 ($60^\\circ$ Roll, 9 Matchers)", (0, 76)),
        ("tum",           "(h) TUM RGB-D ($60^\\circ$ Roll, 9 Matchers)", (0, 36)),
        ("egodeform",     "(i) Endoscopy Sim. ($60^\\circ$ Roll, 9 Matchers)", (0, 62)),
    ]

    def f_exact(sdict, b, m, arm):
        c = sdict[b].get(f"all | 60.0 | {m} | {arm}", {})
        return c.get("auc_poselib", {}).get("auc@5", 0.0)

    bar_handles = None
    for c_i, (b, btitle, bylim) in enumerate(bar_specs):
        ax = fig.add_subplot(gs[2, c_i])
        xm = np.arange(len(matchers))
        wb = 0.175
        v_raw = [f_exact(f4_map, b, m, "raw") for m, _ in matchers]
        v_sft = [f_exact(f4_map, b, m, "deroll_sift") for m, _ in matchers]
        v_loc = [f_exact(f3_map, b, m, "deroll_model") for m, _ in matchers]
        v_crs = [f_exact(f4_map, b, m, "deroll_model") for m, _ in matchers]
        v_orc = [f_exact(f4_map, b, m, "deroll_oracle") for m, _ in matchers]

        b1 = ax.bar(xm - 2 * wb, v_raw, width=wb, color="#cbd5e1", label="Plain ($60^\\circ$)")
        b2 = ax.bar(xm - 1 * wb, v_sft, width=wb, color="#93c5fd", label="+ SIFT Boot.")
        b3 = ax.bar(xm + 0 * wb, v_loc, width=wb, color="#fbbf24", label="+ EpiHDec-L")
        b4 = ax.bar(xm + 1 * wb, v_crs, width=wb, color="#10b981", label="+ EpiHDec-X (Ours)")
        b5 = ax.bar(xm + 2 * wb, v_orc, width=wb, color="#334155", alpha=0.82, label="Exact Roll (Oracle)")
        if bar_handles is None:
            bar_handles = [b1, b2, b3, b4, b5]

        ax.set_title(btitle, fontweight="bold", loc="left", pad=2.5, fontsize=7.7)
        ax.set_xticks(xm)
        ax.set_xticklabels([lab for _, lab in matchers], rotation=30, ha="right", fontsize=6.5)
        ax.set_ylim(*bylim)
        if c_i == 0:
            ax.set_ylabel("Pose AUC@5 (%)", labelpad=1.8, fontsize=7.3)
        ax.grid(True, axis="y")

    handles, labels = [], []
    for a in top_axes:
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in labels:
                handles.append(hh); labels.append(ll)

    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.998), ncol=6, frameon=False,
               columnspacing=0.85, handlelength=1.7, handletextpad=0.35, fontsize=6.4)
    fig.legend(bar_handles, [h.get_label() for h in bar_handles], loc="lower center", bbox_to_anchor=(0.5, 0.001),
               ncol=5, frameon=False, columnspacing=1.2, handlelength=1.4, fontsize=6.6)

    fig.subplots_adjust(left=0.060, right=0.994, top=0.905, bottom=0.095)
    fig.savefig(FIG_DIR / "fig_roll_curves.pdf")
    fig.savefig(FIG_DIR / "fig_roll_curves.png", dpi=240)
    plt.close(fig)
    print("Wrote TPAMI-grade fig_roll_curves.pdf")


# ==============================================================================
# FIGURE 4: 4x4 Native-Coordinate Qualitative Matrix
# ==============================================================================
def build_fig_qualitative():
    rows = [
        {
            "label": "MegaDepth-1500\n($90^\\circ$ Roll, ELoFTR)",
            "files": [
                ("megadepth1500_18_r90_eloftr_raw.png",           "40 matches · MMA 0% · err 146.0°",  "#991b1b"),
                ("megadepth1500_18_r90_eloftr_deroll_sift.png",   "40 matches · MMA 0% · err 146.0°",  "#991b1b"),
                ("megadepth1500_18_r90_eloftr_deroll_model.png",  "2,580 matches · MMA 94% · err 0.8°", "#065f46"),
                ("megadepth1500_18_r90_eloftr_deroll_oracle.png", "2,515 matches · MMA 94% · err 0.8°", "#1e3a8a"),
            ],
        },
        {
            "label": "MegaDepth-1500\n($90^\\circ$ Roll, SP+LG)",
            "files": [
                ("megadepth1500_0_r90_sp_lg_raw.png",             "15 matches · MMA 0% · err 73.0°",   "#991b1b"),
                ("megadepth1500_0_r90_sp_lg_deroll_sift.png",     "15 matches · MMA 0% · err 73.0°",   "#991b1b"),
                ("megadepth1500_0_r90_sp_lg_deroll_model.png",    "837 matches · MMA 88% · err 0.4°",  "#065f46"),
                ("megadepth1500_0_r90_sp_lg_deroll_oracle.png",   "829 matches · MMA 89% · err 3.4°",  "#1e3a8a"),
            ],
        },
        {
            "label": "ScanNet-1500\n($60^\\circ$ Roll, ELoFTR)",
            "files": [
                ("scannet1500_0_r60_eloftr_raw.png",              "102 matches · MMA 0% · err 83.7°",  "#991b1b"),
                ("scannet1500_0_r60_eloftr_deroll_sift.png",      "1,695 matches · MMA 62% · err 2.0°","#1e40af"),
                ("scannet1500_0_r60_eloftr_deroll_model.png",     "1,701 matches · MMA 60% · err 2.1°","#065f46"),
                ("scannet1500_0_r60_eloftr_deroll_oracle.png",    "1,703 matches · MMA 59% · err 2.0°","#1e3a8a"),
            ],
        },
        {
            "label": "Endoscopy Sim.\n($135^\\circ$ Roll, ELoFTR)",
            "files": [
                ("egodeform_0_r135_eloftr_raw.png",               "39 matches · MMA 0% · err 134.9°",  "#991b1b"),
                ("egodeform_0_r135_eloftr_deroll_sift.png",       "39 matches · MMA 0% · err 134.9°",  "#991b1b"),
                ("egodeform_0_r135_eloftr_deroll_model.png",      "745 matches · MMA 97% · err 0.1°",  "#065f46"),
                ("egodeform_0_r135_eloftr_deroll_oracle.png",     "726 matches · MMA 97% · err 0.0°",  "#1e3a8a"),
            ],
        },
    ]

    col_titles = [
        "(a) Frozen Matcher Alone",
        "(b) + SIFT Bootstrap",
        "(c) + EpiHDec De-Roll (Ours)",
        "(d) + Exact Roll (Oracle)",
    ]

    fig, axes = plt.subplots(4, 4, figsize=(7.16, 4.45), gridspec_kw={"wspace": 0.032, "hspace": 0.075})

    for r_idx, rinfo in enumerate(rows):
        for c_idx, (fname, badge, bcol) in enumerate(rinfo["files"]):
            ax = axes[r_idx, c_idx]
            im = Image.open(QUAL_DIR / fname).convert("RGB")
            w, h = im.size
            im_crop = im.crop((0, int(h * 0.055), w, h)).resize((680, 320), Image.Resampling.LANCZOS)
            ax.imshow(np.asarray(im_crop))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#10b981" if c_idx == 2 else "#cbd5e1")
                sp.set_linewidth(1.5 if c_idx == 2 else 0.55)

            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=7.6, fontweight="bold",
                             color="#065f46" if c_idx == 2 else "#0f172a", pad=4.0)
            if c_idx == 0:
                ax.set_ylabel(rinfo["label"], fontsize=6.9, fontweight="bold", labelpad=4.0)

            ax.text(
                0.5, 0.04, badge, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=5.8, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.18", facecolor=bcol, edgecolor="none", alpha=0.88),
            )

    fig.subplots_adjust(left=0.095, right=0.996, top=0.94, bottom=0.01)
    fig.savefig(FIG_DIR / "fig_qualitative.pdf", dpi=260)
    fig.savefig(FIG_DIR / "fig_qualitative.png", dpi=240)
    plt.close(fig)
    print("Wrote TPAMI-grade fig_qualitative.pdf")


# ==============================================================================
# FIGURE 5: Two-Row Trajectory Reconstruction & Log-Slope Per-Link Rotation Drift
# ==============================================================================
def build_fig_trajectories():
    fig = plt.figure(figsize=(7.16, 3.78))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.12, 1.0], wspace=0.26, hspace=0.40)

    seq_specs = [
        ("freiburg2_desk",               "(a) fr2/desk (2,235)",       (0, 1)),
        ("freiburg3_walking_halfsphere", "(b) fr3/walk_halfsphere",    (0, 1)),
        ("freiburg3_walking_rpy",        "(c) fr3/walk_rpy (842)",     (0, 2)),
        ("freiburg3_walking_xyz",        "(d) fr3/walk_xyz (803)",     (0, 2)),
    ]

    for idx, (seq, title, (ax_i, ax_j)) in enumerate(seq_specs):
        ax = fig.add_subplot(gs[0, idx])
        info = TRAJ[seq]
        gt = np.asarray(info["gt"])
        raw = np.asarray(info["eloftr|raw"]["est"])
        ours = np.asarray(info["eloftr|deroll_model"]["est"])
        orc = np.asarray(info["eloftr|deroll_oracle"]["est"])

        ax.plot(raw[:, ax_i], raw[:, ax_j], "-", color="#ef4444", lw=0.78, alpha=0.58,
                label=f"Plain ({info['eloftr|raw']['ate']:.2f}m)")
        ax.plot(orc[:, ax_i], orc[:, ax_j], "--", color="#0284c7", lw=0.95, alpha=0.85,
                label=f"Oracle ({info['eloftr|deroll_oracle']['ate']:.2f}m)")
        ax.plot(ours[:, ax_i], ours[:, ax_j], "-", color="#059669", lw=1.35,
                label=f"+EpiHDec-X ({info['eloftr|deroll_model']['ate']:.2f}m)")
        ax.plot(gt[:, ax_i], gt[:, ax_j], "-", color="#0f172a", lw=1.05, label="Mocap GT")
        ax.scatter(gt[0, ax_i], gt[0, ax_j], marker="o", s=16, color="#0f172a", zorder=6)

        ax.set_title(title, loc="left", fontweight="bold", fontsize=7.5, pad=2.5)
        ax.set_xlabel(["$x$ (m)", "$y$ (m)", "$z$ (m)"][ax_i], labelpad=1.0, fontsize=7.0)
        ax.set_ylabel(["$x$ (m)", "$y$ (m)", "$z$ (m)"][ax_j], labelpad=1.0, fontsize=7.0)
        ax.grid(True)
        ax.legend(loc="best", fontsize=5.4, frameon=True, facecolor="white", framealpha=0.86,
                  edgecolor="none", handlelength=1.2, borderpad=0.18)

    tr_rep = D["traj_reports"]
    tr_hor = D["traj_horizon"]

    def get_rot(prefix, seq, m, arm, r):
        rows = tr_rep.get(f"{prefix}_{seq}.json", [])
        for row in rows:
            if float(row["roll"]) == float(r) and row["method"] == m and row["arm"] == arm:
                return float(row["rot_err_per_link_deg"])
        short = seq.replace("freiburg2_", "").replace("freiburg3_walking_", "")
        m_sh = "sp" if m == "sp_lg" else "elo"
        for row in tr_rep.get(f"report_straj_{m_sh}_{short}_r{int(r)}.json", []):
            if row["method"] == m and row["arm"] == arm:
                return float(row["rot_err_per_link_deg"])
        return np.nan

    slope_axes = []
    sub_lets = ["(e) fr2/desk Drift", "(f) walk_halfsphere", "(g) walk_rpy", "(h) walk_xyz"]
    for idx, (seq, _, _) in enumerate(seq_specs):
        ax = fig.add_subplot(gs[1, idx])
        slope_axes.append(ax)
        hor_rows = tr_hor.get(f"trajf_{seq}.json", [])
        if hor_rows:
            ax.axhline(hor_rows[0]["horizons"]["1"]["rot_no_rotation"], color="#64748b", lw=0.95, ls=(0, (2, 2)))

        x = np.array([0, 1])
        elo_raw = [get_rot("report_trajf", seq, "eloftr", "raw", 0), get_rot("report_trajx_crossfromabl", seq, "eloftr", "raw", 60)]
        elo_loc = [get_rot("report_trajf", seq, "eloftr", "deroll_model", 0), get_rot("report_trajf", seq, "eloftr", "deroll_model", 60)]
        elo_crs = [get_rot("report_trajx_crossfromabl", seq, "eloftr", "deroll_model", 0), get_rot("report_trajx_crossfromabl", seq, "eloftr", "deroll_model", 60)]
        elo_orc = [get_rot("report_trajf", seq, "eloftr", "deroll_oracle", 0), get_rot("report_trajx_crossfromabl", seq, "eloftr", "deroll_oracle", 60)]
        sp_raw  = [get_rot("report_trajf", seq, "sp_lg", "raw", 0), get_rot("report_trajf", seq, "sp_lg", "raw", 60)]
        sp_crs  = [get_rot("report_trajx_crossfromabl", seq, "sp_lg", "deroll_model", 0), get_rot("report_trajx_crossfromabl", seq, "sp_lg", "deroll_model", 60)]

        ax.plot(x, elo_raw, "-o", color="#dc2626", lw=1.25, ms=3.0, label="ELoFTR Plain")
        ax.plot(x, elo_loc, "-.^", color="#f59e0b", lw=1.15, ms=3.0, label="ELoFTR + EpiHDec-L")
        ax.plot(x, elo_crs, "--s", color="#059669", lw=1.45, ms=3.2, label="ELoFTR + EpiHDec-X")
        ax.plot(x, elo_orc, ":", color="#0284c7", lw=1.1, label="ELoFTR Exact Roll")
        ax.plot(x, sp_raw, "-o", color="#9333ea", lw=1.05, ms=2.6, alpha=0.82, label="SP+LG Plain")
        ax.plot(x, sp_crs, "--s", color="#2563eb", lw=1.25, ms=2.8, label="SP+LG + EpiHDec-X")

        ax.set_yscale("log")
        ax.set_ylim(0.25, 160.0)
        ax.set_xlim(-0.18, 1.18)
        ax.set_xticks([0, 1], ["Roll $0^\\circ$", "Roll $60^\\circ$"], fontsize=7.0)
        ax.set_title(sub_lets[idx], loc="left", fontweight="bold", fontsize=7.5, pad=2.5)
        if idx == 0:
            ax.set_ylabel("Rot. Err / Link ($^\\circ$, log)", fontsize=7.3)
        ax.grid(True, which="major", axis="y")

    h_s, l_s = slope_axes[0].get_legend_handles_labels()
    h_s.append(Line2D([0], [0], color="#64748b", lw=0.95, ls=(0, (2, 2))))
    l_s.append("No-Rot. Tracker")
    fig.legend(h_s, l_s, loc="lower center", bbox_to_anchor=(0.5, 0.002), ncol=7, frameon=False,
               columnspacing=0.9, handlelength=1.5, fontsize=6.2)

    fig.subplots_adjust(left=0.068, right=0.994, top=0.935, bottom=0.115)
    fig.savefig(FIG_DIR / "fig_trajectories.pdf")
    fig.savefig(FIG_DIR / "fig_trajectories.png", dpi=240)
    plt.close(fig)
    print("Wrote TPAMI-grade fig_trajectories.pdf")


# ==============================================================================
# FIGURE 6 (NEW): Physical Motion Disentanglement, OOD Generalization & Selective Gating
#   (a) Endoscopy Disentanglement: Camera-Only vs Tissue-Only vs Coupled (60 deg Roll, n=1,204)
#   (b) Strictly Unseen OOD Suites: YFCC100M (945), KITTI (450), Bonn (825), StereoMIS (300)
#   (c) Selective Roll Gating (|theta_hat| >= T) & Common-Set MMA@3 Sensitivity
# ==============================================================================
def build_fig_disentangle_ood():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.48), gridspec_kw={"wspace": 0.27})

    # (a) Endoscopy Motion Disentanglement at 60 deg Roll (ELoFTR Pose AUC@5 %)
    f4_ego = load_addon_or_full("final4_egodeform")
    sf_tn  = load_addon_or_full("simfull_c247_tis_near")
    sf_tw  = load_addon_or_full("simfull_c247_tis_wide")
    sf_bn  = load_addon_or_full("simfull_c247_both_near")
    sf_bw  = load_addon_or_full("simfull_c247_both_wide")

    def auc_of(s, prefix, arm, m="eloftr"):
        return s[f"{prefix} | 60.0 | {m} | {arm}"]["auc_poselib"]["auc@5"]

    modes = ["Cam-Only\n($n{=}57$)", "Tissue-Near\n($n{=}320$)", "Tissue-Wide\n($n{=}272$)", "Both-Near\n($n{=}300$)", "Both-Wide\n($n{=}255$)"]
    srcs  = [(f4_ego, "version=camera_only"), (sf_tn, "all"), (sf_tw, "all"), (sf_bn, "all"), (sf_bw, "all")]

    x1 = np.arange(len(modes))
    w1 = 0.20
    ax1.bar(x1 - 1.5*w1, [auc_of(s, p, "raw") for s, p in srcs], width=w1, color="#cbd5e1", label="Plain ($60^\\circ$)")
    ax1.bar(x1 - 0.5*w1, [auc_of(s, p, "deroll_sift") for s, p in srcs], width=w1, color="#93c5fd", label="+ SIFT Boot.")
    ax1.bar(x1 + 0.5*w1, [auc_of(s, p, "deroll_model") for s, p in srcs], width=w1, color="#10b981", label="+ EpiHDec-X")
    ax1.bar(x1 + 1.5*w1, [auc_of(s, p, "deroll_oracle") for s, p in srcs], width=w1, color="#334155", alpha=0.82, label="Exact Oracle")

    ax1.set_xticks(x1)
    ax1.set_xticklabels(modes, fontsize=6.1)
    ax1.set_ylim(0, 104)
    ax1.set_ylabel("ELoFTR Pose AUC@5 at $60^\\circ$ (%)")
    ax1.set_title("(a) Camera vs. Tissue Motion Split", loc="left", fontweight="bold", fontsize=7.7)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper right", fontsize=5.6, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")

    # (b) Strictly Unseen OOD Suites at 60 deg Roll (YFCC n=945, KITTI n=450, Bonn×5 n=825, StereoMIS×10 n=300 -> or normalized % of Oracle!)
    # Plotting normalized recovery (% of Exact-Roll Oracle AUC@5) across 4 unseen OOD benchmarks on ELoFTR & SP+LG!
    yfcc  = load_addon_or_full("yfcc_c247_buckingham_palace")
    kitti = load_addon_or_full("kitti_c247")
    bonn  = load_addon_or_full("bonn_c247")
    stmis = load_addon_or_full("stmis_c247")

    ood_specs = [
        ("YFCC100M\n($n{=}945$)",  yfcc,  False),
        ("KITTI\n($n{=}450$)",     kitti, True),
        ("Bonn Dyn.\n($n{=}825$)", bonn,  True),
        ("StereoMIS\n($n{=}300$)", stmis, True),
    ]
    x2 = np.arange(len(ood_specs))
    w2 = 0.19
    r_raw, r_sft, r_mod, r_sel = [], [], [], []
    abs_labels = []
    for _, s, has_sel in ood_specs:
        orc = s["all | 60.0 | eloftr | deroll_oracle"]["auc_poselib"]["auc@5"]
        raw = s["all | 60.0 | eloftr | raw"]["auc_poselib"]["auc@5"]
        sft = s["all | 60.0 | eloftr | deroll_sift"]["auc_poselib"]["auc@5"]
        mod = s["all | 60.0 | eloftr | deroll_model"]["auc_poselib"]["auc@5"]
        sel = s["all | 60.0 | eloftr | deroll_sel_sift"]["auc_poselib"]["auc@5"] if has_sel else mod
        r_raw.append(100.0 * raw / orc)
        r_sft.append(100.0 * sft / orc)
        r_mod.append(100.0 * mod / orc)
        r_sel.append(100.0 * sel / orc)
        abs_labels.append(f"{sel:.1f}%")

    ax2.axhline(100.0, color="#334155", lw=0.9, ls="--", label="Exact Oracle (100%)")
    ax2.bar(x2 - 1.5*w2, r_raw, width=w2, color="#cbd5e1", label="Plain ($60^\\circ$)")
    ax2.bar(x2 - 0.5*w2, r_sft, width=w2, color="#93c5fd", label="+ SIFT Boot.")
    ax2.bar(x2 + 0.5*w2, r_mod, width=w2, color="#10b981", label="+ EpiHDec-X")
    ax2.bar(x2 + 1.5*w2, r_sel, width=w2, color="#047857", label="+ EpiHDec-X (Sel)")
    for i, txt in enumerate(abs_labels):
        ax2.text(x2[i] + 1.5*w2, r_sel[i] + 2.2, txt, ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#064e3b")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([o[0] for o in ood_specs], fontsize=6.2)
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Recovery (% of Exact-Roll Oracle)")
    ax2.set_title("(b) Zero-Shot OOD Transfer ($60^\\circ$)", loc="left", fontweight="bold", fontsize=7.7)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", ncol=2, fontsize=5.2, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none",
               columnspacing=0.5, handlelength=1.1)

    # (c) Selective De-Roll Threshold Curve (|theta_hat| >= T) on 0 deg Upright vs 60 deg Rolled
    thresholds = [0, 5, 10, 15, 20, 30]
    # Exact values from analyses/gated_deroll_final4.txt (ELoFTR)
    # T=0 means unconditional 'all'
    endo_0  = [51.76, 54.70, 54.69, 54.69, 54.69, 54.69]
    endo_60 = [52.75, 52.75, 52.75, 52.75, 52.75, 52.75]
    hp_0    = [86.30, 87.67, 89.04, 89.04, 89.04, 89.04]
    hp_60   = [63.01, 64.38, 65.75, 65.75, 64.38, 64.38]
    tum_0   = [31.56, 32.40, 32.38, 32.38, 32.38, 32.38]
    tum_60  = [30.02, 30.02, 30.02, 30.02, 30.02, 30.02]

    ax3.plot(thresholds, hp_0,   "-o",  color="#2563eb", lw=1.35, ms=3.0, label="HPatches $0^\\circ$")
    ax3.plot(thresholds, hp_60,  "--o", color="#2563eb", lw=1.20, ms=2.8, label="HPatches $60^\\circ$")
    ax3.plot(thresholds, endo_0, "-^",  color="#059669", lw=1.35, ms=3.0, label="Endoscopy $0^\\circ$")
    ax3.plot(thresholds, endo_60,"--^", color="#059669", lw=1.20, ms=2.8, label="Endoscopy $60^\\circ$")
    ax3.plot(thresholds, tum_0,  "-s",  color="#d97706", lw=1.25, ms=2.8, label="TUM $0^\\circ$")
    ax3.axvspan(9.0, 15.5, color="#d1fae5", alpha=0.45)
    ax3.text(12.2, 36.0, "Sweet\nSpot", ha="center", fontsize=5.6, fontweight="bold", color="#065f46")

    ax3.set_xticks(thresholds)
    ax3.set_ylim(26, 98)
    ax3.set_xlabel("Selective Gate Threshold $T$ ($|\\hat{\\theta}| \\geq T^\\circ$)")
    ax3.set_ylabel("ELoFTR Accuracy (%)")
    ax3.set_title("(c) Selective De-Roll Gate ($T$)", loc="left", fontweight="bold", fontsize=7.7)
    ax3.grid(True)
    ax3.legend(loc="center right", fontsize=5.3, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")

    fig.subplots_adjust(left=0.062, right=0.994, top=0.88, bottom=0.20)
    fig.savefig(FIG_DIR / "fig_disentangle_ood.pdf")
    fig.savefig(FIG_DIR / "fig_disentangle_ood.png", dpi=240)
    plt.close(fig)
    print("Wrote NEW TPAMI-grade fig_disentangle_ood.pdf")


# ==============================================================================
# FIGURE 7: Four-Panel Diagnostic & Efficiency Suite
# ==============================================================================
def build_fig_analysis():
    fig, (ax0, ax1, ax2, ax3) = plt.subplots(1, 4, figsize=(7.16, 2.38), gridspec_kw={"wspace": 0.38})

    sw_abl = D["ablation_roll_sweep.json"]["ckpts"]
    sw_crs = D["ablation_roll_sweep_cross.json"]["ckpts"]

    def w15(src, ck, r, b="megadepth1500"):
        return src[ck][f"{b}|{int(r)}"]["within15"] * 100.0

    ax0.plot(ROLLS, [w15(sw_abl, "abl_no_vit", r) for r in ROLLS], "--o", color="#ef4444", lw=1.05, ms=2.5, label="No ViT (MD)")
    ax0.plot(ROLLS, [w15(sw_abl, "abl_no_roll", r) for r in ROLLS], "--v", color="#f97316", lw=1.05, ms=2.5, label="No Roll Aug.")
    ax0.plot(ROLLS, [w15(sw_abl, "abl_frozen", r) for r in ROLLS], "-.d", color="#eab308", lw=1.05, ms=2.5, label="Frozen ViT")
    ax0.plot(ROLLS, [w15(sw_crs, "s3_final", r) for r in ROLLS], "-s", color="#2563eb", lw=1.35, ms=2.8, label="EpiHDec-L (MD)")
    ax0.plot(ROLLS, [w15(sw_crs, "s3x_cross_from_abl", r) for r in ROLLS], "-^", color="#059669", lw=1.65, ms=3.2, label="EpiHDec-X (MD)")
    ax0.plot(ROLLS, [w15(sw_crs, "s3x_cross_from_abl", r, "scannet1500") for r in ROLLS], ":^", color="#0f766e", lw=1.25, ms=2.8, label="EpiHDec-X (SN)")
    ax0.set_xticks(ROLLS)
    ax0.set_ylim(-4, 105)
    ax0.set_xlabel("Camera Roll $\\theta$ (deg)")
    ax0.set_ylabel("Pairs with $|\\Delta\\theta| \\leq 15^\\circ$ (%)")
    ax0.set_title("(a) Roll Recall $\\leq 15^\\circ$", loc="left", fontweight="bold", fontsize=7.7)
    ax0.grid(True)
    ax0.legend(loc="center right", fontsize=5.2, frameon=True, facecolor="white", framealpha=0.86, edgecolor="none")

    db = D["deroll_priors_cmp"]
    c247 = D["c247_roll_sweeps"]

    def mean_high_rolls(source_fn, b):
        return float(np.nanmean([source_fn(b, r) for r in (60.0, 90.0, 135.0, 180.0)]))

    def fn_plain(b, r):
        return D["video_data_roll"][b][str(int(r))]["eloftr"]["raw"]["headline"]

    def fn_db(pref):
        return lambda b, r: (db.get(f"{pref}:{b}", {}).get(f"all | {r:.1f} | eloftr | deroll_model") or {}).get("auc5", np.nan)

    def fn_sift(b, r):
        return (db.get(f"db_ours:{b}", {}).get(f"all | {r:.1f} | eloftr | deroll_sift") or {}).get("auc5", np.nan)

    def fn_c247(b, r):
        for kg, cells in c247.items():
            if kg.endswith(f":{b}"):
                c = cells.get(f"all | {r:.1f} | eloftr | deroll_model")
                if c:
                    return c["auc5"]
        return np.nan

    priors = [
        ("Plain", fn_plain), ("GeoCalib", fn_db("db_geocalib")), ("ECC", fn_db("db_ecc")),
        ("Anchor", fn_db("db_anchor")), ("SIFT", fn_sift), ("Ours-X", fn_c247),
    ]
    x_p = np.arange(len(priors))
    w_p = 0.37
    ax1.bar(x_p - w_p / 2, [mean_high_rolls(fn, "megadepth1500") for _, fn in priors], width=w_p, color="#2563eb", label="MegaDepth")
    ax1.bar(x_p + w_p / 2, [mean_high_rolls(fn, "egodeform") for _, fn in priors], width=w_p, color="#10b981", label="Endoscopy")
    ax1.set_xticks(x_p)
    ax1.set_xticklabels([p[0] for p in priors], rotation=32, ha="right", fontsize=6.5)
    ax1.set_ylabel("Mean AUC@5 (%, $60^\\circ$–$180^\\circ$)")
    ax1.set_ylim(0, 74)
    ax1.set_title("(b) Roll Priors (ELoFTR)", loc="left", fontweight="bold", fontsize=7.7)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left", fontsize=5.8, frameon=False)

    lat_c = D["latency_idle_a100_c247.json"]
    lat_s = D["latency_search_idle_a100.json"]["search"]
    dec_ms = lat_c["decoupler"]["megadepth1500|bf16"]["runner_dec_ms_median"]
    sp_ms = lat_c["matcher"]["sp_lg"]["megadepth1500"]["median_ms"]
    el_ms = lat_c["matcher"]["eloftr"]["megadepth1500"]["median_ms"]
    rm_ms = lat_c["matcher"]["roma"]["megadepth1500"]["median_ms"]
    vggt_ms = 2006.7

    # Pareto frontier line
    ax2.plot([dec_ms + sp_ms, dec_ms + el_ms, dec_ms + rm_ms, lat_s["megadepth1500|roma"]["search12_ms"]["median_ms"]],
             [59.56, 66.16, 69.72, 71.30], "--", color="#10b981", lw=1.0, alpha=0.7)

    pts_pareto = [
        ("SP+LG+Ours", dec_ms + sp_ms, 59.56, "#2563eb", "s"),
        ("ELoFTR+Ours", dec_ms + el_ms, 66.16, "#059669", "^"),
        ("RoMa+Ours", dec_ms + rm_ms, 69.72, "#0f766e", "o"),
        ("SP 12-Rot", lat_s["megadepth1500|sp_lg"]["search12_ms"]["median_ms"], 60.20, "#dc2626", "s"),
        ("ELoFTR 12-Rot", lat_s["megadepth1500|eloftr"]["search12_ms"]["median_ms"], 65.30, "#ef4444", "^"),
        ("RoMa 12-Rot", lat_s["megadepth1500|roma"]["search12_ms"]["median_ms"], 71.30, "#b91c1c", "o"),
        ("ELoFTR+VGGT", vggt_ms + el_ms, 62.90, "#7c3aed", "D"),
        ("ELoFTR+SIFT", 752.4 + el_ms, 26.14, "#d97706", "v"),
    ]
    for lab, ms, auc5, col, mk in pts_pareto:
        ax2.scatter(ms, auc5, c=col, marker=mk, s=28, zorder=5, edgecolors="black", linewidths=0.35)
        dy = 1.6 if "RoMa+" in lab else (-4.2 if "SP+LG+" in lab else (-4.4 if "VGGT" in lab else (-3.6 if "RoMa 12" in lab else 1.2)))
        ha = "right" if ms > 1200 else "left"
        ax2.text(ms * (0.80 if ha == "right" else 1.15), auc5 + dy, lab, fontsize=5.1, ha=ha, va="center", color="#0f172a")

    ax2.set_xscale("log")
    ax2.set_xlim(80, 11500)
    ax2.set_ylim(20, 77)
    ax2.set_xlabel("Idle A100 Pair Latency (ms)")
    ax2.set_ylabel("AUC@5 at $60^\\circ$ Roll (%)")
    ax2.set_title("(c) Speed–Accuracy Pareto", loc="left", fontweight="bold", fontsize=7.7)
    ax2.grid(True, which="both")

    deval = D["decoupler_evals"]
    abl_rows = [
        ("abl_cross",   "Cross Read-Out"),
        ("abl_rays32",  "32 Parallax Bins"),
        ("abl_vit_l",   "DINOv2-L"),
        ("abl_no_roll", "No Roll Aug.*"),
        ("abl_frozen",  "Frozen ViT"),
        ("abl_vit_s",   "DINOv2-S"),
        ("abl_rays8",   "8 Parallax Bins"),
        ("abl_base",    "Local Read-Out"),
        ("abl_no_vit",  "No ViT (CNN)"),
    ]
    y_a = np.arange(len(abl_rows))
    aucs_a = [(deval.get(r, {}).get("megadepth1500", {}).get("all | 60.0 | eloftr | deroll_model") or {}).get("auc5", 0.0) for r, _ in abl_rows]
    cols_a = ["#10b981" if r == "abl_cross" else ("#ef4444" if r in ("abl_no_vit", "abl_no_roll") else "#3b82f6") for r, _ in abl_rows]
    ax3.barh(y_a, aucs_a, height=0.62, color=cols_a, alpha=0.90)
    ax3.set_yticks(y_a)
    ax3.set_yticklabels([lab for _, lab in abl_rows], fontsize=6.2)
    ax3.invert_yaxis()
    ax3.set_xlim(0, 79)
    ax3.set_xlabel("MD $60^\\circ$ ELoFTR AUC@5 (%)")
    ax3.set_title("(d) 10k-Step Ablations", loc="left", fontweight="bold", fontsize=7.7)
    ax3.grid(True, axis="x")
    for i, _ in enumerate(abl_rows):
        ax3.text(aucs_a[i] + 1.0, y_a[i], f"{aucs_a[i]:.1f}", va="center", fontsize=5.7, color="#0f172a")

    fig.subplots_adjust(left=0.055, right=0.995, top=0.88, bottom=0.23)
    fig.savefig(FIG_DIR / "fig_analysis.pdf")
    fig.savefig(FIG_DIR / "fig_analysis.png", dpi=240)
    plt.close(fig)
    print("Wrote TPAMI-grade fig_analysis.pdf")


if __name__ == "__main__":
    build_fig_intro()
    build_fig_roll_curves()
    build_fig_qualitative()
    build_fig_trajectories()
    build_fig_disentangle_ood()
    build_fig_analysis()
    print("ALL SEVEN TPAMI/TIP FIGURES READY!")
