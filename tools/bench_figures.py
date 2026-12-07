"""Figures of the benchmark runs for the paper draft, from the summaries synced from the cloud
(results/cloud/<run>/summary.json); like the tables, a figure is drawn only from complete cells.

    python tools/bench_figures.py --results ../results/cloud --out ../paper/egomatch_tip/figures

    roll_curves.pdf       one panel per benchmark with a roll-stress run: pose AUC@5 of every matcher alone against the
                          roll of image B (the draft's figure of the roll stress).
    roll_megadepth.pdf    roll stress on MegaDepth-1500 (300 pairs) while it is the only roll run.
    roll_bench.pdf        the same with a column per benchmark once a second roll run is there
                          (MegaDepth-1500, ScanNet-1500, 7-Scenes, endoscopy simulation).  Top: pose AUC@5 of every
                          matcher alone against the roll of image B.  Bottom: the mean over the five rolled settings
                          (30-180 degrees) with image B de-rolled first by nothing, by the SIFT bootstrap, by the true
                          roll with a 15-degree error (benchmarks that have it) and by the true roll (an oracle).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_tables import NAMES, ORDER, ROLLS, ROLL_RUNS, roll_cells, roll_means  # noqa: E402

MARKERS = {"sift": "o", "xfeat": "v", "xfeat_star": "^", "sp_lg": "s", "disk_lg": "D", "aliked_lg": "P", "eloftr": "X",
           "ufm": "h", "roma": "*"}
SHORT = {"sift": "SIFT", "xfeat": "XFeat", "xfeat_star": "XFeat*", "sp_lg": "SP+LG", "disk_lg": "DISK+LG", "aliked_lg": "ALIKED+LG",
         "eloftr": "EffLoFTR", "ufm": "UFM", "roma": "RoMa"}
BARS = [("raw", "alone", "0.55"), ("deroll_sift", "SIFT bootstrap", "0.70"), ("deroll_n15", "true roll, $15^\\circ$ off", "0.85"),
        ("deroll_oracle", "exact de-roll (oracle)", "0.25")]
LABELS = "abcdefghijklmnopqrstuvwxyz"


def style():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                         "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.linewidth": 0.6, "lines.linewidth": 1.1, "lines.markersize": 3.5, "legend.frameon": False})


def roll_figure(results, out):
    """figures/roll_megadepth.pdf (MegaDepth-1500 alone) or figures/roll_bench.pdf (several benchmarks): one column per
    benchmark with a roll-stress run.  Top: pose AUC@5 of every matcher alone against the roll of image B.  Bottom: the
    mean over the five rolled settings (30-180 degrees) with image B de-rolled first by nothing, by the SIFT bootstrap, by
    the true roll 15 degrees off (only when every shown benchmark has it) and by the true roll (an oracle).  A matcher is
    shown whose plain cell is complete at every roll in every shown benchmark."""
    benches = [(label, roll_cells(results, run)) for run, label in ROLL_RUNS]
    benches = [(label, t) for label, t in benches if t]
    if not benches:
        return None
    auc = lambda c: None if c is None else c["auc_poselib"]["auc@5"]  # noqa: E731
    methods = [m for m in ORDER if all((m, 0.0, "raw") in t for _, t in benches)]
    means = {(label, m): roll_means(t, m, auc) for label, t in benches for m in methods}
    arms = [b for b in BARS if all(means[(label, m)][b[0]] is not None for label, _ in benches for m in methods)]
    name = "roll_megadepth" if [label for label, _ in benches] == ["MegaDepth-1500"] else "roll_bench"
    n = len(benches)
    fig, axes = plt.subplots(2, n, figsize=(7.16, 3.15 if n == 1 else 4.15), squeeze=False)
    colors = {m: f"C{i}" for i, m in enumerate(methods)}
    for j, (label, t) in enumerate(benches):
        top, bottom = axes[0][j], axes[1][j]
        for m in methods:
            top.plot(ROLLS, [auc(t[(m, r, "raw")]) for r in ROLLS], marker=MARKERS.get(m, "o"), color=colors[m],
                     label=NAMES[m].replace(" + ", "+").replace("EfficientLoFTR", "EffLoFTR").replace("UFM-Base", "UFM"))
        top.set_xticks(ROLLS)
        top.set_xlim(-8, 190)
        top.set_ylim(bottom=-2)
        top.set_title(f"({LABELS[j]}) {label}", loc="left")
        top.grid(True, color="0.9", linewidth=0.5)
        top.set_xlabel("roll of image $B$ (degrees)", labelpad=1)
        if j == 0:
            top.set_ylabel("pose AUC@5 (%)")
        width = 0.8 / len(arms)
        for k, (arm, text, shade) in enumerate(arms):
            bottom.bar([i + (k - (len(arms) - 1) / 2) * width for i in range(len(methods))],
                       [means[(label, m)][arm] for m in methods], width=width * 0.92, color=shade, edgecolor="black",
                       linewidth=0.4, label=text)
        bottom.set_xticks(range(len(methods)))
        bottom.set_xticklabels([SHORT[m] for m in methods], rotation=35, ha="right", rotation_mode="anchor")
        bottom.set_ylim(0, 76)
        bottom.set_yticks([0, 25, 50, 75])
        bottom.set_title(f"({LABELS[n + j]}) {label}, mean over the rolled settings", loc="left")
        bottom.grid(True, axis="y", color="0.9", linewidth=0.5)
        if j == 0:
            bottom.set_ylabel("mean pose AUC@5 (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()                 # two legend rows under the plots: the
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 9), handlelength=1.4, columnspacing=1.0,
               bbox_to_anchor=(0.5, 0.0))                                      # matchers, then the de-roll arms
    handles, labels = axes[1][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), handlelength=1.4, columnspacing=2.0,
               bbox_to_anchor=(0.5, 0.075))
    fig.tight_layout(pad=0.4, rect=(0, 0.235, 1, 1))                            # room for the tick labels and the legends
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
    return out / f"{name}.pdf"


def roll_curves(results, out):
    """figures/roll_curves.pdf: one panel per benchmark with a roll-stress run -- pose AUC@5 of every matcher alone against
    the roll of image B (a matcher is shown whose plain cell is complete at every roll in every shown benchmark).  The
    de-roll arms of the same runs are in the tables."""
    benches = [(label, roll_cells(results, run)) for run, label in ROLL_RUNS]
    benches = [(label, t) for label, t in benches if t]
    if not benches:
        return None
    auc = lambda c: None if c is None else c["auc_poselib"]["auc@5"]  # noqa: E731
    methods = [m for m in ORDER if all((m, 0.0, "raw") in t for _, t in benches)]
    n = len(benches)
    fig, axes = plt.subplots(1, n, figsize=(7.16, 1.95), squeeze=False)
    colors = {m: f"C{i}" for i, m in enumerate(methods)}
    for j, (label, t) in enumerate(benches):
        ax = axes[0][j]
        for m in methods:
            ax.plot(ROLLS, [auc(t[(m, r, "raw")]) for r in ROLLS], marker=MARKERS.get(m, "o"), color=colors[m],
                    label=NAMES[m].replace(" + ", "+").replace("EfficientLoFTR", "EffLoFTR").replace("UFM-Base", "UFM"))
        ax.set_xticks(ROLLS)
        ax.set_xlim(-8, 190)
        ax.set_ylim(bottom=-2)
        ax.set_title(f"({LABELS[j]}) {label}", loc="left")
        ax.grid(True, color="0.9", linewidth=0.5)
        ax.set_xlabel("roll of image $B$ (degrees)", labelpad=1)
        if j == 0:
            ax.set_ylabel("pose AUC@5 (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 9), handlelength=1.4, columnspacing=1.0,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.4, rect=(0, 0.16, 1, 1))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"roll_curves.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
    return out / "roll_curves.pdf"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="../results/cloud")
    p.add_argument("--out", default="../paper/egomatch_tip/figures")
    args = p.parse_args()
    style()
    path = roll_curves(args.results, args.out)
    print(path if path else "roll figures: no complete roll run under results/cloud/")
    bars = roll_figure(args.results, args.out)
    print(bars if bars else "")


if __name__ == "__main__":
    main()
