"""Tables and figures of the paper from benchmark records.

    python tools/bench_report.py --results <workspace>/results/bench --out <workspace>/results/report
    python tools/bench_report.py --results <workspace>/results/decoupler --out <workspace>/results/report_decoupler --only s1_step20000

Every sub-directory of --results with a records.jsonl is one run (tools/run_bench.py, or tools/bench_import.py for a
matcher of another environment).  Per benchmark, roll angle, method, arm and group the run with the most pairs is
used, so a full run and a later import into another run directory combine.  Writes
    <out>/tables/<name>.md and .tex      main tables (pose AUC / homography accuracy), arms with sign tests, roll stress,
                                         prior study, gate-threshold analysis of the trained decoupler's arms
    <out>/figures/<name>.pdf and .png    paper figures
    <out>/report.json                    the numbers behind them, with paired sign tests against the "raw" arm
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_bench import aggregate, headline  # noqa: E402  (same directory)

NAMES = {"sift": "SIFT", "xfeat": "XFeat", "xfeat_star": "XFeat*", "sp_lg": "SuperPoint+LightGlue", "disk_lg": "DISK+LightGlue",
         "aliked_lg": "ALIKED+LightGlue", "eloftr": "EfficientLoFTR", "ufm": "UFM-Base", "roma": "RoMa", "mast3r": "MASt3R", "omniglue": "OmniGlue",
         "dune_mast3r": "DUNE-MASt3R", "romav2": "RoMaV2", "steerers": "Steerers", "loma": "LoMa-B", "loma_r": "LoMa-R"}
ORDER = list(NAMES)
BENCH_NAMES = {"megadepth1500": "MegaDepth-1500", "scannet1500": "ScanNet-1500", "hpatches": "HPatches", "tum": "TUM RGB-D", "7scenes": "7-Scenes", "egodeform": "EgoDeform (endoscopy simulation)", "scared": "SCARED (real laparoscopy)"}
ARM_NAMES = {"raw": "none", "deroll_oracle": "de-roll (exact)", "deroll_n5": "de-roll ($5^\\circ$ err.)", "deroll_n15": "de-roll ($15^\\circ$ err.)",
             "warp_gt": "warp, exact", "warp_n3": "warp, $\\sigma{=}3$", "warp_n8": "warp, $\\sigma{=}8$", "warp_rot": "warp, rot.",
             "bias_gt": "bias, exact", "bias_n3": "bias, $\\sigma{=}3$", "bias_n8": "bias, $\\sigma{=}8$", "bias_rot": "bias, rot.",
             "deroll_model": "de-roll (EpiHDec)", "warp_model": "warp (EpiHDec)", "bias_model": "bias (EpiHDec)",
             "bias_model_iso": "bias, isotropic", "bias_model_nogate": "bias, no gate",
             "deroll_sift": "de-roll (SIFT)", "warp_sift": "warp, SIFT hom."}
MARKERS = {"sift": "o", "xfeat": "v", "xfeat_star": "^", "sp_lg": "s", "disk_lg": "D", "aliked_lg": "P", "eloftr": "X", "ufm": "*",
           "roma": "h", "mast3r": "3", "dune_mast3r": "d", "romav2": "H", "omniglue": "G", "steerers": "S", "loma": "L", "loma_r": "R"}
ORACLE_ROLL_ARMS = ("raw", "deroll_sift", "deroll_oracle", "deroll_n5", "deroll_n15")
MODEL_ROLL_ARMS = ("raw", "deroll_model", "warp_model")
BIAS_ARMS = ("bias_model", "bias_model_iso", "bias_model_nogate")
GATES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01)
OUT = None


def arm_label(arm):
    return ARM_NAMES.get(arm, arm).replace("$\\sigma{=}", "sigma=").replace("$^\\circ$", "°").replace("$", "")


class Run:
    def __init__(self, folder: Path):
        self.name = folder.name
        meta = folder / "meta.json"
        if meta.exists():
            self.config = json.load(open(meta))
        elif (folder / "summary.json").exists():
            self.config = json.load(open(folder / "summary.json")).get("config", {})
        else:
            self.config = {}
        self.bench = self.config.get("bench")
        self.records = {}
        for line in open(folder / "records.jsonl"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            self.records[(float(r["roll"]), r["pair"], r["method"], r["arm"])] = r
        self.records = list(self.records.values())


def load_runs(results: Path, only=None):
    runs = [Run(d) for d in sorted(results.iterdir()) if (d / "records.jsonl").exists()]
    if only:
        runs = [r for r in runs if any(o in r.name for o in only)]
    return runs


def pick(runs, bench, roll, method, arm, group="all"):
    """The run with the most pairs for that cell, and its records (failed ones included)."""
    best, best_recs = None, []
    for run in runs:
        if run.bench != bench:
            continue
        recs = [r for r in run.records if float(r["roll"]) == roll and r["method"] == method and r["arm"] == arm
                and (group == "all" or group in r.get("groups", []))]
        if len(recs) > len(best_recs):
            best, best_recs = run, recs
    return best, best_recs


def cell(runs, bench, roll, method, arm, group="all"):
    return aggregate(pick(runs, bench, roll, method, arm, group)[1])


def by_pair(recs):
    return {r["pair"]: r for r in recs if "error" not in r}


def paired(a, b, key):
    """Two-sided sign test on the pairs both arms evaluated: wins of b over a, losses, p-value (smaller is better)."""
    from math import comb
    da, db = by_pair(a), by_pair(b)
    common = [p for p in da if p in db and key in da[p] and key in db[p] and da[p].get(key) is not None and db[p].get(key) is not None]
    if not common:
        return {"n": 0}
    better = float(np.mean([0.5 if db[p][key] == da[p][key] else float(db[p][key] < da[p][key]) for p in common]))
    wins, losses = sum(db[p][key] < da[p][key] for p in common), sum(db[p][key] > da[p][key] for p in common)
    n = wins + losses
    k = min(wins, losses)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"n": len(common), "frac_better": better, "wins": wins, "losses": losses, "p": p}


def metric_key(bench):
    return "corner_err" if bench == "hpatches" else "pose_err_poselib"


def fmt(x, digits=2, scale=1.0):
    return "--" if x is None or not np.isfinite(x) else f"{scale * x:.{digits}f}"


def write_table(name, md, tex=None):
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "tables" / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if tex:
        (OUT / "tables" / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def methods_of(runs, bench):
    return [m for m in ORDER if any(r.bench == bench and rec["method"] == m for r in runs for rec in r.records)]


def arms_of(runs, bench):
    return [a for a in ARM_NAMES if any(r.bench == bench and rec["arm"] == a for r in runs for rec in r.records)]


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
# main tables (unconditioned matchers)
# ----------------------------------------------------------------------------------------------------------------------------------------------------------------

def table_pose(runs, bench, report):
    """Pose AUC table of one benchmark (roll 0, raw arm), overall and per group key."""
    methods = methods_of(runs, bench)
    groups = defaultdict(set)
    for run in runs:
        if run.bench == bench:
            for r in run.records:
                for g in r.get("groups", []):
                    k, _, v = g.partition("=")
                    groups[k].add(v)
    md = [f"### {BENCH_NAMES.get(bench, bench)}: relative pose, unconditioned matchers (poselib estimator; failures = 90 deg)", "",
          "| method | pairs | AUC@5 | AUC@10 | AUC@20 | AUC@5 (OpenCV) | med. rot err (deg) | MMA@2 (%) | MMA@5 (%) | matches | ms |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    tex_rows = []
    for m in methods:
        agg = cell(runs, bench, 0.0, m, "raw")
        if not agg.get("pairs"):
            continue
        a, c = agg.get("auc_poselib", {}), agg.get("auc_cv2", {})
        vals = [fmt(a.get("auc@5")), fmt(a.get("auc@10")), fmt(a.get("auc@20")), fmt(c.get("auc@5")), fmt(agg.get("rot_med_poselib")),
                fmt(agg.get("mma@2"), 1, 100), fmt(agg.get("mma@5"), 1, 100), fmt(agg.get("n_mean"), 0), fmt(agg.get("ms_mean"), 0)]
        md.append(f"| {NAMES.get(m, m)} | {agg['pairs']} | " + " | ".join(vals) + " |")
        tex_rows.append(f"{NAMES.get(m, m)} & {agg['pairs']} & " + " & ".join(vals) + " \\\\")
        report.setdefault("tables", {}).setdefault(f"{bench}_pose", {})[m] = agg
    for g, values in sorted(groups.items()):
        for v in sorted(values):
            rows = []
            for m in methods:
                agg = cell(runs, bench, 0.0, m, "raw", f"{g}={v}")
                if agg.get("pairs"):
                    a = agg.get("auc_poselib", {})
                    rows.append(f"| {NAMES.get(m, m)} | {agg['pairs']} | " + " | ".join([fmt(a.get("auc@5")), fmt(a.get("auc@10")), fmt(a.get("auc@20")),
                                fmt(agg.get("rot_med_poselib")), fmt(agg.get("mma@2"), 1, 100), fmt(agg.get("mma@5"), 1, 100)]) + " |")
                    report.setdefault("tables", {}).setdefault(f"{bench}_pose", {}).setdefault(f"{g}={v}", {})[m] = agg
            if rows:
                md += [f"\n**{g} = {v}**\n", "| method | pairs | AUC@5 | AUC@10 | AUC@20 | med. rot err (deg) | MMA@2 (%) | MMA@5 (%) |",
                       "|---|---|---|---|---|---|---|---|", *rows]
    write_table(f"{bench}_pose", md, ["\\begin{tabular}{lrrrrrrrrr}", "\\toprule",
                                      "Method & Pairs & AUC@5 & AUC@10 & AUC@20 & AUC@5 (OpenCV) & Med. rot. err. & MMA@2 & MMA@5 & Matches & ms \\\\",
                                      "\\midrule", *tex_rows, "\\bottomrule", "\\end{tabular}"])


def table_homography(runs, bench, report):
    methods = methods_of(runs, bench)
    md = [f"### {BENCH_NAMES.get(bench, bench)}: homography estimation, unconditioned matchers (MAGSAC, 1 px)", "",
          "| split | method | pairs | correct@1 | correct@2 | correct@3 | H-AUC (10 px) | med. corner err (px) | MMA@2 (%) | MMA@5 (%) | matches | ms |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    tex = ["\\begin{tabular}{llrrrrrrrrr}", "\\toprule", "Split & Method & Pairs & C@1 & C@2 & C@3 & H-AUC & Med. err. & MMA@2 & MMA@5 & Matches & ms \\\\", "\\midrule"]
    for split, group in (("all", "all"), ("viewpoint", "type=v"), ("illumination", "type=i")):
        for m in methods:
            agg = cell(runs, bench, 0.0, m, "raw", group)
            if not agg.get("pairs"):
                continue
            vals = [fmt(agg.get("correct@1"), 1, 100), fmt(agg.get("correct@2"), 1, 100), fmt(agg.get("correct@3"), 1, 100),
                    fmt(agg.get("h_acc"), 1, 100), fmt(agg.get("corner_med"), 2), fmt(agg.get("mma@2"), 1, 100), fmt(agg.get("mma@5"), 1, 100),
                    fmt(agg.get("n_mean"), 0), fmt(agg.get("ms_mean"), 0)]
            md.append(f"| {split} | {NAMES.get(m, m)} | {agg['pairs']} | " + " | ".join(vals) + " |")
            tex.append(f"{split} & {NAMES.get(m, m)} & {agg['pairs']} & " + " & ".join(vals) + " \\\\")
            report.setdefault("tables", {}).setdefault(f"{bench}_homography", {}).setdefault(split, {})[m] = agg
        tex.append("\\midrule")
    write_table(f"{bench}_homography", md, tex[:-1] + ["\\bottomrule", "\\end{tabular}"])


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
# arms: sign tests, gate thresholds
# ----------------------------------------------------------------------------------------------------------------------------------------------------------------

def table_arms(runs, bench, report):
    """Every arm of every matcher at every roll angle with a paired sign test against 'raw' (roll 0: <bench>_arms)."""
    methods = methods_of(runs, bench)
    arms = arms_of(runs, bench)
    rolls = sorted({float(r["roll"]) for run in runs if run.bench == bench for r in run.records if r["arm"] != "raw"})
    if len(arms) < 2 or not rolls:
        return
    key = metric_key(bench)
    for roll in rolls:
        md = [f"### {BENCH_NAMES.get(bench, bench)}: arms at roll {roll:g} deg (sign test against no prior; "
              f"{'corner error' if key == 'corner_err' else 'pose error'} per pair)", "",
              "| method | arm | pairs | AUC@5 | AUC@10 | AUC@20 | med. err | MMA@3 (%) | matches | better than raw | sign test p | dec rot (deg) | dec EPE (px) | gate |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        tex = ["\\begin{tabular}{llrrrrrrrll}", "\\toprule", f"Matcher & Arm & Pairs & AUC@5 & AUC@10 & AUC@20 & Med. err. & MMA@3 & Matches & Significance & Dec. rot. err. \\\\",
               "\\midrule"]
        for m in methods:
            _, base_recs = pick(runs, bench, roll, m, "raw")
            for a in arms:
                agg, recs = cell(runs, bench, roll, m, a), pick(runs, bench, roll, m, a)[1]
                if not agg.get("pairs"):
                    continue
                s = paired(base_recs, recs, key) if a != "raw" else {"n": 0}
                au = agg.get("auc_poselib", {})
                med = agg.get("corner_med") if bench == "hpatches" else agg.get("rot_med_poselib")
                sig = "--" if a == "raw" else (f"p = {s['p']:.3g} ({s['wins']}/{s['n']})" if s.get("n") else "n/a")
                dec = [fmt(agg.get("dec_rot_err")), fmt(agg.get("dec_epe")), fmt(agg.get("dec_gate"))]
                if bench == "hpatches":
                    vals = [fmt(agg.get("correct@3"), 1, 100), fmt(agg.get("h_acc"), 1, 100), "--", fmt(med)]
                else:
                    vals = [fmt(au.get("auc@5")), fmt(au.get("auc@10")), fmt(au.get("auc@20")), fmt(med)]
                vals += [fmt(agg.get("mma@3"), 1, 100), fmt(agg.get("n_mean"), 0)]
                md.append(f"| {NAMES.get(m, m)} | {arm_label(a)} | {agg['pairs']} | " + " | ".join(vals)
                          + f" | {fmt(s.get('frac_better'), 3)} | {sig} | " + " | ".join(dec) + " |")
                mark = "" if a == "raw" else ("$^{**}$" if s.get("p", 1) < 0.01 else ("$^{*}$" if s.get("p", 1) < 0.05 else ""))
                tex.append(f"{NAMES.get(m, m) if a == 'raw' else ''} & {ARM_NAMES.get(a, a)} & {agg['pairs']} & " + " & ".join(vals) + f" & {mark} \\\\")
                report.setdefault("arms", {}).setdefault(bench, {}).setdefault(str(roll), {}).setdefault(m, {})[a] = {"agg": agg, "vs_raw": s}
            tex.append("\\midrule")
        write_table(f"{bench}_arms" if roll == 0 else f"{bench}_arms_roll{roll:g}", md, tex[:-1] + ["\\bottomrule", "\\end{tabular}"])


def gate_analysis(runs, bench, report):
    """Ablation of the gate: per pair the arm is used when the decoupler's gate is at least the threshold, otherwise the
    raw matcher; the headline metric against the threshold (1.01 = never, i.e. the raw matcher)."""
    rows = {}
    for m in methods_of(runs, bench):
        rolls = sorted({float(r["roll"]) for run in runs if run.bench == bench for r in run.records if r["method"] == m})
        for roll in rolls:
            raw = by_pair(pick(runs, bench, roll, m, "raw")[1])
            for arm in arms_of(runs, bench):
                if arm == "raw" or not arm.endswith("_model") and not arm.startswith("bias_model"):
                    continue
                recs = pick(runs, bench, roll, m, arm)[1]
                if not recs or not all("dec_gate" in r for r in recs if "error" not in r):
                    continue
                for t in GATES:
                    chosen = [r if "error" not in r and r.get("dec_gate", 0.0) >= t else raw.get(r["pair"]) for r in recs]
                    chosen = [r for r in chosen if r is not None]
                    agg = aggregate(chosen)
                    rows.setdefault(m, {}).setdefault(arm, {}).setdefault(str(roll), {})[str(t)] = {
                        "value": headline(agg) if agg.get("pairs") else None, "pairs": agg.get("pairs", 0),
                        "used": int(sum("error" not in r and r.get("dec_gate", 0.0) >= t and r["arm"] != "raw" for r in chosen))}
    if rows:
        report.setdefault("gate", {})[bench] = rows
    return rows


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------------------------------------------------------------------------

def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.grid": True, "grid.alpha": 0.3,
                         "lines.linewidth": 1.2, "lines.markersize": 3.5})
    return plt


def _save(fig, name, ext=("pdf", "png")):
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    for e in ext:
        fig.savefig(OUT / "figures" / f"{name}.{e}", dpi=300, bbox_inches="tight")
    return name


def unit_of(bench):
    return "success = corner error < 3 px (%)" if bench == "hpatches" else "pose AUC@5 (%)"


def figure_rolls(runs, bench, arms, report, name):
    """Headline metric against the camera roll, one line per matcher, one panel per arm."""
    rolls = sorted({float(r["roll"]) for run in runs if run.bench == bench for r in run.records})
    methods = [m for m in methods_of(runs, bench) if any(float(r["roll"]) == rolls[-1] and r["method"] == m and r["arm"] in arms
                                                         for run in runs if run.bench == bench for r in run.records)]
    arms = [a for a in arms if a in arms_of(runs, bench) and a != "raw"]
    if len(rolls) < 2 or not arms or not methods:
        return None
    plt = _style()
    fig, axes = plt.subplots(1, len(arms), figsize=(1.75 + 2.45 * len(arms), 2.2), squeeze=False)
    data = {}
    for ax, arm in zip(axes[0], arms):
        for m in methods:
            ys = []
            for roll in rolls:
                agg = cell(runs, bench, roll, m, arm)
                ys.append(headline(agg) if agg.get("pairs") else np.nan)
                if agg.get("pairs"):
                    data.setdefault(arm, {}).setdefault(m, {})[str(roll)] = {"value": headline(agg), "pairs": agg["pairs"]}
            ax.plot(rolls, ys, marker=MARKERS.get(m, "o"), label=NAMES.get(m, m), color=plt.cm.tab10(ORDER.index(m) % 10))
        ax.set_xlabel("camera roll of image 2 (deg)")
        ax.set_title(arm_label(arm))
        ax.set_xticks(rolls)
        ax.set_xticklabels([f"{r:g}" for r in rolls], rotation=45)
    axes[0][0].set_ylabel(unit_of(bench))
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(methods), 6), bbox_to_anchor=(0.5, 1.16), frameon=False)
    fig.tight_layout()
    plt.close(fig)
    report.setdefault("figures", {})[name] = data
    return _save(fig, name)


def figure_prior(runs, bench, report):
    """Grouped bars: headline metric per matcher for raw / exact warp / noisy warp / noisy bias, stars for significance."""
    arms = [a for a in ("raw", "warp_gt", "warp_n8", "warp_rot", "bias_n8", "bias_model") if a in arms_of(runs, bench)]
    methods = [m for m in ORDER if cell(runs, bench, 0.0, m, "raw").get("pairs")]
    if len(arms) < 2 or not methods:
        return None
    plt = _style()
    fig, ax = plt.subplots(figsize=(7.0, 2.3))
    width = 0.8 / len(arms)
    data = {}
    for i, arm in enumerate(arms):
        vals, sig = [], []
        for m in methods:
            agg = cell(runs, bench, 0.0, m, arm)
            recs = pick(runs, bench, 0.0, m, arm)[1]
            vals.append(headline(agg) if agg.get("pairs") else np.nan)
            sig.append(paired(pick(runs, bench, 0.0, m, "raw")[1], recs, metric_key(bench)) if agg.get("pairs") else {"n": 0})
            data.setdefault(arm, {})[m] = {"value": None if not agg.get("pairs") else headline(agg), "vs_raw": sig[-1]}
        x = np.arange(len(methods)) + (i - (len(arms) - 1) / 2) * width
        bars = ax.bar(x, vals, width * 0.92, label=arm_label(arm), alpha=0.55 + 0.45 * (arm == "raw"))
        for b, s, v in zip(bars, sig, vals):
            if np.isfinite(v) and s.get("n", 0) > 0 and s.get("p", 1.0) < 0.05:
                ax.text(b.get_x() + b.get_width() / 2, v, "*" if s["p"] >= 0.01 else "**", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels([NAMES.get(m, m).replace("+LightGlue", "") for m in methods], rotation=20, ha="right")
    ax.set_ylabel(unit_of(bench))
    ax.legend(ncol=len(arms), frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.17))
    ax.set_title(BENCH_NAMES.get(bench, bench) + ": the same ego-motion prior as RGB warp or as attention bias", y=1.2)
    fig.tight_layout()
    plt.close(fig)
    report.setdefault("figures", {})[f"prior_{bench}"] = data
    return _save(fig, f"prior_{bench}")


def figure_gate(runs, bench, report):
    """Headline metric against the gate threshold, one line per (matcher, arm) of the trained decoupler, roll 0."""
    rows = gate_analysis(runs, bench, report)
    if not rows:
        return None
    plt = _style()
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    lines = [(m, a) for m, arms in rows.items() for a in arms if "0.0" in arms]
    for i, (m, arm) in enumerate(lines):
        ys = [rows[m][arm]["0.0"][str(t)]["value"] for t in GATES]
        ax.plot(GATES, ys, marker=MARKERS.get(m, "o"), color=plt.cm.tab20(i % 20), label=f"{NAMES.get(m, m)}, {arm_label(arm)}")
    ax.set_xlabel("gate threshold (1.01 = never use the decoupler)")
    ax.set_ylabel(unit_of(bench))
    ax.legend(frameon=False, fontsize=5.5)
    ax.set_title(BENCH_NAMES.get(bench, bench) + ": the gate selects when the decoupler is used")
    fig.tight_layout()
    plt.close(fig)
    return _save(fig, f"gate_{bench}")


def main():
    global OUT
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True, help="directory holding one sub-directory per run")
    p.add_argument("--out", required=True)
    p.add_argument("--only", nargs="*", default=None, help="use only runs whose name contains one of these")
    args = p.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [r for r in load_runs(Path(args.results), args.only) if r.bench]
    print("runs:", ", ".join(f"{r.name} [{r.bench}, {len(r.records)} rec]" for r in runs))
    report = {"runs": {r.name: {"bench": r.bench, "records": len(r.records)} for r in runs}}
    figures = []
    for bench in sorted({r.bench for r in runs}):
        if bench == "hpatches":
            table_homography(runs, bench, report)
        else:
            table_pose(runs, bench, report)
        table_arms(runs, bench, report)
        for name in (figure_rolls(runs, bench, ORACLE_ROLL_ARMS, report, f"roll_{bench}"),
                     figure_rolls(runs, bench, MODEL_ROLL_ARMS, report, f"roll_model_{bench}"),
                     figure_prior(runs, bench, report), figure_gate(runs, bench, report)):
            if name:
                figures.append(name)
    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print("tables:", ", ".join(sorted(f.name for f in (OUT / "tables").glob("*.md"))) if (OUT / "tables").exists() else "-")
    print("figures:", ", ".join(figures) or "-")


if __name__ == "__main__":
    main()
