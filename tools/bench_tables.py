"""Table bodies of the benchmark runs for the paper draft, from the summaries synced from the cloud
(results/cloud/<run>/summary.json): every printed cell must hold every pair of its benchmark without an error; a cell
that does not is left out with a notice on stderr, so an incomplete run cannot reach the draft.

    python tools/bench_tables.py --results ../results/cloud --out ../paper/egomatch_tip/tables

    tab_alone_pose.tex      matchers alone (no prior, roll 0): pose AUC@5/10/20 (PoseLib) on MegaDepth-1500,
                            ScanNet-1500, TUM RGB-D, 7-Scenes and the endoscopy simulation
    tab_alone_mma.tex       the same runs: MMA@3 (percent) and the percent of pairs it is defined on
    tab_alone_hpatches.tex  matchers alone: HPatches, pairs with a homography of mean corner error <= 1 / 2 / 3 px,
                            MMA at 1 / 3 px (percent)
    tab_roll_md.tex         roll stress on MegaDepth-1500 (roll_md1500): matcher alone at every roll, then the mean over the
                            rolled settings per de-roll arm (nothing, SIFT bootstrap, true roll 15 / 5 degrees off, exact)
    tab_roll_hpatches.tex   the same for HPatches (roll_hpatches) in homography correct@3
    tab_roll_bench.tex      roll stress per benchmark (roll_md1500, roll_scannet1500, roll_7scenes, roll_egodeform): matcher
                            alone at roll 0, then the rolled mean de-rolled by nothing / the SIFT bootstrap / the true roll
    tab_decoupler_roll.tex  the decoupler's own roll estimate (s1_roll_20000_<bench>): per benchmark and matcher, roll 0, every
                            rolled setting and the rolled mean, de-rolled by nothing / the SIFT bootstrap / EpiHDec / the true
                            roll; last row the decoupler's median roll error

The external matchers (results/cloud/<bench>_ext) join the rows of the internal ones as soon as their summaries are
synced.  A benchmark joins a table when its summary is there; the best value of a column is set in bold.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

NAMES = {"sift": "SIFT + MNN", "xfeat": "XFeat", "xfeat_star": "XFeat*", "sp_lg": "SP + LightGlue", "disk_lg": "DISK + LightGlue",
         "aliked_lg": "ALIKED + LightGlue", "steerers": "Steerers", "affsteer": "Affine steerers", "loma": "LoMa",
         "loma_r": "LoMa-R", "omniglue": "OmniGlue",
         "eloftr": "EfficientLoFTR", "ufm": "UFM-Base", "roma": "RoMa", "romav2": "RoMa v2", "mast3r": "MASt3R",
         "dune_mast3r": "DUNE-MASt3R", "vggt": "VGGT"}
ORDER = ["sift", "xfeat", "xfeat_star", "sp_lg", "disk_lg", "aliked_lg", "steerers", "affsteer", "loma", "loma_r", "omniglue",
         "eloftr", "ufm", "roma", "romav2", "mast3r", "dune_mast3r", "vggt"]
GROUPS = {"sp_lg", "steerers", "omniglue", "eloftr", "mast3r"}                # a line of space before these rows
POSE = [("md1500_raw", "md1500_ext", "MegaDepth-1500", 1500), ("scannet1500_raw", "scannet1500_ext", "ScanNet-1500", 1500),
        ("tum_raw", "tum_ext", "TUM RGB-D", 750), ("7scenes_raw", "7scenes_ext", "7-Scenes", 700),
        ("egodeform_raw", "egodeform_ext", "endoscopy simulation", 300)]
HPATCHES = ("hpatches_raw", "hpatches_ext", 580)


def cells(results, runs, method, arm, pairs):
    """The 'all' cell of (method, arm): from the first of the ``runs`` that has it; None without it.  A cell that does not
    hold every pair, or that holds an error, is announced and counts as missing: one failed run must not keep the other
    results out of the draft."""
    for name in runs:
        path = Path(results) / name / "summary.json"
        if not path.is_file():
            continue
        cell = json.load(open(path))["summary"].get(f"all | 0.0 | {method} | {arm}")
        if cell is None:
            continue
        if cell.get("pairs") != pairs or cell.get("errors", 0):
            print(f"not printed: {name} / {method}: {cell.get('pairs')} pairs, {cell.get('errors')} errors "
                  f"(expected {pairs} complete pairs)", file=sys.stderr)
            return None
        return cell
    return None


def fmt(x):
    return f"{100.0 * x:.1f}"


def best(values, tol=0.051):
    """Indices of the best value (``None`` is missing); values within ``tol`` of it count as the best.  ``tol`` is in the
    unit of the values: 0.051 for AUC in percent, 5.1e-4 (= 0.051 points) for MMA and homography accuracy, which are
    fractions (with 0.051 there every value within 5 points of the best was set in bold)."""
    nums = [v for v in values if v is not None]
    if not nums:
        return set()
    return {i for i, v in enumerate(values) if v is not None and abs(v - max(nums)) < tol}


def emit(results, out, name, runs, note, rows, values):
    """One table body: a row per (method, cells) with a line of space before a new group."""
    lines = []
    for m, parts in zip([m for m, _ in rows], values):
        lines.append((r"\addlinespace" + "\n" if m in GROUPS else "") + NAMES[m] + " & " + " & ".join(parts) + r" \\")
    text = (f"% generated {time.strftime('%Y-%m-%d %H:%M')} by tools/bench_tables.py from "
            f"{', '.join(r for r in runs if (Path(results) / r / 'summary.json').is_file())}; {note}\n" + "\n".join(lines) + "\n")
    (Path(out) / name).write_bytes(text.encode("utf-8"))
    return text


def pose_rows(results):
    """The benchmarks present and, per matcher, its 'all' cell on each (None where it was not run)."""
    present = [b for b in POSE if cells(results, b[:2], ORDER[0], "raw", b[3]) is not None]
    rows = [(m, [cells(results, b[:2], m, "raw", b[3]) for b in present]) for m in ORDER]
    return present, [(m, c) for m, c in rows if any(c)]


def bold(text, on):
    return r"\textbf{" + text + "}" if on else text


def pose_tables(results, out):
    present, rows = pose_rows(results)
    hp = {m: cells(results, HPATCHES[:2], m, "raw", HPATCHES[2]) for m, _ in rows}      # HPatches joins both tables
    has_hp = any(c is not None for c in hp.values())

    def hp_acc(c):                                                             # percent of homographies within 3 px
        return None if c is None else 100.0 * c["correct@3"]

    def hp_mma(c):
        return c["mma@3"] if c and c.get("mma_pairs", 0) >= 0.9 * HPATCHES[2] else None

    def auc5(c, pairs):
        return c["auc_poselib"]["auc@5"] if c else None

    def mma3(c, pairs):                                                         # only where the matcher is defined on 90 % of the pairs
        return c["mma@3"] if c and c.get("mma_pairs", 0) >= 0.9 * pairs else None

    win_auc = [best([auc5(cs[j], b[3]) for _, cs in rows]) for j, b in enumerate(present)]
    win_mma = [best([mma3(cs[j], b[3]) for _, cs in rows], 5.1e-4) for j, b in enumerate(present)]
    win_hp = best([hp_acc(hp[m]) for m, _ in rows]) if has_hp else set()
    win_hp_mma = best([hp_mma(hp[m]) for m, _ in rows], 5.1e-4) if has_hp else set()
    aucs, mmas = [], []
    for i, (name, cs) in enumerate(rows):
        a, m = [], []
        for j, c in enumerate(cs):
            if c is None:
                a.append("--")
                m += ["--", "--"]
                continue
            v = c["auc_poselib"]
            a.append(bold(f"{v['auc@5']:.1f}/{v['auc@10']:.1f}/{v['auc@20']:.1f}", i in win_auc[j]))
            if not (c and c.get("mma_pairs", 0)):
                m += ["--", "0"]
            else:
                m += [bold(fmt(c["mma@3"]), i in win_mma[j]), f"{100.0 * c['mma_pairs'] / present[j][3]:.0f}"]
        if has_hp:
            c = hp[name]
            if c is None:
                a.append("--")
                m += ["--", "--", "--"]
            else:
                a.append(bold(f"{100.0 * c['correct@1']:.1f}/{100.0 * c['correct@2']:.1f}/{100.0 * c['correct@3']:.1f}",
                              i in win_hp))
                m += ([bold(fmt(c["mma@3"]), i in win_hp_mma), fmt(c["mma@1"]),
                       f"{100.0 * c['mma_pairs'] / HPATCHES[2]:.0f}"] if c.get("mma_pairs", 0) else ["--", "--", "0"])
        aucs.append(a)
        mmas.append(m)
    names = [r for b in present for r in b[:2] if (Path(results) / r / "summary.json").is_file()]     # raw runs and external ones
    names += [r for r in HPATCHES[:2] if (Path(results) / r / "summary.json").is_file()]
    count = f"{len(present)} benchmarks with {', '.join(str(b[3]) for b in present)} pairs"
    count += f"; HPatches {HPATCHES[2]} pairs: homographies within 1/2/3 px in percent" if has_hp else ""
    pose = emit(results, out, "tab_alone_pose.tex", names,
                f"{count}; pose AUC in percent (PoseLib); best AUC@5 and best HPatches correct@3 in bold; no prior, roll 0",
                rows, aucs)
    mma = emit(results, out, "tab_alone_mma.tex", names,
               "MMA@3 in percent (mean over the pairs with an evaluated match), cov = percent of such pairs; HPatches: MMA@3, "
               "MMA@1, cov; best MMA@3 among the matchers with cov >= 90 in bold; no prior, roll 0", rows, mmas)
    return pose, mma, present


def hpatches_table(results, out):
    rows = [(m, cells(results, HPATCHES[:2], m, "raw", HPATCHES[2])) for m in ORDER]
    rows = [(m, c) for m, c in rows if c is not None]
    keys = ["correct@1", "correct@2", "correct@3", "mma@1", "mma@3"]
    win = [best([c[k] for _, c in rows], 5.1e-4) for k in keys]
    values = [[bold(fmt(c[k]), i in win[j]) for j, k in enumerate(keys)] for i, (_, c) in enumerate(rows)]
    return emit(results, out, "tab_alone_hpatches.tex", list(HPATCHES[:2]),
                f"{HPATCHES[2]} pairs; percent of pairs; no prior, roll 0", rows, values)


ROLLS = [0.0, 30.0, 60.0, 90.0, 135.0, 180.0]
ROLL_ARMS = [("raw", "alone"), ("deroll_sift", "SIFT bootstrap"), ("deroll_n15", "$15^\\circ$ off"),
             ("deroll_n5", "$5^\\circ$ off"), ("deroll_oracle", "exact")]
ROLL_COMMON = ["raw", "deroll_sift", "deroll_oracle"]                           # the arms every roll-stress run has
ROLL_RUNS = [("roll_md1500", "MegaDepth-1500"), ("roll_scannet1500", "ScanNet-1500"), ("roll_7scenes", "7-Scenes"),
             ("roll_egodeform", "endoscopy simulation")]


def auc5(c):
    return None if c is None else c["auc_poselib"]["auc@5"]


def correct3(c):
    return None if c is None else c["correct@3"]


def roll_cells(results, run, pairs=None):
    """(method, roll, arm) -> 'all' cell of a roll-stress run for the matchers whose plain cell exists at every roll;
    None where a cell is missing or incomplete.  Without ``pairs`` the run's own pair count (summary config) is expected."""
    path, table = Path(results) / run / "summary.json", {}
    if not path.is_file():
        return table
    summary = json.load(open(path))
    if not pairs:
        # run_bench.py stores the pair count in the config; bench_import.py, which rewrites the file when an external
        # matcher joins the run, stores the export's meta there instead -> then the largest complete plain cell has it
        pairs = (summary.get("config", {}).get("pairs")
                 or max((c.get("pairs", 0) for k, c in summary["summary"].items() if k.startswith("all |") and k.endswith("| raw")),
                        default=0))
    summary = summary["summary"]

    def get(m, r, a):                                                  # keys are written with one decimal: "all | 135.0 | roma | raw"
        cell = summary.get(f"all | {r:.1f} | {m} | {a}")
        if cell is not None and (cell.get("pairs") != pairs or cell.get("errors", 0)):
            print(f"not printed: {run} / {m} / roll {r:g} / {a}: {cell.get('pairs')} pairs, {cell.get('errors')} errors",
                  file=sys.stderr)
            return None
        return cell
    for m in ORDER:
        if all(get(m, r, "raw") is not None for r in ROLLS):
            for r in ROLLS:
                for a, _ in ROLL_ARMS:
                    table[(m, r, a)] = get(m, r, a)
    return table


def roll_means(table, method, value):
    """Per de-roll arm, the mean of ``value`` over the five rolled settings; None where one of the cells is missing."""
    out = {}
    for arm, _ in ROLL_ARMS:
        cells = [table.get((method, r, arm)) for r in ROLLS[1:]]
        out[arm] = float(np.mean([value(c) for c in cells])) if all(c is not None for c in cells) else None
    return out


def num(v, scale):
    return "--" if v is None else f"{scale * v:.1f}"


def roll_table(results, out, run, name, value=auc5, scale=1.0):
    """tab_roll_<name>.tex: the plain matcher at every roll, then the mean over the rolled settings (30..180 degrees) per
    de-roll arm that the run has; a method is left out that has no complete plain cell at every roll."""
    table = roll_cells(results, run)
    if not table:
        return None
    methods = [m for m in ORDER if (m, 0.0, "raw") in table]
    means = {m: roll_means(table, m, value) for m in methods}
    arms = [a for a, _ in ROLL_ARMS if any(means[m][a] is not None for m in methods)]
    lines = [NAMES[m] + " & " + " & ".join([num(value(table[(m, r, "raw")]), scale) for r in ROLLS]
                                           + [num(means[m][a], scale) for a in arms]) + r" \\" for m in methods]
    pairs = json.load(open(Path(results) / run / "summary.json")).get("config", {}).get("pairs", 0)
    note = (f"{run}, {pairs} pairs; columns 1-6: the matcher alone at each roll of image B; columns 7-{6 + len(arms)}: the mean "
            f"over the five rolled settings (30-180 deg) per de-roll arm ({', '.join(dict(ROLL_ARMS)[a] for a in arms)})")
    text = (f"% generated {time.strftime('%Y-%m-%d %H:%M')} by tools/bench_tables.py; {note}\n" + "\n".join(lines) + "\n")
    (Path(out) / f"tab_roll_{name}.tex").write_bytes(text.encode("utf-8"))
    return text


def roll_bench_table(results, out, runs=None):
    """tab_roll_bench.tex: one line per matcher and, per benchmark with a roll-stress run, its plain pose AUC@5 at roll 0 and
    the mean over the rolled settings (30..180 degrees) with image B de-rolled first by nothing, by the SIFT bootstrap and by
    the true roll (an oracle); a benchmark is left out whose roll-stress summary is not there.  ``runs`` selects the
    benchmarks (default ROLL_RUNS; the draft leaves MegaDepth-1500 to its detailed table)."""
    benches = [(name, roll_cells(results, run)) for run, name in (runs or ROLL_RUNS)]
    rows = [(m, [{"alone": auc5(t.get((m, 0.0, "raw"))), **roll_means(t, m, auc5)} for _, t in benches]) for m in ORDER]
    rows = [(m, bs) for m, bs in rows if any(b["alone"] is not None for b in bs)]
    keep = [j for j in range(len(benches)) if any(bs[j]["alone"] is not None for _, bs in rows)]     # benchmarks with a run
    rows, benches = [(m, [b for j, b in enumerate(bs) if j in keep]) for m, bs in rows], [benches[j] for j in keep]
    if not rows:
        return None
    lines = [((r"\addlinespace" + "\n" if m in GROUPS else "") + NAMES[m] + " & "
              + " & ".join(num(b[c], 1.0) for b in bs for c in ["alone"] + ROLL_COMMON) + r" \\") for m, bs in rows]
    note = ("pose AUC@5 in percent; per benchmark: the plain matcher at roll 0, then the mean over the five rolled settings "
            "(30-180 deg) with image B de-rolled first by nothing, by the SIFT bootstrap and by the true roll (oracle); "
            + ", ".join(f"{name} = {run}" for run, name in ROLL_RUNS if name in {n for n, _ in benches}))
    text = (f"% generated {time.strftime('%Y-%m-%d %H:%M')} by tools/bench_tables.py; {note}\n" + "\n".join(lines) + "\n")
    (Path(out) / "tab_roll_bench.tex").write_bytes(text.encode("utf-8"))
    return text


DEC_ROOT = "s1_roll_20000"                # results/cloud/<root>_<bench>: roll runs that carry the decoupler's own estimate
DEC_RUNS = [("md300", "MegaDepth-1500"), ("sc150", "ScanNet-1500"), ("egodeform", "endoscopy simulation")]
DEC_ARMS = [("raw", "rolled"), ("deroll_sift", "SIFT bootstrap"), ("deroll_model", r"\emph{EpiHDec}"),
            ("deroll_oracle", "true roll")]


def decoupler_cells(results, run):
    """(method, roll, arm) -> 'all' cell of a decoupler roll run, and its rolls.  The pair count expected is that of the
    largest complete plain cell (the probe runs do not store it in their config); an incomplete cell counts as missing."""
    path = Path(results) / run / "summary.json"
    if not path.is_file():
        return {}, []
    summary = json.load(open(path))["summary"]
    pairs = max((c.get("pairs", 0) for k, c in summary.items() if k.startswith("all |") and k.endswith("| raw")
                 and not c.get("errors", 0)), default=0)
    table, rolls = {}, set()
    for key, cell in summary.items():
        if key.startswith("all |"):
            _, roll, method, arm = key.split(" | ")
            if cell.get("pairs") == pairs and not cell.get("errors", 0):
                table[(method, float(roll), arm)] = cell
                rolls.add(float(roll))
            else:
                print(f"not printed: {run} / {method} / roll {float(roll):g} / {arm}: {cell.get('pairs')} pairs, "
                      f"{cell.get('errors')} errors (expected {pairs} complete pairs)", file=sys.stderr)
    return table, sorted(rolls)


def decoupler_roll_table(results, out, root=DEC_ROOT, runs=None):
    """tab_decoupler_roll.tex: per benchmark with a decoupler roll run (<root>_<bench>), the pose AUC@5 of every matcher at
    roll 0 and at each rolled setting, with image B de-rolled first by nothing, by the SIFT bootstrap, by the decoupler and by
    the true roll, then the mean over the rolled settings; the last row gives the decoupler's median roll error.  Per matcher,
    the best de-roll arm of a column is set in bold."""
    runs = runs or DEC_RUNS
    benches = []                                        # (short name, benchmark, cells, rolls) of the runs that are there
    for short, name in runs:
        table, rolls = decoupler_cells(results, f"{root}_{short}")
        if table:
            benches.append((short, name, table, rolls))
    if not benches:
        return None
    methods = [m for m in ORDER if all((m, 0.0, "raw") in t for _, _, t, _ in benches)]

    def grid(m, arm):                                    # per benchmark: every roll, then the mean over the rolled settings
        row = []
        for _, _, t, rolls in benches:
            rolled = [auc5(t.get((m, r, arm))) for r in rolls if r]
            mean = float(np.mean(rolled)) if rolled and all(v is not None for v in rolled) else None
            row += [auc5(t.get((m, r, arm))) for r in rolls] + [mean]
        return row
    lines = []
    for m in methods:
        rows = [grid(m, a) for a, _ in DEC_ARMS]
        win = [best([r[j] for r in rows]) if any(r[j] for r in rows) else set() for j in range(len(rows[0]))]   # no bold on zeros
        for i, ((arm, label), row) in enumerate(zip(DEC_ARMS, rows)):
            name = NAMES[m] if arm == "raw" else r"\quad " + label
            lines.append((r"\addlinespace" + "\n" if arm == "raw" and m in GROUPS else "") + name + " & "
                         + " & ".join(num(v, 1.0) if v is None else bold(num(v, 1.0), i in win[j])
                                      for j, v in enumerate(row)) + r" \\")
    err = [(t.get(("epihdec", r, "model")) or {}).get("dec_roll_err") for _, _, t, rolls in benches for r in rolls + [None]]
    lines.append(r"\addlinespace" + "\n" + r"\emph{EpiHDec} roll error & "
                 + " & ".join("--" if v is None else f"{v:.1f}" for v in err) + r" \\")
    note = ("pose AUC@5 in percent; per benchmark: roll 0, every rolled setting and the mean over the rolled settings, with "
            "image B de-rolled first by nothing / the SIFT bootstrap / EpiHDec / the true roll (an oracle, an upper bound "
            "rather than a method); last row: the decoupler's median roll error in degrees; "
            + ", ".join(f"{name} = {root}_{short} ({t[methods[0], 0.0, 'raw']['pairs']} pairs)"
                        for short, name, t, _ in benches))
    text = (f"% generated {time.strftime('%Y-%m-%d %H:%M')} by tools/bench_tables.py; {note}\n" + "\n".join(lines) + "\n")
    (Path(out) / "tab_decoupler_roll.tex").write_bytes(text.encode("utf-8"))
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="../results/cloud")
    p.add_argument("--out", default="../paper/egomatch_tip/tables")
    args = p.parse_args()
    pose, mma, present = pose_tables(args.results, args.out)
    hp = hpatches_table(args.results, args.out)
    roll = roll_table(args.results, args.out, "roll_md1500", "md")
    hp_roll = roll_table(args.results, args.out, "roll_hpatches", "hpatches", correct3, 100.0)
    bench_roll = roll_bench_table(args.results, args.out, [b for b in ROLL_RUNS if b[1] != "MegaDepth-1500"])
    decoupler = decoupler_roll_table(args.results, args.out)
    print("benchmarks:", ", ".join(f"{b[2]} ({b[3]})" for b in present))
    print(pose)
    print(mma)
    print(hp)
    for table in (roll, hp_roll, bench_roll, decoupler):
        if table:
            print(table)


if __name__ == "__main__":
    main()
