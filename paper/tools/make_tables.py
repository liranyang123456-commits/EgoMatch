"""Generate the LaTeX bodies of the data-heavy tables directly from the server records / summaries."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from recs import summary  # noqa: E402

HERE = os.path.dirname(__file__)
TEX = os.path.join(os.path.dirname(HERE), "tables")
os.makedirs(TEX, exist_ok=True)
S = json.load(open(os.path.join(HERE, "sota_final.json")))


def fmt(v, d=1):
    return "---" if v is None else f"{v:.{d}f}"


def mark(vals, higher=True):
    """index -> '\\textbf' / '\\underline' for best / second (ties share)."""
    xs = sorted({round(v, 1) for v in vals if v is not None}, reverse=higher)
    out = {}
    for i, v in enumerate(vals):
        if v is None:
            continue
        if xs and round(v, 1) == xs[0]:
            out[i] = "b"
        elif len(xs) > 1 and round(v, 1) == xs[1]:
            out[i] = "u"
    return out


def deco(s, m):
    if m == "b":
        return f"\\textbf{{{s}}}"
    if m == "u":
        return f"\\underline{{{s}}}"
    return s


# ------------------------------------------------------------------ SOTA summary table
ROWS = [
    ("Frozen upright matchers", None),
    ("SP+LightGlue~\\cite{lindenberger2023lightglue}", "sp_lg|raw", "\\checkmark"),
    ("EfficientLoFTR~\\cite{wang2024eloftr}", "eloftr|raw", "\\checkmark"),
    ("RoMa~\\cite{edstedt2024roma}", "roma|raw", "\\checkmark"),
    ("Rotation-robust matchers (retrained)", None),
    ("Steerers~\\cite{bokman2024steerers}", "steerers|raw", "$\\times$"),
    ("Affine Steerers~\\cite{bokman2025affsteer}", "affsteer|raw", "$\\times$"),
    ("LoMa~\\cite{loma2025}", "loma|raw", "$\\times$"),
    ("LoMa-R~\\cite{nordstrom2026orientation}", "loma_r|raw", "$\\times$"),
    ("Dense and 3-D foundation matchers", None),
    ("RoMa~v2~\\cite{edstedt2025romav2}", "romav2|raw", "$\\times$"),
    ("MASt3R~\\cite{leroy2024mast3r}", "mast3r|raw", "$\\times$"),
    ("Frozen matcher + VGGT roll prior~\\cite{wang2025vggt}", None),
    ("ELoFTR + VGGT", "eloftr|vggt", "\\checkmark"),
    ("RoMa + VGGT", "roma|vggt", "\\checkmark"),
    ("Frozen matcher + EpiHDec-X (ours)", None),
    ("SP+LG + EpiHDec-X", "sp_lg|ours", "\\checkmark"),
    ("ELoFTR + EpiHDec-X", "eloftr|ours", "\\checkmark"),
    ("RoMa + EpiHDec-X", "roma|ours", "\\checkmark"),
    ("ELoFTR + EpiHDec-X + Sel", "eloftr|sel", "\\checkmark"),
    ("RoMa + EpiHDec-X + Sel", "roma|sel", "\\checkmark"),
]
BENCH = ["md", "sn", "tum", "7s", "sim", "hp"]


def sota_table():
    labels = [r[1] for r in ROWS if r[1]]
    # columns: per bench (upright, rolled)
    cols = []
    for b in BENCH:
        for key in ("upright", "rolled"):
            cols.append([(S["agg"][b].get(l) or {}).get(key) for l in labels])
    # HPatches Sel lives in per_roll of hp (sel247_hp) -> already inside agg under 'eloftr|sel'/'roma|sel'
    marks = [mark(c) for c in cols]
    # average rank of the rolled mean over the six domains; pool = rows evaluated on all six domains
    pool = [i for i, l in enumerate(labels) if all(cols[2 * bi + 1][i] is not None for bi in range(len(BENCH)))]
    ranks = {}
    for bi, b in enumerate(BENCH):
        c = cols[2 * bi + 1]
        order = sorted([c[i] for i in pool], reverse=True)
        for i in pool:
            ranks.setdefault(labels[i], []).append(1 + order.index(c[i]))
    avg_rank = [float(np.mean(ranks[l])) if l in ranks else None for l in labels]
    json.dump({l: r for l, r in zip(labels, avg_rank) if r is not None}, open(os.path.join(HERE, "avg_rank.json"), "w"), indent=1)
    rmark = mark([(-r if r is not None else None) for r in avg_rank])
    lines = []
    li = 0
    for r in ROWS:
        if r[1] is None:
            lines.append(f"\\multicolumn{{15}}{{l}}{{\\emph{{{r[0]}}}}} \\\\")
            continue
        name, lab, fz = r
        cells = []
        for ci, c in enumerate(cols):
            cells.append(deco(fmt(c[li]), marks[ci].get(li)))
        rk = avg_rank[li]
        cells.append(deco(fmt(rk), rmark.get(li)) if rk is not None else "---")
        lines.append(f"{name} & {fz} & " + " & ".join(cells) + " \\\\")
        li += 1
    body = "\n".join(lines)
    open(os.path.join(TEX, "tab_sota_body.tex"), "w", encoding="utf-8").write(body)
    print("SOTA avg rank:", {l: (None if r is None else round(r, 2)) for l, r in zip(labels, avg_rank)})


# ------------------------------------------------------------------ main 9-matcher plug-in table
MAT = [("sift", "SIFT~\\cite{lowe2004sift}"), ("xfeat", "XFeat~\\cite{potje2024xfeat}"), ("xfeat_star", "XFeat*~\\cite{potje2024xfeat}"),
       ("sp_lg", "SP+LG~\\cite{lindenberger2023lightglue}"), ("disk_lg", "DISK+LG~\\cite{tyszkiewicz2020disk}"),
       ("aliked_lg", "ALIKED+LG~\\cite{zhao2023aliked}"), ("eloftr", "ELoFTR~\\cite{wang2024eloftr}"),
       ("ufm", "UFM~\\cite{zhang2025ufm}"), ("roma", "RoMa~\\cite{edstedt2024roma}")]
BEN6 = ["megadepth1500", "scannet1500", "tum", "7scenes", "egodeform", "hpatches"]


def main_table():
    lines = []
    for m, name in MAT:
        vals = {}
        for b in BEN6:
            hp = b == "hpatches"
            s4, s3 = summary(f"final4_{b}"), summary(f"final3_{b}")

            def g(s, r, arm):
                c = s.get(f"all | {r} | {m} | {arm}")
                if c is None:
                    return None
                return 100.0 * c["correct@3"] if hp else c["auc_poselib"]["auc@5"]
            vals[b] = {arm: (g(s4, "0.0", a if arm != "L" else "deroll_model") if arm != "L" else g(s3, "0.0", "deroll_model"),
                             g(s4, "60.0", a) if arm != "L" else g(s3, "60.0", "deroll_model"))
                       for arm, a in (("raw", "raw"), ("sift", "deroll_sift"), ("L", "deroll_model"), ("X", "deroll_model"), ("oracle", "deroll_oracle"))}
        arms = [("raw", "Plain"), ("sift", "+ SIFT"), ("X", "+ \\textbf{EpiHDec-X}"), ("oracle", "\\emph{Oracle}")]
        for ai, (arm, an) in enumerate(arms):
            cells = []
            for b in BEN6:
                v0, v60 = vals[b][arm]
                # best / second among non-oracle arms at 60 deg
                pool = [vals[b][a][1] for a, _ in arms[:3]]
                mk = mark(pool).get(ai) if arm != "oracle" else None
                s0 = fmt(v0)
                s60 = deco(fmt(v60), mk)
                if arm == "oracle":
                    s0, s60 = f"\\emph{{{s0}}}", f"\\emph{{{fmt(v60)}}}"
                cells += [s0, s60]
            head = f"\\multirow{{4}}{{*}}{{{name}}}" if ai == 0 else ""
            lines.append(f"{head} & {an} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    # roll error row
    cells = []
    for b in BEN6:
        if b == "hpatches":
            cells += ["---", "---"]
            continue
        e3, e4 = summary(f"final3_{b}"), summary(f"final4_{b}")
        r = []
        for roll in ("0.0", "60.0"):
            l_ = e3[f"all | {roll} | epihdec | model"]["dec_roll_err"]
            x_ = e4[f"all | {roll} | epihdec | model"]["dec_roll_err"]
            r.append(f"{l_:.1f}/\\textbf{{{x_:.1f}}}")
        cells += r
    lines.append("\\multicolumn{2}{l}{Median $|\\Delta\\theta|$ ($^\\circ$)\\dn, L/X} & " + " & ".join(cells) + " \\\\")
    open(os.path.join(TEX, "tab_main_body.tex"), "w", encoding="utf-8").write("\n".join(lines))


if __name__ == "__main__":
    sota_table()
    main_table()
    print("tables written to", TEX)
