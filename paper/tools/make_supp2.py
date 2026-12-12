"""Supplement S7: YFCC100M per scene and the fine-tuned ELoFTR control (server results of 2026-12-12)."""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from make_tables2 import NEW, YFCC4, bold_best, deco, f1, yfcc_pooled  # noqa: E402

HERE = os.path.dirname(__file__)
OUT = os.path.join(os.path.dirname(HERE), "supplement", "tables")
SC = {"buckingham_palace": "Buckingham Palace", "notre_dame_front_facade": "Notre-Dame", "reichstag": "Reichstag",
      "sacre_coeur": "Sacr\\'e-C\\oe ur"}


def auc(s, key):
    c = s.get(key)
    return None if c is None or "auc_poselib" not in c else c["auc_poselib"]["auc@5"]


def yfcc():
    L = []
    groups = [(SC[s], (s,)) for s in SC] + [("All four (paper)", YFCC4)]
    for gi, (name, scenes) in enumerate(groups):
        s = yfcc_pooled(scenes)
        if gi == len(SC):
            L.append("\\midrule")
        for r in ("0.0", "60.0"):
            n = (s.get(f"all | {r} | eloftr | raw") or {}).get("pairs")
            e = (s.get(f"all | {r} | epihdec | model") or {}).get("dec_roll_err", float("nan"))
            cells = []
            for m in ("sp_lg", "eloftr", "roma"):
                v = [auc(s, f"all | {r} | {m} | {a}") for a in ("raw", "deroll_sift", "deroll_model")]
                o = auc(s, f"all | {r} | {m} | deroll_oracle")
                mk = bold_best(v)
                cells.append(" / ".join(deco(f1(x), "b" if mk.get(j) == "b" else "") for j, x in enumerate(v)) + f" (\\emph{{{f1(o)}}})")
            head = f"\\multirow{{2}}{{*}}{{{name}}}" if r == "0.0" else ""
            L.append(f"{head} & {int(float(r))}$^\\circ$ & {n:,} & {e:.1f} & " + " & ".join(cells) + " \\\\")
    open(os.path.join(OUT, "s7_yfcc.tex"), "w", encoding="utf-8").write("\n".join(L))


def summ(d):
    p = os.path.join(NEW, d, "summary.json")
    if not os.path.exists(p):
        return {}
    return json.loads(open(p, encoding="utf-8").read().replace("NaN", "null"))["summary"]


def ft():
    doms = [("Endoscopy, camera + tissue", "both"), ("Endoscopy, tissue only", "tis"), ("TUM RGB-D", "tum"),
            ("ScanNet-1500", "sn"), ("Bonn", "bonn"), ("StereoMIS", "stmis")]
    cols = [("eloftr", "raw"), ("eloftr", "deroll_model"), ("eloftr_ft", "raw"), ("eloftr_ft", "deroll_model"),
            ("eloftr_rollft", "raw"), ("eloftr_rollft", "deroll_model")]
    L = []
    for name, d in doms:
        s = {**summ(f"evalft_{d}"), **summ(f"evalft_ft_{d}")}
        for r in ("0.0", "60.0"):
            v = [auc(s, f"all | {r} | {m} | {a}") for m, a in cols]
            o = auc(s, f"all | {r} | eloftr | deroll_oracle")
            n = (s.get(f"all | {r} | eloftr | raw") or {}).get("pairs")
            mk = bold_best(v)
            cells = [deco(f1(x), mk.get(j, "")) for j, x in enumerate(v)]
            head = f"\\multirow{{2}}{{*}}{{{name}}}" if r == "0.0" else ""
            L.append(f"{head} & {int(float(r))}$^\\circ$ & {n if n else '---'} & " + " & ".join(cells) + f" & \\emph{{{f1(o)}}} \\\\")
        L.append("\\midrule")
    open(os.path.join(OUT, "s7_ft.tex"), "w", encoding="utf-8").write("\n".join(L[:-1]))


def romav2x():
    d = json.load(open(os.path.join(HERE, "romav2x.json"), encoding="utf-8"))
    names = {"md": "MegaDepth-1500", "sn": "ScanNet-1500", "tum": "TUM RGB-D", "7s": "7-Scenes", "sim": "Endoscopy"}
    rows = [("romav2|raw", "RoMa~v2"), ("romav2|x", "RoMa~v2 + EpiHDec-X"), ("roma|ours", "RoMa + EpiHDec-X"),
            ("roma|oracle", "\\emph{RoMa, exact roll}")]
    rolls = ["0", "30", "60", "90", "135", "180"]
    L = []
    for b, name in names.items():
        v = d[b]
        cols = [[v["per_roll"][r][k] for k, _ in rows] for r in rolls] + [[v["rolled"][k] for k, _ in rows]]
        marks = [bold_best(c, skip=(3,)) for c in cols]
        for i, (k, lab) in enumerate(rows):
            cells = []
            for j, c in enumerate(cols):
                s = f1(c[i])
                cells.append(f"\\emph{{{s}}}" if i == 3 else deco(s, marks[j].get(i, "")))
            head = f"\\multirow{{4}}{{*}}{{{name} ({v['n']})}}" if i == 0 else ""
            L.append(f"{head} & {lab} & " + " & ".join(cells) + " \\\\")
        ci = v["ci_v2x_minus_v2"]
        L.append(f" & \\multicolumn{{8}}{{l}}{{\\scriptsize gain of RoMa~v2 + EpiHDec-X over RoMa~v2 (rolled mean): "
                 f"{v['rolled']['romav2|x'] - v['rolled']['romav2|raw']:+.1f}, 95\\% CI [{ci[0]:.1f}, {ci[1]:.1f}]}} \\\\")
        L.append("\\midrule")
    open(os.path.join(OUT, "s8_romav2x.tex"), "w", encoding="utf-8").write("\n".join(L[:-1]))


if __name__ == "__main__":
    yfcc()
    ft()
    romav2x()
    print(open(os.path.join(OUT, "s7_yfcc.tex"), encoding="utf-8").read())
    print(open(os.path.join(OUT, "s7_ft.tex"), encoding="utf-8").read())
