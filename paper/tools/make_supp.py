"""Tables of the supplementary material, generated from the same data as the paper."""
from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
from recs import SNAP, summary  # noqa: E402

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "supplement", "tables")
os.makedirs(OUT, exist_ok=True)
S = json.load(open(os.path.join(HERE, "sota_final.json")))


def f1(v):
    return "---" if v is None else f"{v + 1e-9:.1f}"


# S1: full plug-in table with EpiHDec-L
MAT = [("sift", "SIFT"), ("xfeat", "XFeat"), ("xfeat_star", "XFeat*"), ("sp_lg", "SP+LG"), ("disk_lg", "DISK+LG"),
       ("aliked_lg", "ALIKED+LG"), ("eloftr", "ELoFTR"), ("ufm", "UFM"), ("roma", "RoMa")]
BEN6 = ["megadepth1500", "scannet1500", "tum", "7scenes", "egodeform", "hpatches"]
lines = []
for m, name in MAT:
    rows = [("raw", "Plain", "final4"), ("deroll_sift", "+ SIFT", "final4"), ("deroll_model", "+ EpiHDec-L", "final3"),
            ("deroll_model", "+ EpiHDec-X", "final4"), ("deroll_oracle", "Oracle", "final4")]
    for i, (arm, an, tag) in enumerate(rows):
        cells = []
        for b in BEN6:
            s = summary(f"{tag}_{b}")
            for r in ("0.0", "60.0"):
                c = s.get(f"all | {r} | {m} | {arm}")
                v = None if c is None else (100 * c["correct@3"] if b == "hpatches" else c["auc_poselib"]["auc@5"])
                cells.append(f1(v))
        head = f"\\multirow{{5}}{{*}}{{{name}}}" if i == 0 else ""
        lines.append(f"{head} & {an} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
open(os.path.join(OUT, "s1_main_full.tex"), "w", encoding="utf-8").write("\n".join(lines[:-1]))

# S2: per-roll SOTA on identical pairs
NAMES = {"sp_lg|raw": "SP+LG", "eloftr|raw": "ELoFTR", "roma|raw": "RoMa", "steerers|raw": "Steerers", "affsteer|raw": "Affine Steerers",
         "loma|raw": "LoMa", "loma_r|raw": "LoMa-R", "romav2|raw": "RoMa v2", "mast3r|raw": "MASt3R", "dune_mast3r|raw": "DUNE-MASt3R",
         "omniglue|raw": "OmniGlue", "dedode|raw": "DeDoDe", "rift|raw": "RIFT", "sp_lg|vggt": "SP+LG + VGGT", "eloftr|vggt": "ELoFTR + VGGT",
         "roma|vggt": "RoMa + VGGT", "sp_lg|ours": "SP+LG + EpiHDec-X", "eloftr|ours": "ELoFTR + EpiHDec-X", "roma|ours": "RoMa + EpiHDec-X",
         "sp_lg|sel": "SP+LG + EpiHDec-X + Sel", "eloftr|sel": "ELoFTR + EpiHDec-X + Sel", "roma|sel": "RoMa + EpiHDec-X + Sel",
         "sp_lg|oracle": "SP+LG + oracle", "eloftr|oracle": "ELoFTR + oracle", "roma|oracle": "RoMa + oracle"}
BN = {"md": "MegaDepth-1500", "sn": "ScanNet-1500", "tum": "TUM RGB-D", "7s": "7-Scenes", "sim": "Endoscopy (EgoDeform)", "hp": "HPatches"}
for b in BN:
    L = []
    for k, nm in NAMES.items():
        v = S["per_roll"][b].get(k)
        if v is None or all(x is None for x in v):
            continue
        a = S["agg"][b].get(k, {})
        L.append(f"{nm} & " + " & ".join(f1(x) for x in v) + f" & {f1(a.get('rolled'))} & {f1(a.get('worst'))} \\\\")
    open(os.path.join(OUT, f"s2_roll_{b}.tex"), "w", encoding="utf-8").write("\n".join(L))

# S3: paired tests of the SOTA comparison
FOREST = json.load(open(os.path.join(HERE, "forest.json")))
BEST = {"md": "loma_r|raw", "sn": "romav2|raw", "tum": "romav2|raw", "7s": "romav2|raw", "sim": "romav2|raw", "hp": "romav2|raw"}
L = []
for b, tests in S["tests"].items():
    for k, v in tests.items():
        a, c = k.split(" vs ")
        lo, hi = v["ci"]
        fk = f"{b}|{a}"
        if c == BEST[b] and fk in FOREST:          # same bootstrap draw as Fig. 3(g) of the paper
            lo, hi = FOREST[fk][1], FOREST[fk][2]
        L.append(f"{BN[b]} & {NAMES[a]} & {NAMES[c]} & {v['diff']:+.1f} & [{lo:+.1f}, {hi:+.1f}] & {v['wins']}/{v['losses']} & "
                 f"{v['p']:.1e} \\\\".replace("e-0", "e-").replace("e+0", "e+"))
open(os.path.join(OUT, "s3_tests.tex"), "w", encoding="utf-8").write("\n".join(L))

# S4: gated de-roll sweep (ELoFTR, SP+LG, RoMa)
txt = open(os.path.join(SNAP, "addon_for_tip", "analyses", "gated_deroll_final4.txt"), encoding="utf-8").read()
L = []
cur = None
names = {"final4_megadepth1500": "MegaDepth-1500", "final4_scannet1500": "ScanNet-1500", "final4_tum": "TUM RGB-D",
         "final4_7scenes": "7-Scenes", "final4_egodeform": "Endoscopy", "final4_hpatches": "HPatches", "c247_scared0": "SCARED"}
for line in txt.splitlines():
    m = re.match(r"=== (\S+)/", line)
    if m:
        cur = names.get(m.group(1), m.group(1))
        continue
    m = re.match(r"(eloftr|sp_lg|roma)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(.*)$", line.strip())
    if m and cur:
        meth, roll, n, med, p90, raw, full, rest = m.groups()
        gates = re.findall(r"([\d.]+)\s*\(\s*(\d+)%\)", rest)
        cells = " & ".join(f"{g[0]} ({g[1]})" for g in gates)
        L.append(f"{cur} & {meth.replace('sp_lg', 'SP+LG').replace('eloftr', 'ELoFTR').replace('roma', 'RoMa')} & {roll}$^\\circ$ & {med} & {raw} & {full} & {cells} \\\\")
open(os.path.join(OUT, "s4_gate.tex"), "w", encoding="utf-8").write("\n".join(L))
print("supplement tables written")
