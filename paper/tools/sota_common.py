"""Fair SOTA comparison: every method re-scored on the SAME pairs (intersection of all evaluated pair sets)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from recs import boot_ci_diff, cell, headline, per_pair_value, records, sign_test  # noqa: E402

ROLLS = [0.0, 30.0, 60.0, 90.0, 135.0, 180.0]

# bench -> sources: list of (label, [(dir, rolls)], method, arm)
def ours_dirs(b):
    return {
        "md": [("c247x_md_r0", [0.0]), ("c247x_md_a", [30.0, 60.0]), ("c247x_md_b", [90.0, 135.0, 180.0])],
        "sn": [("c247x_sn_r0", [0.0]), ("c247x_sn_a", [30.0, 60.0]), ("c247x_sn_b", [90.0, 135.0, 180.0])],
        "tum": [("c247x_tum_r0", [0.0]), ("c247x_tum_a", [30.0, 60.0]), ("c247x_tum_b", [90.0, 135.0, 180.0])],
        "7s": [("c247x_7s_r0", [0.0]), ("c247x_7s", [30.0, 60.0, 90.0, 135.0, 180.0])],
        "sim": [("c247x_sim_r0", [0.0]), ("c247x_sim_a", [30.0, 60.0]), ("c247x_sim_b", [90.0, 135.0, 180.0])],
        "hp": [("final4_hpatches", [0.0, 60.0]), ("c247x_hp", [30.0, 90.0, 135.0, 180.0])],
    }[b]


def sel_dirs(b):
    return {
        "md": [("sel247_md_a", [0.0, 30.0, 60.0]), ("sel247_md_b", [90.0, 135.0, 180.0])],
        "sn": [("sel247_sn_a", [0.0, 30.0, 60.0]), ("sel247_sn_b", [90.0, 135.0, 180.0])],
        "tum": [("sel247_tum_a", [0.0, 30.0, 60.0]), ("sel247_tum_b", [90.0, 135.0, 180.0])],
        "7s": [("sel247_7s", ROLLS)],
        "sim": [("sel247_sim_a", [0.0, 30.0, 60.0]), ("sel247_sim_b", [90.0, 135.0, 180.0])],
        "hp": [("sel247_hp", ROLLS)],
    }[b]


ROLLDIR = {"md": "roll_md1500", "sn": "roll_scannet1500", "tum": "roll_tum", "7s": "roll_7scenes", "sim": "roll_egodeform",
           "hp": "roll_hpatches"}
VGGTDIR = {"md": "fm_vggt_roll_md1500", "sn": "fm_vggt_roll_scannet1500", "7s": "fm_vggt_roll_7scenes",
           "sim": "fm_vggt_roll_egodeform"}
SOTA = ["omniglue", "dedode", "rift", "steerers", "affsteer", "loma", "loma_r", "mast3r", "dune_mast3r", "romav2"]
BASE = ["sp_lg", "eloftr", "roma"]


def gather(b, roll):
    """{label: {pair: rec}} for one bench/roll"""
    out = {}
    rd = ROLLDIR[b]
    R = records(rd)
    for m in SOTA + BASE:
        c = cell(rd, roll, m, "raw")
        if c:
            out[f"{m}|raw"] = c
    if b == "hp":   # RoMa of HPatches lives in a re-run directory
        c = cell("rs2_roll_hpatches", roll, "roma", "raw")
        if c:
            out["roma|raw"] = c
    if b in VGGTDIR:
        for m in BASE:
            c = cell(VGGTDIR[b], roll, m, "deroll_model")
            if c:
                out[f"{m}|vggt"] = c
    for d, rolls in ours_dirs(b):
        if roll in rolls:
            for m in BASE:
                c = cell(d, roll, m, "deroll_model")
                if not c and b == "hp" and m == "roma":
                    c = cell("rs2_c247x_hp", roll, "roma", "deroll_model")
                if c:
                    out[f"{m}|ours"] = c
                o = cell(d, roll, m, "deroll_oracle")
                if not o and b == "hp" and m == "roma":
                    o = cell("rs2_c247x_hp", roll, "roma", "deroll_oracle")
                if o:
                    out[f"{m}|oracle"] = o
    for d, rolls in sel_dirs(b):
        if roll in rolls:
            arm = "deroll_sel_alt" if b == "sim" else "deroll_sel_sift"
            for m in BASE:
                c = cell(d, roll, m, arm)
                if c:
                    out[f"{m}|sel"] = c
    return out


def main():
    res = {}
    for b in ["md", "sn", "tum", "7s", "sim", "hp"]:
        hp = b == "hp"
        res[b] = {}
        for roll in ROLLS:
            g = gather(b, roll)
            ours_pairs = set(g.get("eloftr|ours", {}))
            row = {"n_ours": len(ours_pairs), "full": {}, "common": {}, "n_full": {}}
            for lab, c in g.items():
                row["full"][lab] = headline(c, list(c), hp)
                row["n_full"][lab] = len(c)
            # common set over everything except sel (sel exists only on its own runs, same pairs as ours)
            keys = [k for k in g if not k.endswith("|sel")]
            common = set.intersection(*[set(g[k]) for k in keys]) if keys else set()
            # if HPatches intersection is tiny, record anyway
            row["n_common"] = len(common)
            for lab in g:
                pairs = [p for p in common if p in g[lab]]
                row["common"][lab] = headline(g[lab], pairs, hp) if pairs else None
            res[b][str(int(roll))] = row
    json.dump(res, open(os.path.join(os.path.dirname(__file__), "sota_common.json"), "w"), indent=1)
    # compact print
    for b in res:
        print("=" * 30, b)
        labs = sorted({l for r in res[b].values() for l in r["common"]})
        print(f"{'label':18s}" + "".join(f"{r:>14s}" for r in res[b]))
        print(f"{'n_common/n_ours':18s}" + "".join(f"{str(res[b][r]['n_common'])+'/'+str(res[b][r]['n_ours']):>14s}" for r in res[b]))
        for l in labs:
            s = ""
            for r in res[b]:
                c = res[b][r]["common"].get(l)
                f = res[b][r]["full"].get(l)
                s += f"{'' if c is None else f'{c:5.1f}'}({'' if f is None else f'{f:4.1f}'}){res[b][r]['n_full'].get(l,0):>3d}".rjust(14)
            print(f"{l:18s}{s}")


if __name__ == "__main__":
    main()
