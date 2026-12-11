"""SOTA summary on identical pair sets + paired statistics.  Writes sota_final.json (consumed by figures/tables)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from recs import cell, headline, per_pair_value, pose_auc5, sign_test, summary  # noqa: E402
from sota_common import BASE, ROLLDIR, SOTA, VGGTDIR, ours_dirs, sel_dirs  # noqa: E402

ROLLS = [0.0, 30.0, 60.0, 90.0, 135.0, 180.0]
ROLLED = [30.0, 60.0, 90.0, 135.0, 180.0]
BENCHES = ["md", "sn", "tum", "7s", "sim", "hp"]
OUT = os.path.dirname(__file__)


def method_cells(b, roll):
    """label -> {pair: rec}; HPatches: ours/oracle/sel from sel247_hp (29 pairs, the set every method shares)."""
    g = {}
    rd = ROLLDIR[b]
    for m in SOTA + BASE:
        c = cell(rd, roll, m, "raw")
        if c:
            g[f"{m}|raw"] = c
    if b == "hp":
        c = cell("rs2_roll_hpatches", roll, "roma", "raw")
        if c:
            g["roma|raw"] = c
    if b in VGGTDIR:
        for m in BASE:
            c = cell(VGGTDIR[b], roll, m, "deroll_model")
            if c:
                g[f"{m}|vggt"] = c
    if b == "hp":
        for m in BASE:
            for arm, lab in (("deroll_model", "ours"), ("deroll_oracle", "oracle"), ("deroll_sel_sift", "sel"), ("deroll_sift", "sift")):
                c = cell("sel247_hp", roll, m, arm)
                if c:
                    g[f"{m}|{lab}"] = c
        return g
    for d, rolls in ours_dirs(b):
        if roll in rolls:
            for m in BASE:
                for arm, lab in (("deroll_model", "ours"), ("deroll_oracle", "oracle"), ("deroll_sift", "sift")):
                    c = cell(d, roll, m, arm)
                    if c:
                        g[f"{m}|{lab}"] = c
    return g


def sel_value(b, roll, m):
    """Sel arm on its own run (same pair set as ours); summary value (records of some runs are newer in the addon)."""
    for d, rolls in sel_dirs(b):
        if roll in rolls:
            arm = "deroll_sel_alt" if b == "sim" else "deroll_sel_sift"
            s = summary(d)
            c = s.get(f"all | {roll} | {m} | {arm}")
            if c:
                if b == "hp":
                    return 100.0 * c["correct@3"], c["pairs"]
                return c["auc_poselib"]["auc@5"], c["pairs"]
    return None, 0


def main():
    res = {"per_roll": {}, "n": {}, "agg": {}, "tests": {}}
    common_pairs = {}
    cells_all = {}
    for b in BENCHES:
        hp = b == "hp"
        res["per_roll"][b] = {}
        cells_all[b] = {}
        # common pair set: same across ALL rolls and ALL non-sel methods
        sets = []
        for roll in ROLLS:
            g = method_cells(b, roll)
            cells_all[b][roll] = g
            for k, c in g.items():
                sets.append(set(c))
        common = set.intersection(*sets)
        common_pairs[b] = sorted(common)
        res["n"][b] = len(common)
        labels = sorted({k for r in ROLLS for k in cells_all[b][r]})
        for lab in labels:
            vals = []
            for roll in ROLLS:
                c = cells_all[b][roll].get(lab)
                vals.append(headline(c, common_pairs[b], hp) if c and all(p in c for p in common_pairs[b]) else None)
            res["per_roll"][b][lab] = vals
        # Sel (own run, same pair population as ours; HPatches from sel247_hp itself)
        for m in ["sp_lg", "eloftr", "roma"]:
            if hp:
                continue
            vals, ns = [], []
            for roll in ROLLS:
                v, n = sel_value(b, roll, m)
                vals.append(v)
                ns.append(n)
            res["per_roll"][b][f"{m}|sel"] = vals
            res.setdefault("sel_n", {}).setdefault(b, {})[m] = ns
    # aggregates
    for b in BENCHES:
        res["agg"][b] = {}
        for lab, vals in res["per_roll"][b].items():
            if any(v is None for v in vals):
                rolled = [v for v, r in zip(vals, ROLLS) if r > 0 and v is not None]
                res["agg"][b][lab] = {"upright": vals[0], "rolled": float(np.mean(rolled)) if len(rolled) == 5 else None,
                                      "worst": None}
                continue
            res["agg"][b][lab] = {"upright": vals[0], "rolled": float(np.mean(vals[1:])), "worst": float(min(vals))}

    # paired tests: rolled-mean difference with pair bootstrap (same pairs over rolls), pooled sign test over pair x roll
    def rolled_mean_from(errs_by_roll, idx, hp):
        out = []
        for arr in errs_by_roll:
            a = arr[idx]
            out.append(100.0 * float(np.mean(a <= 3.0)) if hp else pose_auc5(a))
        return float(np.mean(out))

    comps = {
        "md": [("roma|ours", "loma_r|raw"), ("roma|ours", "romav2|raw"), ("eloftr|ours", "loma_r|raw"), ("eloftr|ours", "affsteer|raw"), ("roma|ours", "roma|vggt")],
        "sn": [("roma|ours", "romav2|raw"), ("roma|ours", "loma_r|raw"), ("roma|ours", "mast3r|raw"), ("eloftr|ours", "eloftr|vggt")],
        "tum": [("roma|ours", "romav2|raw"), ("roma|ours", "loma_r|raw"), ("eloftr|ours", "steerers|raw")],
        "7s": [("roma|ours", "romav2|raw"), ("roma|ours", "mast3r|raw"), ("roma|ours", "loma_r|raw")],
        "sim": [("roma|ours", "romav2|raw"), ("roma|ours", "loma_r|raw"), ("eloftr|ours", "romav2|raw"), ("roma|ours", "roma|vggt")],
        "hp": [("roma|ours", "romav2|raw"), ("roma|sel", "romav2|raw"), ("eloftr|sel", "steerers|raw")],
    }
    rng = np.random.default_rng(0)
    for b, pairs_list in comps.items():
        hp = b == "hp"
        P = common_pairs[b]
        n = len(P)
        res["tests"][b] = {}
        for a, c in pairs_list:
            ea, ec = [], []
            for roll in ROLLED:
                ga = cells_all[b][roll].get(a)
                gc = cells_all[b][roll].get(c)
                if ga is None or gc is None:
                    break
                ea.append(per_pair_value(ga, P, hp))
                ec.append(per_pair_value(gc, P, hp))
            if len(ea) != 5:
                continue
            boots = []
            for _ in range(2000):
                idx = rng.integers(0, n, n)
                boots.append(rolled_mean_from(ea, idx, hp) - rolled_mean_from(ec, idx, hp))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            allidx = np.arange(n)
            diff = rolled_mean_from(ea, allidx, hp) - rolled_mean_from(ec, allidx, hp)
            A = np.concatenate(ea)
            C = np.concatenate(ec)
            if hp:
                A, C = (A > 3.0).astype(float), (C > 3.0).astype(float)
            w, l, p = sign_test(A, C)
            res["tests"][b][f"{a} vs {c}"] = {"diff": diff, "ci": [float(lo), float(hi)], "wins": w, "losses": l, "p": p,
                                              "n_pairs": n, "n_obs": int(A.size)}
    json.dump(res, open(os.path.join(OUT, "sota_final.json"), "w"), indent=1)

    names = ["sp_lg|raw", "eloftr|raw", "roma|raw", "steerers|raw", "affsteer|raw", "loma|raw", "loma_r|raw", "romav2|raw",
             "mast3r|raw", "dune_mast3r|raw", "omniglue|raw", "dedode|raw", "rift|raw", "sp_lg|vggt", "eloftr|vggt", "roma|vggt",
             "sp_lg|ours", "eloftr|ours", "roma|ours", "eloftr|sel", "roma|sel", "eloftr|oracle", "roma|oracle"]
    print("n common:", res["n"])
    print(f"{'method':16s}" + "".join(f"{b:>20s}" for b in BENCHES))
    for lab in names:
        s = ""
        for b in BENCHES:
            a = res["agg"][b].get(lab)
            if a is None:
                s += f"{'-':>20s}"
            else:
                u = "-" if a["upright"] is None else f"{a['upright']:.1f}"
                r = "-" if a["rolled"] is None else f"{a['rolled']:.1f}"
                w = "-" if a["worst"] is None else f"{a['worst']:.1f}"
                s += f"{u+'/'+r+'/'+w:>20s}"
        print(f"{lab:16s}{s}")
    print("\nTESTS")
    for b in res["tests"]:
        for k, v in res["tests"][b].items():
            print(f"{b:4s} {k:28s} diff {v['diff']:+6.2f} CI [{v['ci'][0]:+6.2f},{v['ci'][1]:+6.2f}] W/L {v['wins']}/{v['losses']} p={v['p']:.2e} n={v['n_pairs']}")
    print("sel n:", res.get("sel_n"))


if __name__ == "__main__":
    main()
