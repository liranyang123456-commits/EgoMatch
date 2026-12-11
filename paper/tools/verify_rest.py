"""Dump every remaining number the manuscript quotes, straight from the server summaries."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from recs import SNAP, cell, headline, records, summary  # noqa: E402

ROOT = r"G:\Physics-Guided-Specular-Highlight-Removal\EgoMatch_IEEE_TIP"
D = json.loads(open(os.path.join(ROOT, "egomatch_paper_metrics.json"), encoding="utf-8").read().replace("NaN", "null"))
PS = json.load(open(os.path.join(SNAP, "addon_for_tip", "analyses", "final34_paired_stats.json")))["runs"]
OUT = {}

BEN = ["megadepth1500", "scannet1500", "tum", "7scenes", "egodeform", "hpatches"]
MAT = ["sift", "xfeat", "xfeat_star", "sp_lg", "disk_lg", "aliked_lg", "eloftr", "ufm", "roma"]


def hv(c, hp):
    if c is None:
        return None
    if hp:
        return 100.0 * c["correct@3"]
    return c["auc_poselib"]["auc@5"]


# ---------------------------------------------------------------- main table
print("#### MAIN TABLE (final4 = X, final3 = L): 0deg / 60deg")
main = {}
for b in BEN:
    hp = b == "hpatches"
    s4, s3 = summary(f"final4_{b}"), summary(f"final3_{b}")
    main[b] = {}
    for m in MAT:
        row = {}
        for r in ("0.0", "60.0"):
            row[r] = {
                "raw": hv(s4.get(f"all | {r} | {m} | raw"), hp),
                "sift": hv(s4.get(f"all | {r} | {m} | deroll_sift"), hp),
                "L": hv(s3.get(f"all | {r} | {m} | deroll_model"), hp),
                "X": hv(s4.get(f"all | {r} | {m} | deroll_model"), hp),
                "oracle": hv(s4.get(f"all | {r} | {m} | deroll_oracle"), hp),
                "raw3": hv(s3.get(f"all | {r} | {m} | raw"), hp),
                "n": (s4.get(f"all | {r} | {m} | raw") or {}).get("pairs"),
            }
        main[b][m] = row
    e4, e3 = s4.get("all | 0.0 | epihdec | model"), s3.get("all | 0.0 | epihdec | model")
    e46, e36 = s4.get("all | 60.0 | epihdec | model"), s3.get("all | 60.0 | epihdec | model")
    main[b]["_roll"] = {"L0": e3.get("dec_roll_err"), "X0": e4.get("dec_roll_err"), "L60": e36.get("dec_roll_err"), "X60": e46.get("dec_roll_err"),
                        "X60_epe": e46.get("dec_epe"), "X0_epe": e4.get("dec_epe"), "X60_rot": e46.get("dec_rot_err"), "X0_rot": e4.get("dec_rot_err")}
    print(b, "roll err L0/X0/L60/X60", {k: (round(v, 2) if v is not None else None) for k, v in main[b]["_roll"].items()})
    for m in MAT:
        r0, r6 = main[b][m]["0.0"], main[b][m]["60.0"]
        f = lambda d: " ".join("  -  " if d[k] is None else f"{d[k]:5.2f}" for k in ("raw", "sift", "L", "X", "oracle"))
        mismatch = "" if r0["raw"] == r0["raw3"] else f"  [raw final3 {r0['raw3']}]"
        print(f"  {m:10s} 0: {f(r0)} | 60: {f(r6)} n={r0['n']}{mismatch}")
OUT["main"] = main

# ---------------------------------------------------------------- paired stats quoted
print("\n#### PAIRED STATS (deroll_model vs raw / sift / oracle; pose_err)")
for run in ["final4_megadepth1500", "final4_scannet1500", "final4_tum", "final4_7scenes", "final4_egodeform", "final4_hpatches"]:
    for r in ("0", "60"):
        cells = PS[run]["cells"][r]
        for m in ["sp_lg", "eloftr", "roma", "aliked_lg"]:
            c = cells.get(m)
            if not c:
                continue
            vs = c["vs"]
            key = "pose_err" if "megadepth" in run or "scannet" in run or "tum" in run or "7scenes" in run or "egodeform" in run else "corner_err"
            out = []
            for other in ("raw", "deroll_sift", "deroll_oracle"):
                v = vs.get(other, {}).get(key)
                if v:
                    out.append(f"{other}: {v.get('wins')}/{v.get('losses')}/{v.get('ties')} p={v.get('p_two_sided'):.2g}")
            cs = c.get("common_set", {}).get("mma", {})
            print(f"  {run:22s} {r:>2s} {m:9s} " + " | ".join(out) + (f" | MMA common n={cs.get('n')} " + str({k: round(v, 3) for k, v in cs.get('mean', {}).items()}) if cs else ""))

# ---------------------------------------------------------------- priors (ELoFTR), 60-180 mean, same pairs
print("\n#### ROLL PRIORS (ELoFTR AUC@5, mean over 60/90/135/180)")
prior_dirs = {
    "md": {"a": "md_a", "b": "md_b"}, "sn": {"a": "sn_a", "b": "sn_b"}, "tum": {"a": "tum", "b": "tum"},
    "sim": {"a": "sim", "b": "sim"}, "7s": {"a": "7s", "b": "7s"},
}
c247 = {"md": ("c247x_md_a", "c247x_md_b"), "sn": ("c247x_sn_a", "c247x_sn_b"), "tum": ("c247x_tum_a", "c247x_tum_b"),
        "sim": ("c247x_sim_a", "c247x_sim_b"), "7s": ("c247x_7s", "c247x_7s")}
selm = {"md": ("sel247_md_a", "sel247_md_b"), "sn": ("sel247_sn_a", "sel247_sn_b"), "tum": ("sel247_tum_a", "sel247_tum_b"),
        "sim": ("sel247_sim_a", "sel247_sim_b"), "7s": ("sel247_7s", "sel247_7s")}
srch = {"md": "search_md_r{}", "sn": "search_sn_r{}", "tum": "search_tum_r{}", "7s": "search_7s_r{}", "sim": "search_sim_r{}"}
priors = {}
for b in prior_dirs:
    vals = {}
    for lab, kind in [("GeoCalib", "geocalib"), ("ECC", "ecc"), ("RotaryAnchor", "anchor"), ("EpiHDec-L", "ours")]:
        v = []
        for r in (60.0, 90.0, 135.0, 180.0):
            d = f"db_{kind}_" + (prior_dirs[b]["a"] if r <= 60 else prior_dirs[b]["b"])
            try:
                s = summary(d)
            except FileNotFoundError:
                v.append(None)
                continue
            c = s.get(f"all | {r} | eloftr | deroll_model")
            v.append(None if c is None else c["auc_poselib"]["auc@5"])
        vals[lab] = v
    for lab, arm, dirs in [("Plain", "raw", c247[b]), ("SIFT", "deroll_sift", c247[b]), ("EpiHDec-X", "deroll_model", c247[b]),
                           ("Oracle", "deroll_oracle", c247[b]),
                           ("X+Sel", "deroll_sel_alt" if b == "sim" else "deroll_sel_sift", selm[b])]:
        v = []
        for r in (60.0, 90.0, 135.0, 180.0):
            d = dirs[0] if r <= 60 else dirs[1]
            c = summary(d).get(f"all | {r} | eloftr | {arm}")
            v.append(None if c is None else c["auc_poselib"]["auc@5"])
        vals[lab] = v
    v = []
    for r in (60, 90, 135, 180):
        try:
            s = summary(srch[b].format(r))
            c = s.get(f"{float(r)} | eloftr") or s.get(f"{r} | eloftr") or s.get(f"{r}.0 | eloftr")
            if c is None:
                c = next((vv for kk, vv in s.items() if kk.endswith("| eloftr") and kk.startswith(str(r))), None)
            v.append(None if c is None else c["rule_auc5"])
        except FileNotFoundError:
            v.append(None)
    vals["12-Angle"] = v
    priors[b] = vals
    print(b)
    for lab, v in vals.items():
        ok = [x for x in v if x is not None]
        print(f"   {lab:13s} {' '.join('  -  ' if x is None else f'{x:5.1f}' for x in v)}  mean={np.mean(ok) if len(ok)==4 else float('nan'):.1f}")
OUT["priors"] = priors

# ---------------------------------------------------------------- conditioning interfaces (final3 L and final4 X)
print("\n#### CONDITIONING INTERFACES (AUC@5) SP+LG / ELoFTR")
for tag in ("final3", "final4"):
    print(tag)
    for b, r in [("megadepth1500", "0.0"), ("egodeform", "0.0"), ("megadepth1500", "60.0"), ("tum", "60.0"), ("scannet1500", "0.0"), ("scannet1500", "60.0")]:
        s = summary(f"{tag}_{b}")
        row = []
        for arm in ("raw", "warp_model", "bias_model_iso", "bias_model_nogate", "bias_model", "deroll_model"):
            vv = []
            for m in ("sp_lg", "eloftr"):
                c = s.get(f"all | {r} | {m} | {arm}")
                vv.append("-" if c is None else f"{c['auc_poselib']['auc@5']:.1f}")
            row.append(f"{arm}={'/'.join(vv)}")
        print(f"   {b:14s} {r:5s} " + "  ".join(row))
    # bias on endoscopy 'both' subset
    s = summary(f"{tag}_egodeform")
    for lab in [k for k in s if k.startswith("version=") and "| 0.0 | eloftr | raw" in k]:
        g = lab.split(" | ")[0]
        vv = []
        for arm in ("raw", "bias_model", "deroll_model", "warp_model"):
            for m in ("sp_lg", "eloftr"):
                c = s.get(f"{g} | 0.0 | {m} | {arm}")
                vv.append(f"{m}:{arm}={'-' if c is None else round(c['auc_poselib']['auc@5'], 2)}")
        print("   ", g, " ".join(vv))
    # warp on RoMa ScanNet 0
    s = summary(f"{tag}_scannet1500")
    for arm in ("raw", "warp_model", "deroll_model"):
        c = s.get(f"all | 0.0 | roma | {arm}")
        print("    roma sn0", arm, None if c is None else round(c["auc_poselib"]["auc@5"], 2))

json.dump(OUT, open(os.path.join(os.path.dirname(__file__), "verify_rest.json"), "w"), indent=1, default=float)
