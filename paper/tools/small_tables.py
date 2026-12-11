import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from recs import summary  # noqa: E402

ROOT = r"G:\Physics-Guided-Specular-Highlight-Removal\EgoMatch_IEEE_TIP"
D = json.loads(open(os.path.join(ROOT, "egomatch_paper_metrics.json"), encoding="utf-8").read().replace("NaN", "null"))
R4 = (60.0, 90.0, 135.0, 180.0)


def auc(s, key):
    c = s.get(key)
    return None if c is None else c["auc_poselib"]["auc@5"]


pd = {"md": ("md_a", "md_b"), "sn": ("sn_a", "sn_b"), "tum": ("tum", "tum"), "sim": ("sim", "sim"), "7s": ("7s", "7s")}
c247 = {"md": ("c247x_md_a", "c247x_md_b"), "sn": ("c247x_sn_a", "c247x_sn_b"), "tum": ("c247x_tum_a", "c247x_tum_b"),
        "sim": ("c247x_sim_a", "c247x_sim_b"), "7s": ("c247x_7s", "c247x_7s")}
sel = {"md": ("sel247_md_a", "sel247_md_b"), "sn": ("sel247_sn_a", "sel247_sn_b"), "tum": ("sel247_tum_a", "sel247_tum_b"),
       "sim": ("sel247_sim_a", "sel247_sim_b"), "7s": ("sel247_7s", "sel247_7s")}
srch = {"md": "search_md_r{}", "sn": "search_sn_r{}", "tum": "search_tum_r{}", "sim": "search_sim_r{}", "7s": "search_7s_r{}"}
print("PRIORS (ELoFTR, mean 60/90/135/180)")
for b in ["md", "sn", "tum", "7s", "sim"]:
    row = {}
    for lab, kind in [("GeoCalib", "geocalib"), ("ECC", "ecc"), ("Anchor", "anchor"), ("L", "ours")]:
        v = [auc(summary(f"db_{kind}_" + (pd[b][0] if r <= 60 else pd[b][1])), f"all | {r} | eloftr | deroll_model") for r in R4]
        row[lab] = v
    for lab, arm, dirs in [("Plain", "raw", c247[b]), ("SIFT", "deroll_sift", c247[b]), ("X", "deroll_model", c247[b]),
                           ("Oracle", "deroll_oracle", c247[b]), ("Sel", "deroll_sel_alt" if b == "sim" else "deroll_sel_sift", sel[b])]:
        row[lab] = [auc(summary(dirs[0] if r <= 60 else dirs[1]), f"all | {r} | eloftr | {arm}") for r in R4]
    v = []
    for r in (60, 90, 135, 180):
        try:
            s = summary(srch[b].format(r))
            c = s.get(f"{float(r)} | eloftr")
            v.append(None if c is None else c["rule_auc5"])
        except FileNotFoundError:
            v.append(None)
    row["Search"] = v
    print(b, {k: (round(float(np.mean(x)), 2) if all(y is not None for y in x) else ("partial", [None if y is None else round(y, 1) for y in x])) for k, x in row.items()})

print("\nINTERFACES final3 (L) / final4 (X): sp_lg / eloftr")
for tag in ("final3", "final4"):
    for b, r in [("megadepth1500", "0.0"), ("egodeform", "0.0"), ("megadepth1500", "60.0"), ("tum", "60.0")]:
        s = summary(f"{tag}_{b}")
        out = []
        for arm in ("raw", "warp_model", "bias_model_iso", "bias_model_nogate", "bias_model", "deroll_model"):
            out.append(arm + "=" + "/".join(f"{auc(s, f'all | {r} | {m} | {arm}'):.2f}" for m in ("sp_lg", "eloftr")))
        print(tag, b, r, "  ".join(out))

print("\nABLATION final rows on the 150-pair MegaDepth set")
for name, d_a, d0 in [("L", "db_ours_md_a", "db_ours_md_a"), ("X", "c247x_md_a", "c247x_md_r0")]:
    s = summary(d_a)
    s0 = summary(d0)
    e0 = s0.get("all | 0.0 | epihdec | model") or {}
    print(name, "ELoFTR60", round(auc(s, "all | 60.0 | eloftr | deroll_model"), 2), "rot0", e0.get("dec_rot_err"), "roll0", e0.get("dec_roll_err"))
E = D["decoupler_evals"]
for k in ["abl_base", "abl_cross", "abl_no_vit", "abl_frozen", "abl_vit_s", "abl_vit_l", "abl_rays8", "abl_rays32", "abl_no_roll", "s3x_cross_from_abl"]:
    md = E[k]["megadepth1500"]
    e = md.get("all | 0.0 | epihdec | model") or {}
    print(k, "rot0", e.get("dec_rot_err"), "ELoFTR60", (md.get("all | 60.0 | eloftr | deroll_model") or {}).get("auc5"))
