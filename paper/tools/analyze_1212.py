"""New server results of 2026-12-12: endoscopy 12-angle search on the c247x pairs, YFCC100M four scenes, fine-tuned ELoFTR."""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from recs import pose_auc5, sign_test  # noqa: E402

NEW = r"G:\Physics-Guided-Specular-Highlight-Removal\EgoMatch_IEEE_TIP\server_results\new1212"
OLD = r"G:\Physics-Guided-Specular-Highlight-Removal\EgoMatch_IEEE_TIP\server_results_20261211\full\results\bench"
OUT = {}


def jl(path):
    last = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line.replace("NaN", "null"))
                last[(float(r["roll"]), r["pair"], r["method"], r.get("arm"))] = r
    return last


def summ(d):
    return json.loads(open(os.path.join(d, "summary.json"), encoding="utf-8").read().replace("NaN", "null"))["summary"]


def auc_of(s, key):
    c = s.get(key)
    return None if c is None else c["auc_poselib"]["auc@5"]


# ------------------------------------------------------------- 12-angle search on the endoscopy pairs of c247x_sim
SEARCH_DIR = os.path.join(NEW, "tip_search_sim_c247pairs_ps3")
if not os.path.exists(os.path.join(SEARCH_DIR, "summary.json")):
    SEARCH_DIR = os.path.join(NEW, "tip_search_sim_c247pairs")
S = jl(os.path.join(SEARCH_DIR, "search.jsonl"))
ssum = summ(SEARCH_DIR)


def rule_err(r):
    order = r["order"]
    best = max(order, key=lambda a: (r["cands"][a].get("inliers", 0) or 0, -order.index(a)))
    return r["cands"][best].get("pose_err", 90.0)


print("== search rule check (full 300 pairs)")
for key, c in ssum.items():
    roll, m = key.split(" | ")
    errs = [rule_err(r) for k, r in S.items() if k[0] == float(roll) and k[2] == m]
    print(f"  {key}: pairs {len(errs)}  rule_auc5 server {c['rule_auc5']:.2f}  recomputed {pose_auc5(errs):.2f}")

ca = jl(os.path.join(OLD, "c247x_sim_a", "records.jsonl"))
cb = jl(os.path.join(OLD, "c247x_sim_b", "records.jsonl"))
search_sub = {}
for m in ("sp_lg", "eloftr"):
    per = {}
    for roll in (60.0, 90.0, 135.0, 180.0):
        src = ca if roll <= 60 else cb
        pairs = sorted({k[1] for k in src if k[0] == roll and k[2] == m and k[3] == "deroll_model"})
        srch = {k[1]: r for k, r in S.items() if k[0] == roll and k[2] == m}
        common = [p for p in pairs if p in srch]
        arms = {a: [src[(roll, p, m, a)].get("pose_err_poselib", 90.0) if src[(roll, p, m, a)].get("pose_err_poselib") is not None else 90.0
                    for p in common] for a in ("raw", "deroll_sift", "deroll_model", "deroll_oracle")}
        se = [rule_err(srch[p]) for p in common]
        per[roll] = {"pairs": len(common), "of": len(pairs), "search": pose_auc5(se),
                     **{a: pose_auc5(v) for a, v in arms.items()},
                     "search_vs_X": sign_test(np.array(se), np.array(arms["deroll_model"]))}
    search_sub[m] = per
    mean = {k: float(np.mean([per[r][k] for r in per])) for k in ("search", "raw", "deroll_sift", "deroll_model", "deroll_oracle")}
    print(f"== endoscopy search on c247x pairs, {m}")
    for r, v in per.items():
        print(f"  roll {r:5.0f}: pairs {v['pairs']}/{v['of']}  search {v['search']:.1f}  raw {v['raw']:.1f}  sift {v['deroll_sift']:.1f}"
              f"  X {v['deroll_model']:.1f}  oracle {v['deroll_oracle']:.1f}  sign(search<X) w/l/p {v['search_vs_X']}")
    print("  mean over 60-180:", {k: round(x, 2) for k, x in mean.items()})
    OUT[f"search_sim_{m}"] = {"per_roll": {str(r): {k: (list(x) if isinstance(x, tuple) else x) for k, x in v.items()} for r, v in per.items()},
                              "mean_60_180": mean}

# ------------------------------------------------------------- YFCC100M
print("== YFCC100M")
scenes = ["buckingham_palace", "notre_dame_front_facade", "reichstag", "sacre_coeur"]
pooled = {}
for sc in scenes:
    d = os.path.join(NEW, f"yfcc_c247_{sc}")
    R = jl(os.path.join(d, "records.jsonl"))
    for roll in (0.0, 60.0):
        row = []
        for m in ("sift", "sp_lg", "disk_lg", "aliked_lg", "eloftr", "roma", "ufm"):
            vals = {}
            for a in ("raw", "deroll_sift", "deroll_model", "deroll_oracle"):
                e = {k[1]: (r.get("pose_err_poselib") if r.get("pose_err_poselib") is not None else 90.0)
                     for k, r in R.items() if k[0] == roll and k[2] == m and k[3] == a}
                if e:
                    vals[a] = e
                    pooled.setdefault((roll, m, a), {}).update({(sc, p): v for p, v in e.items()})
            if vals:
                row.append(f"{m}: " + " / ".join(f"{a[:8]} {pose_auc5(list(v.values())):.1f}({len(v)})" for a, v in vals.items()))
        rerr = [r.get("dec_roll_err") for k, r in R.items() if k[0] == roll and k[2] == "epihdec" and r.get("dec_roll_err") is not None]
        print(f"  {sc} roll {roll:.0f}: roll err median {np.median(rerr) if rerr else float('nan'):.1f} (n {len(rerr)})")
        for x in row:
            print("     ", x)
print("== YFCC pooled (pairs complete in all four arms only)")
for roll in (0.0, 60.0):
    for m in ("sp_lg", "eloftr", "roma"):
        keys = None
        for a in ("raw", "deroll_sift", "deroll_model", "deroll_oracle"):
            ks = set(pooled.get((roll, m, a), {}))
            keys = ks if keys is None else keys & ks
        keys = sorted(keys)
        res = {a: pose_auc5([pooled[(roll, m, a)][k] for k in keys]) for a in ("raw", "deroll_sift", "deroll_model", "deroll_oracle")}
        per_scene_n = {sc: sum(1 for k in keys if k[0] == sc) for sc in scenes}
        print(f"  roll {roll:.0f} {m}: n {len(keys)} {per_scene_n}  " + "  ".join(f"{a} {v:.1f}" for a, v in res.items()))
        OUT[f"yfcc_pooled_{int(roll)}_{m}"] = {"n": len(keys), "per_scene_n": per_scene_n, **res}
        no_sc = [k for k in keys if k[0] != "sacre_coeur"]
        res2 = {a: pose_auc5([pooled[(roll, m, a)][k] for k in no_sc]) for a in ("raw", "deroll_model", "deroll_oracle")}
        print(f"        without sacre_coeur: n {len(no_sc)}  " + "  ".join(f"{a} {v:.1f}" for a, v in res2.items()))
        OUT[f"yfcc_pooled_nosc_{int(roll)}_{m}"] = {"n": len(no_sc), **res2}

# ------------------------------------------------------------- fine-tuned ELoFTR
print("== fine-tuned ELoFTR (AUC@5)")
for dom in ("both", "tis", "tum", "sn", "bonn", "stmis"):
    rows = {}
    for d in (f"evalft_{dom}", f"evalft_ft_{dom}"):
        p = os.path.join(NEW, d)
        if not os.path.exists(os.path.join(p, "summary.json")):
            continue
        s = summ(p)
        for key, c in s.items():
            parts = key.split(" | ")
            if parts[0] != "all" or len(parts) != 4 or "auc_poselib" not in c:
                continue
            _, roll, m, a = parts
            rows[(roll, m, a)] = (c["auc_poselib"]["auc@5"], c.get("n"))
    print(f"  {dom}:")
    for roll in ("0.0", "60.0"):
        line = []
        for m in ("eloftr", "eloftr_ft", "eloftr_rollft"):
            for a in ("raw", "deroll_model", "deroll_oracle"):
                v = rows.get((roll, m, a))
                if v:
                    line.append(f"{m}/{a[:9]} {v[0]:.1f}")
        print(f"    roll {roll}: " + " | ".join(line))
        OUT[f"ft_{dom}_{roll}"] = {f"{m}|{a}": v[0] for (r, m, a), v in rows.items() if r == roll}

json.dump(OUT, open(os.path.join(os.path.dirname(__file__), "new1212.json"), "w"), indent=1, default=float)
