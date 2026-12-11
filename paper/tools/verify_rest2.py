from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from recs import summary  # noqa: E402

ROOT = r"G:\Physics-Guided-Specular-Highlight-Removal\EgoMatch_IEEE_TIP"
D = json.loads(open(os.path.join(ROOT, "egomatch_paper_metrics.json"), encoding="utf-8").read().replace("NaN", "null"))


def auc(c):
    return None if c is None else round(c["auc_poselib"]["auc@5"], 2)


print("#### OOD suites")
for name in ["yfcc_c247_buckingham_palace", "kitti_c247", "bonn_c247", "stmis_c247", "stmis_main", "c247_scared0", "c247_scaredroll_fp32"]:
    s = summary(name)
    for r in sorted({k.split(" | ")[1] for k in s if k.startswith("all |")}, key=float):
        e = s.get(f"all | {r} | epihdec | model") or {}
        print(f"{name:28s} roll {r:5s} n={e.get('pairs')} roll_err={e.get('dec_roll_err') and round(e['dec_roll_err'],2)}")
        for m in ["sift", "sp_lg", "eloftr", "roma", "ufm"]:
            row = []
            for arm in ["raw", "deroll_sift", "deroll_model", "deroll_sel_sift", "deroll_sel_alt", "deroll_oracle", "bias_model"]:
                c = s.get(f"all | {r} | {m} | {arm}")
                if c:
                    row.append(f"{arm}={auc(c)}")
            if row:
                print("     ", m, " ".join(row))
        if "scared" in name:
            for g in sorted({k.split(" | ")[0] for k in s if k.startswith("rot_bin")}):
                for m in ["sp_lg", "eloftr"]:
                    row = [f"{arm}={auc(s.get(f'{g} | {r} | {m} | {arm}'))}" for arm in ["raw", "deroll_sift", "bias_model", "deroll_model", "deroll_oracle"] if s.get(f'{g} | {r} | {m} | {arm}')]
                    cnt = (s.get(f"{g} | {r} | {m} | raw") or {}).get("pairs")
                    print("        ", g, m, cnt, " ".join(row))

print("\n#### Endoscopy motion split")
for name in ["simfull_c247_tis_near", "simfull_c247_tis_wide", "simfull_c247_both_near", "simfull_c247_both_wide"]:
    s = summary(name)
    for r in ["0.0", "60.0"]:
        e = s.get(f"all | {r} | epihdec | model") or {}
        out = [f"n={e.get('pairs')} roll_err={e.get('dec_roll_err') and round(e['dec_roll_err'],2)}"]
        for m in ["sp_lg", "eloftr", "roma"]:
            out.append(m + ":" + "/".join(str(auc(s.get(f"all | {r} | {m} | {a}"))) for a in ["raw", "deroll_sift", "deroll_model", "deroll_oracle"]))
            c = s.get(f"all | {r} | {m} | deroll_model")
            c0 = s.get(f"all | {r} | {m} | raw")
            if m == "eloftr":
                out.append(f"mma3 raw={c0 and round(100*c0.get('mma@3',float('nan')),1)} model={c and round(100*c.get('mma@3',float('nan')),1)}")
        print(f"  {name:24s} {r:5s} " + " | ".join(out))
s = summary("final4_egodeform")
for r in ["0.0", "60.0"]:
    e = s.get(f"version=camera_only | {r} | epihdec | model") or {}
    out = [f"n={(s.get(f'version=camera_only | {r} | eloftr | raw') or {}).get('pairs')} roll_err={e.get('dec_roll_err') and round(e['dec_roll_err'],2)}"]
    for m in ["sp_lg", "eloftr", "roma"]:
        out.append(m + ":" + "/".join(str(auc(s.get(f"version=camera_only | {r} | {m} | {a}"))) for a in ["raw", "deroll_sift", "deroll_model", "deroll_oracle"]))
    print(f"  final4 camera_only       {r:5s} " + " | ".join(out))

print("\n#### Natural roll (unaugmented)")
for k in ["natroll247_ours_sn_all", "natroll247_ours_tum_all"]:
    s = D[k]
    e = s.get("all | 0.0 | epihdec | model", {})
    print(k, "n", e.get("n"), "roll", e.get("dec_roll_err") or e.get("roll_err"), {kk: (vv.get("auc5") if isinstance(vv, dict) else vv) for kk, vv in s.items() if "| raw" in kk or "deroll_model" in kk or "deroll_sift" in kk})

print("\n#### Trajectories")
tr = D["traj_reports"]
for k in sorted(tr):
    rows = tr[k]
    if not isinstance(rows, list):
        continue
    for row in rows:
        if row.get("method") in ("eloftr", "sp_lg"):
            print(f"  {k:58s} roll={row.get('roll')} {row.get('method'):7s} {row.get('arm'):14s} links={row.get('links')} fail={row.get('failures', row.get('failed'))} ate={row.get('ate_rmse_m', row.get('ate'))} rot/link={row.get('rot_err_per_link_deg')}")

print("\n#### Ablations")
dv = D["decoupler_evals"]
for k in ["abl_base", "abl_cross", "abl_no_vit", "abl_frozen", "abl_vit_s", "abl_vit_l", "abl_rays8", "abl_rays32", "abl_no_roll"]:
    md = dv.get(k, {}).get("megadepth1500", {})
    c = md.get("all | 60.0 | eloftr | deroll_model") or {}
    e0 = md.get("all | 0.0 | epihdec | model") or {}
    print(f"  {k:12s} md60 eloftr auc5={c.get('auc5')}  keys0={ {kk: vv for kk, vv in e0.items() if kk.startswith('dec_')} }")
for src in ["ablation_roll_sweep.json", "ablation_roll_sweep_cross.json"]:
    ck = D[src]["ckpts"]
    for name, cells in ck.items():
        md = [round(100 * cells.get(f"megadepth1500|{r}", {}).get("within15", float("nan"))) for r in (0, 30, 60, 90, 135, 180)]
        sn = [round(100 * cells.get(f"scannet1500|{r}", {}).get("within15", float("nan"))) if cells.get(f"scannet1500|{r}") else None for r in (0, 30, 60, 90, 135, 180)]
        extra = {kk: vv for kk, vv in cells.get("megadepth1500|180", {}).items() if kk in ("med", "within5", "median", "roll_med")}
        print(f"  {src[:24]:24s} {name:24s} MD {md} SN {sn} {extra}")

print("\n#### Latency")
lat = D["latency_idle_a100_c247.json"]
print(json.dumps(lat["decoupler"], indent=0)[:1500])
print(json.dumps({m: {b: v.get("median_ms") for b, v in d.items()} for m, d in lat["matcher"].items()}))
print(json.dumps(D["latency_search_idle_a100.json"]["search"], indent=0)[:1500])
print("roll", lat.get("roll"), "gpu", lat.get("gpu"), "torch", lat.get("torch"))
print("\n#### anchor")
print(json.dumps(D["anchor_report.json"], indent=0)[:1500])
