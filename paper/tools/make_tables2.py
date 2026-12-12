"""Bodies of the priors/interfaces, OOD, trajectory and ablation tables, generated from the server data."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from recs import summary  # noqa: E402

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
TEX = os.path.join(ROOT, "tables")
D = json.loads(open(os.path.join(ROOT, "egomatch_paper_metrics.json"), encoding="utf-8").read().replace("NaN", "null"))
R4 = (60.0, 90.0, 135.0, 180.0)


def f1(v):
    return "---" if v is None else f"{v + 1e-9:.1f}"


def auc(s, key):
    c = s.get(key)
    return None if c is None else c["auc_poselib"]["auc@5"]


def bold_best(vals, higher=True, skip=()):
    xs = [round(v + 1e-9, 1) for i, v in enumerate(vals) if v is not None and i not in skip]
    if not xs:
        return {}
    best = max(xs) if higher else min(xs)
    rest = sorted({x for x in xs if x != best}, reverse=higher)
    second = rest[0] if rest else None
    out = {}
    for i, v in enumerate(vals):
        if v is None or i in skip:
            continue
        r = round(v + 1e-9, 1)
        out[i] = "b" if r == best else ("u" if r == second else "")
    return out


def deco(s, m):
    return f"\\textbf{{{s}}}" if m == "b" else (f"\\underline{{{s}}}" if m == "u" else s)


# ------------------------------------------------------------------ roll priors
def priors():
    pd = {"md": ("md_a", "md_b"), "sn": ("sn_a", "sn_b"), "tum": ("tum", "tum"), "sim": ("sim", "sim")}
    c247 = {"md": ("c247x_md_a", "c247x_md_b"), "sn": ("c247x_sn_a", "c247x_sn_b"), "tum": ("c247x_tum_a", "c247x_tum_b"), "sim": ("c247x_sim_a", "c247x_sim_b")}
    sel = {"md": ("sel247_md_a", "sel247_md_b"), "sn": ("sel247_sn_a", "sel247_sn_b"), "tum": ("sel247_tum_a", "sel247_tum_b"), "sim": ("sel247_sim_a", "sel247_sim_b")}
    rows = [("No prior", "$1\\times$", "plain"), ("GeoCalib~\\cite{veicht2024geocalib}", "1 image", "geocalib"),
            ("ECC~\\cite{evangelidis2008ecc}", "iterative", "ecc"), ("\\texttt{RotaryAnchor}", "0 param.", "anchor"),
            ("SIFT bootstrap", "RANSAC", "sift"), ("EpiHDec-L", "$1\\times$", "L"), ("EpiHDec-X", "$1\\times$", "X"),
            ("EpiHDec-X + Sel", "$\\le2\\times$", "sel"), ("12-angle search", "$12\\times$", "search"),
            ("\\emph{Exact roll (oracle)}", "---", "oracle")]
    vals = {}
    for b in pd:
        for _, _, k in rows:
            if k in ("geocalib", "ecc", "anchor", "L"):
                kind = {"L": "ours"}.get(k, k)
                v = [auc(summary(f"db_{kind}_" + (pd[b][0] if r <= 60 else pd[b][1])), f"all | {r} | eloftr | deroll_model") for r in R4]
            elif k == "search":
                v = []
                for r in (60, 90, 135, 180):
                    try:
                        if b == "sim":
                            p = os.path.join(ROOT, "server_results", "new1212", "tip_search_sim_c247pairs_ps3", "summary.json")
                            c = json.loads(open(p, encoding="utf-8").read().replace("NaN", "null"))["summary"].get(f"{r} | eloftr")
                        else:
                            c = summary(f"search_{b}_r{r}").get(f"{r} | eloftr")
                    except FileNotFoundError:
                        c = None
                    v.append(None if c is None else c["rule_auc5"])
            else:
                arm = {"plain": "raw", "sift": "deroll_sift", "X": "deroll_model", "oracle": "deroll_oracle",
                       "sel": "deroll_sel_alt" if b == "sim" else "deroll_sel_sift"}[k]
                dirs = sel[b] if k == "sel" else c247[b]
                v = [auc(summary(dirs[0] if r <= 60 else dirs[1]), f"all | {r} | eloftr | {arm}") for r in R4]
            vals[(b, k)] = float(np.mean(v)) if all(x is not None for x in v) else None
    lines = []
    marks = {b: bold_best([vals[(b, k)] for _, _, k in rows], skip=(len(rows) - 1,)) for b in pd}
    for i, (name, cost, k) in enumerate(rows):
        cells = []
        for b in pd:
            s = f1(vals[(b, k)])
            if k == "oracle":
                s = f"\\emph{{{s}}}"
            else:
                s = deco(s, marks[b].get(i, ""))
            cells.append(s)
        if k == "oracle":
            lines.append("\\midrule")
        lines.append(f"{name} & {cost} & " + " & ".join(cells) + " \\\\")
    open(os.path.join(TEX, "tab_priors_body.tex"), "w", encoding="utf-8").write("\n".join(lines))
    print("priors", {f"{b}|{k}": (None if v is None else round(v, 2)) for (b, k), v in vals.items()})


def interfaces():
    rows = [("No prior", "---", "raw"), ("RGB ego-warp", "dense", "warp_model"), ("Isotropic bias", "none", "bias_model_iso"),
            ("Anisotropic bias, no gate", "none", "bias_model_nogate"), ("Anisotropic bias + gate", "none", "bias_model"),
            ("De-roll ($\\hat\\theta$)", "similarity", "deroll_model")]
    cols = [("megadepth1500", "0.0"), ("egodeform", "0.0"), ("megadepth1500", "60.0"), ("tum", "60.0")]
    data = {}
    for b, r in cols:
        s = summary(f"final3_{b}")
        for _, _, arm in rows:
            for m in ("sp_lg", "eloftr"):
                data[(b, r, arm, m)] = auc(s, f"all | {r} | {m} | {arm}")
    lines = []
    for i, (name, rs, arm) in enumerate(rows):
        cells = []
        for b, r in cols:
            pair = []
            for m in ("sp_lg", "eloftr"):
                colvals = [data[(b, r, a, m)] for _, _, a in rows]
                mk = bold_best(colvals).get(i, "")
                pair.append(deco(f1(data[(b, r, arm, m)]), "b" if mk == "b" else ""))
            cells.append(" / ".join(pair))
        lines.append(f"{name} & {rs} & " + " & ".join(cells) + " \\\\")
    open(os.path.join(TEX, "tab_interfaces_body.tex"), "w", encoding="utf-8").write("\n".join(lines))


NEW = os.path.join(ROOT, "server_results", "new1212")
YFCC4 = ("buckingham_palace", "notre_dame_front_facade", "reichstag", "sacre_coeur")


def _jl(path):
    last = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line.replace("NaN", "null"))
                last[(float(r["roll"]), r["pair"], r["method"], r["arm"])] = r
    return last


def yfcc_pooled(scenes=YFCC4):
    """summary-format dict pooled over YFCC100M scenes: Pose AUC@5 over the pairs of every listed scene."""
    from recs import pose_auc5
    pe, roll_err = {}, {}
    for sc in scenes:
        for (r, p, m, a), rec in _jl(os.path.join(NEW, f"yfcc_c247_{sc}", "records.jsonl")).items():
            if m == "epihdec":
                if rec.get("dec_roll_err") is not None:
                    roll_err.setdefault(r, []).append(rec["dec_roll_err"])
                continue
            e = rec.get("pose_err_poselib")
            pe.setdefault((r, m, a), []).append(90.0 if e is None else e)
    s = {}
    for (r, m, a), errs in pe.items():
        s[f"all | {r} | {m} | {a}"] = {"auc_poselib": {"auc@5": pose_auc5(errs)}, "pairs": len(errs)}
    for r, v in roll_err.items():
        s[f"all | {r} | epihdec | model"] = {"dec_roll_err": float(np.median(v))}
    return s


# ------------------------------------------------------------------ OOD + motion split
def ood():
    L = []
    # (a) motion split, 60 deg roll
    split = [("Camera only", "final4_egodeform", "version=camera_only"), ("Tissue only, near", "simfull_c247_tis_near", "all"),
             ("Tissue only, wide", "simfull_c247_tis_wide", "all"), ("Camera + tissue, near", "simfull_c247_both_near", "all"),
             ("Camera + tissue, wide", "simfull_c247_both_wide", "all")]
    for name, d, g in split:
        s = summary(d)
        n = (s.get(f"{g} | 60.0 | eloftr | raw") or {}).get("pairs")
        e = s.get(f"{g} | 60.0 | epihdec | model") or {}
        cells = []
        for m in ("sp_lg", "eloftr", "roma"):
            v = [auc(s, f"{g} | 60.0 | {m} | {a}") for a in ("raw", "deroll_sift", "deroll_model")]
            o = auc(s, f"{g} | 60.0 | {m} | deroll_oracle")
            mk = bold_best(v)
            cells.append(" / ".join(deco(f1(x), "b" if mk.get(j) == "b" else "") for j, x in enumerate(v)) + f" (\\emph{{{f1(o)}}})")
        L.append(f"{name} & {n} & {e.get('dec_roll_err', float('nan')):.1f} & " + " & ".join(cells) + " \\\\")
    open(os.path.join(TEX, "tab_split_body.tex"), "w", encoding="utf-8").write("\n".join(L))

    L = []
    suites = [("YFCC100M~\\cite{jin2021imc}", "YFCC4", False), ("KITTI~\\cite{geiger2012kitti}", "kitti_c247", True),
              ("Bonn~\\cite{palazzolo2019bonn}", "bonn_c247", True), ("StereoMIS~\\cite{hayoz2023stereomis}", "stmis_c247", True),
              ("SCARED~\\cite{allan2021scared}", None, False)]
    for name, d, has_sel in suites:
        for r in ("0.0", "60.0"):
            if d is None:
                s = summary("c247_scared0") if r == "0.0" else summary("c247_scaredroll_fp32")
            elif d == "YFCC4":
                s = yfcc_pooled()
            else:
                s = summary(d)
            e = s.get(f"all | {r} | epihdec | model") or {}
            n = (s.get(f"all | {r} | eloftr | raw") or {}).get("pairs")
            cells = []
            for m in ("sp_lg", "eloftr", "roma"):
                arms = ["raw", "deroll_sift", "deroll_model"] + (["deroll_sel_sift"] if has_sel else [])
                v = [auc(s, f"all | {r} | {m} | {a}") for a in arms]
                if not has_sel:
                    v.append(None)
                o = auc(s, f"all | {r} | {m} | deroll_oracle")
                mk = bold_best(v)
                cells.append(" / ".join(deco(f1(x), "b" if mk.get(j) == "b" else "") for j, x in enumerate(v)) + f" (\\emph{{{f1(o)}}})")
            head = f"\\multirow{{2}}{{*}}{{{name}}}" if r == "0.0" else ""
            L.append(f"{head} & {int(float(r))}$^\\circ$ & {n} & {e.get('dec_roll_err', float('nan')):.1f} & " + " & ".join(cells) + " \\\\")
        L.append("\\midrule")
    L = L[:-1]
    open(os.path.join(TEX, "tab_ood_body.tex"), "w", encoding="utf-8").write("\n".join(L))


# ------------------------------------------------------------------ trajectories
def traj():
    tr = D["traj_reports"]

    def get(rep, m, arm, roll):
        for row in tr.get(rep, []):
            if row["method"] == m and row["arm"] == arm and float(row["roll"]) == roll:
                return row
        return None

    seqs = [("\\texttt{fr2/desk}", "freiburg2_desk", "desk", True), ("\\texttt{fr3/walk\\_halfsph.}", "freiburg3_walking_halfsphere", "halfsphere", True),
            ("\\texttt{fr3/walk\\_rpy}", "freiburg3_walking_rpy", "rpy", True), ("\\texttt{fr3/walk\\_xyz}", "freiburg3_walking_xyz", "xyz", True),
            ("\\texttt{fr2/desk\\_person}$^\\dagger$", "freiburg2_desk_with_person", None, False), ("\\texttt{fr1/teddy}$^\\dagger$", "freiburg1_teddy", None, False),
            ("\\texttt{fr2/metal.\\_sphere}$^\\dagger$", "freiburg2_metallic_sphere", None, False)]

    def cell(row):
        if row is None:
            return "---"
        fails = row.get("failures", row.get("failed", 0)) or 0
        s = f"{row['ate_rmse_m']:.3f} / {row['rot_err_per_link_deg']:.2f}"
        return s + (f"$^{{({fails})}}$" if fails else "")
    L = []
    total = 0
    for name, seq, short, main in seqs:
        if main:
            repL = f"report_trajf_{seq}.json"
            repX = f"report_trajx_crossfromabl_{seq}.json"
            raw = get(repX, "eloftr", "raw", 60.0)
            l_ = get(repL, "eloftr", "deroll_model", 60.0)
            x_ = get(repX, "eloftr", "deroll_model", 60.0)
            orc = get(repX, "eloftr", "deroll_oracle", 60.0)
            srch = get(f"report_straj_elo_{short}_r60.json", "eloftr", "search", 60.0)
            up_raw = get(repX, "eloftr", "raw", 0.0)
            up_x = get(repX, "eloftr", "deroll_model", 0.0)
        else:
            rep = f"report_trajn_{seq}.json"
            raw = get(rep, "eloftr", "raw", 60.0)
            l_ = get(rep, "eloftr", "deroll_model", 60.0)
            x_ = None
            orc = get(rep, "eloftr", "deroll_oracle", 60.0)
            srch = None
            up_raw = get(rep, "eloftr", "raw", 0.0)
            up_x = get(rep, "eloftr", "deroll_model", 0.0)
        links = raw["links"]
        total += links
        L.append(f"{name} & {links:,} & {cell(raw)} & {cell(l_)} & {cell(x_)} & \\emph{{{cell(orc)}}} \\\\")
    open(os.path.join(TEX, "tab_traj_body.tex"), "w", encoding="utf-8").write("\n".join(L))
    print("total links", total)


# ------------------------------------------------------------------ ablations
def ablation():
    E = D["decoupler_evals"]
    sweep = D["ablation_roll_sweep.json"]["ckpts"]
    sweep_x = D["ablation_roll_sweep_cross.json"]["ckpts"]
    logs = {"abl_base": 23.67, "abl_cross": 22.42, "abl_no_vit": 9.29, "abl_frozen": 9.49, "abl_vit_s": 12.94, "abl_vit_l": 34.75,
            "abl_rays8": 23.65, "abl_rays32": 23.70, "abl_no_roll": 23.67}
    rows = [("Local read-out (reference)", "abl_base"), ("Cross read-out", "abl_cross"), ("No ViT (CNN only)", "abl_no_vit"),
            ("All ViT blocks frozen", "abl_frozen"), ("DINOv2-S backbone", "abl_vit_s"), ("DINOv2-L backbone", "abl_vit_l"),
            ("8 parallax hypotheses", "abl_rays8"), ("32 parallax hypotheses", "abl_rays32"), ("No roll augmentation", "abl_no_roll")]
    L = []

    def rec(cells, r):
        md = cells.get(f"megadepth1500|{r}", {}).get("within15")
        sn = cells.get(f"scannet1500|{r}", {}).get("within15")
        return f"{round(100 * md):d}/{round(100 * sn):d}"
    for name, k in rows:
        md = E[k]["megadepth1500"]
        rot = (md.get("all | 0.0 | epihdec | model") or {}).get("dec_rot_err")
        a60 = (md.get("all | 60.0 | eloftr | deroll_model") or {}).get("auc5")
        rr = " & ".join(rec(sweep[k], r) for r in (30, 60, 90, 135, 180))
        L.append(f"{name} & {logs[k]:.1f}M & {rot:.2f} & {a60:.1f} & {rr} \\\\")
    L.append("\\midrule")
    sL = summary("db_ours_md_a")
    sX = summary("c247x_md_a")
    l60 = auc(sL, "all | 60.0 | eloftr | deroll_model")
    x60 = auc(sX, "all | 60.0 | eloftr | deroll_model")
    lrot = (sL.get("all | 0.0 | epihdec | model") or {}).get("dec_rot_err")
    xrot = (summary("c247x_md_r0").get("all | 0.0 | epihdec | model") or {}).get("dec_rot_err")
    L.append(f"\\textbf{{EpiHDec-L}} (full schedule) & 23.7M & {lrot:.2f} & {l60:.1f} & " + " & ".join(rec(sweep_x['s3_final'], r) for r in (30, 60, 90, 135, 180)) + " \\\\")
    L.append(f"\\textbf{{EpiHDec-X}} (full schedule) & 22.4M & {xrot:.2f} & {x60:.1f} & " + " & ".join(rec(sweep_x['s3x_cross_from_abl'], r) for r in (30, 60, 90, 135, 180)) + " \\\\")
    open(os.path.join(TEX, "tab_ablation_body.tex"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    priors()
    interfaces()
    ood()
    traj()
    ablation()
    print("ok")
