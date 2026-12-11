"""Data of the paper video (tools/video_render.py): every number is an aggregate of the benchmark records with the
code that fills the paper's tables (run_bench.summarize / aggregate / headline), and the animated streams are matches
of real pairs that are computed here once and cached.

    python tools/video_prep.py --results <results> --runs <runs> --data <datasets> --ckpt <s3 final> --out <video_data>
        [--parts world,strip,ego,md] [--skip-aggregates]

Written into --out:
  data.json              aggregates: alone (no roll), roll (matchers alone under a roll), final (main table arms),
                         extreme, vggt (the foundation model as decoupler), abl (nine training runs), hp (HPatches),
                         scared, dec (the decoupler's own error), traj (four TUM chains)
  world_<bench>_<k>.npz  candidate pairs of the benchmarks, image B rolled 0..180 deg (3 deg), raw and behind our de-roll
  trajstrip.npz          consecutive frames of freiburg2_desk with the matches of every fifth-frame link (roll 60)
  egostream.npz          consecutive frames of the endoscopy simulation with their matches (roll 60)
  md18.npz               MegaDepth pair 18: image B rolled 0..180 deg (1 deg), six matchers raw, three behind our
                         de-roll; the ego flow / residual of the pair; the epipolar-parallax prior at three rolls
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from egomatch.bench import arms as A                                     # noqa: E402
from egomatch.bench import pairs as P                                     # noqa: E402
import run_bench as RB                                                    # noqa: E402  (the paper's aggregates)
import traj_bench as TB                                                   # noqa: E402  (roll_of, umeyama, angle_of)

cv2.setNumThreads(4)

RUN = {"megadepth1500": "md1500"}          # the MegaDepth runs carry the short name (roll_md1500, md1500_raw, fm_vggt_roll_md1500)
FINAL_ARMS = ("raw", "deroll_sift", "deroll_model", "deroll_oracle", "warp_model", "bias_model", "bias_model_iso", "bias_model_nogate")
BENCHES = ["megadepth1500", "scannet1500", "tum", "7scenes", "egodeform", "hpatches"]
SEQS = ("freiburg2_desk", "freiburg3_walking_halfsphere", "freiburg3_walking_rpy", "freiburg3_walking_xyz")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ===================================================================================================
# 1. aggregates
# ===================================================================================================

def run_name(prefix, bench):
    return f"{prefix}_{RUN.get(bench, bench)}"


def records_of(results, run, folder="bench"):
    path = Path(results) / folder / run / "records.jsonl"
    if not path.is_file():
        return []
    out = []
    for line in open(path):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def cells(records):
    """'roll | method | arm' -> aggregate, the whole benchmark (group 'all')."""
    out = {}
    for key, rec in RB.summarize(records).items():
        if key.startswith("all | "):
            out[key[6:]] = rec
    return out


def slim(rec):
    """What the video shows of one aggregate."""
    if not rec or ("auc_poselib" not in rec and "correct@3" not in rec):
        return None
    out = {"pairs": rec["pairs"], "errors": rec.get("errors", 0), "headline": RB.headline(rec), "n": rec.get("n_mean")}
    if "auc_poselib" in rec:
        out["auc10"], out["auc20"] = rec["auc_poselib"]["auc@10"], rec["auc_poselib"]["auc@20"]
    if "mma@3" in rec:
        out["mma3"], out["mma_cov"] = rec["mma@3"], rec["mma_pairs"] / max(rec["pairs"], 1)
    if "correct@3" in rec:
        out["c1"], out["c2"], out["c3"] = rec["correct@1"], rec["correct@2"], rec["correct@3"]
    for k in ("dec_roll_err", "dec_rot_err", "dec_dir_err", "dec_epe", "dec_gate", "dec_ms"):
        if k in rec:
            out[k] = rec[k]
    return out


def merge(*runs):
    out = {}
    for run in runs:
        out.update(run)
    return out


def by_roll_method_arm(cs, arms=None):
    """{roll: {method: {arm: slim}}}; a cell without a usable aggregate is left out."""
    out = {}
    for key, rec in cs.items():
        roll, method, arm = key.split(" | ")
        if arms and arm not in arms:
            continue
        s = slim(rec)
        if s is None or s["pairs"] == 0 or s["errors"] >= s["pairs"]:
            continue
        out.setdefault(float(roll), {}).setdefault(method, {})[arm] = s
    return {str(int(r)) if r == int(r) else str(r): v for r, v in sorted(out.items())}


def per_method(cs, arm="raw", roll=0.0):
    out = {}
    for key, rec in cs.items():
        r, method, a = key.split(" | ")
        if float(r) == roll and a == arm:
            s = slim(rec)
            if s and s["pairs"]:
                out[method] = s
    return out


def plain_fails(rec, failed=10.0):
    """A record of a plain matcher at a roll that says 'this pair is lost': a pose off by more than ``failed``
    degrees, a wrong homography, or almost no match."""
    if rec.get("n_matches", 0) < 20:
        return True
    if "pose_err_poselib" in rec:
        return rec["pose_err_poselib"] > failed
    return rec.get("corner_err", 0.0) > failed


def example_pairs(results, bench, n=1, prefix="final", method="sp_lg", roll=60.0, failed=10.0):
    """Names of ``n`` pairs of a benchmark to show, read from its records: pairs on which the plain ``method`` fails at
    ``roll`` (``plain_fails``), the one whose roll error behind the de-roll is the median of those first, then one per
    scene at a time (HPatches: illumination and viewpoint sequences alternately) -- typical pairs, not the best.
    [] when the records do not say."""
    run_id = "scared_final" if bench == "scared" else f"{prefix}_{bench}"
    want_roll = 0.0 if bench == "scared" else roll
    per = {}
    for r in records_of(results, run_id):
        if float(r["roll"]) != want_roll or r["method"] != method or r["arm"] not in ("raw", "deroll_model"):
            continue
        per.setdefault(r["pair"], {})[r["arm"]] = r
    cands = []
    for name, d in sorted(per.items()):
        a, b = d.get("raw"), d.get("deroll_model")
        if bench == "scared":
            if a and b and plain_fails(a, failed) and b.get("pose_err_poselib", 90.0) < failed:
                cands.append((float(b.get("pose_err_poselib", 5.0)), name))
            continue
        e = b.get("dec_roll_err") if b else None
        if (e is None or not np.isfinite(e)) and b and np.isfinite(b.get("est_roll", np.nan)):
            e = abs(float(b["est_roll"]) - want_roll)         # no pose ground truth (planar scenes): the reading against the roll
        if a and b and e is not None and np.isfinite(e) and plain_fails(a, failed):
            cands.append((float(e), name))
    if not cands:
        return []
    med = float(np.median([c[0] for c in cands]))
    cands.sort(key=lambda c: abs(c[0] - med))
    groups = {}
    for e, name in cands:
        g = name.rsplit("/", 1)[0] if bench != "hpatches" else "hpatches/" + name.split("/")[1][:2]
        groups.setdefault(g, []).append(name)
    order = []
    while len(order) < n and any(groups.values()):
        for g in groups:                                   # insertion order: the scene of the median pair first
            if groups[g] and len(order) < n:
                order.append(groups[g].pop(0))
    log(f"{bench}: {len(order)} pair(s) to show of {len(cands)} where the plain {method} fails at {want_roll:g} deg; median metric ({med:.1f} deg)")
    return order[:n]


def job_name(bench, job):
    """The ``Pair.name`` a job of ``job_list`` loads to."""
    if bench == "hpatches":
        return f"hpatches/{job[3]}/{job[4]}"
    if bench == "tum":
        return f"{job[4]}/{job[5]}-{job[5] + job[3]}"
    if bench == "7scenes":
        return f"{job[4]}/{job[5]}-{job[5] + job[3]}"
    if bench == "egodeform":
        return job[5]
    if bench == "scared":
        return job[4]
    return job[-1]                                                  # MegaDepth, ScanNet


def job_list(bench, root):
    """(jobs, loader) of a benchmark exactly as ``pairs.load_pairs`` builds them (every pair, step 1).  The records of
    the bench runs name their pairs; their 'index' counts the strided run, so pairs are found by name."""
    import glob
    import os.path as osp
    root, size = str(root), tuple(P.BENCHMARKS[bench]["size"])
    if bench == "hpatches":
        return P.hpairs(root, "all", 1), (lambda j: P._load_hpatches(j, size))
    if bench == "tum":
        jobs = []
        for seq_dir in sorted(glob.glob(osp.join(root, "*"))):
            if osp.isdir(osp.join(seq_dir, "rgb")):
                jobs += P.tum_jobs(seq_dir)
        return jobs, (lambda j: P._load_tum(j, size, 5000.0))
    if bench == "egodeform":
        return P.egodeform_jobs(root), (lambda j: P._load_egodeform(j, size))
    if bench == "megadepth1500":
        image_root = osp.join(root, "images", "megadepth_test_1500")
        return P.megadepth1500_jobs(osp.join(root, "index"), image_root, 1), (lambda j: P._load_megadepth1500(j, image_root, size))
    if bench == "scannet1500":
        image_root = osp.join(root, "images", "scannet_test_1500")
        return P.scannet1500_jobs(osp.join(root, "index", "test.npz"), 1), (lambda j: P._load_scannet1500(j, image_root, size))
    if bench == "7scenes":
        return P.seven_scenes_jobs(root), (lambda j: P._load_7scenes(j, size))
    if bench == "scared":
        return P.scared_jobs(root), (lambda j: P._load_scared(j, size))
    raise ValueError(bench)


def _direct_load(bench, root, name):
    """Fallback loader for a named pair whose random stride/gap was sampled with a different per_scene count."""
    import os.path as osp
    size = tuple(P.BENCHMARKS[bench]["size"])
    root = str(root)
    try:
        if bench == "egodeform" and name.startswith("egodeform/"):
            _, scene, version, ab = name.split("/")
            a, b = (int(v) for v in ab.split("-"))
            return P._load_egodeform((root, scene, version, a, b, name,
                                      {"scene": scene, "version": version, "group": P.egodeform_group(scene), "gap": b - a}), size)
        if bench == "tum":
            seq, ab = name.split("/")
            a, b = (int(v) for v in ab.split("-"))
            seq_dir = osp.join(root, seq)
            if osp.isdir(osp.join(seq_dir, "rgb")):
                frames, K = P.tum_frames(seq_dir), P.tum_intrinsics(seq_dir)
                return P._load_tum((frames[a], frames[b], K, b - a, seq, a), size, 5000.0)
        if bench == "7scenes":
            scene, seq, ab = name.split("/")
            a, b = (int(v) for v in ab.split("-"))
            folder = osp.join(root, scene, seq)
            f0, f1 = f"frame-{a:06d}", f"frame-{b:06d}"
            T0, T1 = P._pose7(osp.join(folder, f0 + ".pose.txt")), P._pose7(osp.join(folder, f1 + ".pose.txt"))
            if T0 is not None and T1 is not None:
                return P._load_7scenes(((osp.join(folder, f0 + ".color.png"), osp.join(folder, f0 + ".depth.png"), T0),
                                        (osp.join(folder, f1 + ".color.png"), osp.join(folder, f1 + ".depth.png"), T1),
                                        P.SEVEN_SCENES_K, b - a, f"{scene}/{seq}", a, {"scene": scene, "seq": f"{scene}/{seq}", "stride": b - a}), size)
    except Exception as e:  # noqa: BLE001
        log(f"{bench}: direct load of {name} failed ({e!r})")
    return None


def load_named(bench, root, names):
    """The pairs called ``names`` of a benchmark, in that order."""
    if bench in ("7scenes", "egodeform") and names:
        direct = [p for p in (_direct_load(bench, root, n) for n in names) if p is not None]
        if len(direct) == len(names):
            return direct
    jobs, load = job_list(bench, root)
    by_name = {job_name(bench, j): j for j in jobs}
    out, missing = [], []
    for n in names:
        if n in by_name:
            out.append(load(by_name[n]))
        else:
            pr = _direct_load(bench, root, n)
            if pr is not None:
                out.append(pr)
            else:
                missing.append(n)
    if missing:
        log(f"{bench}: not in the pair list: {missing[:5]}")
    return out


def dec_errors(records, roll=None, arm="model"):
    """The decoupler's own per-pair numbers (its records of the 'model' arm)."""
    roll_err, rot_err, ms, gate, dir_err, epe = [], [], [], [], [], []
    for r in records:
        if "dec_roll_err" not in r or (roll is not None and float(r["roll"]) != roll):
            continue
        if arm is not None and r["arm"] != arm:
            continue
        for dst, key in ((roll_err, "dec_roll_err"), (rot_err, "dec_rot_err"), (ms, "dec_ms"), (gate, "dec_gate"), (dir_err, "dec_dir_err"), (epe, "dec_epe")):
            v = r.get(key)
            if v is not None and np.isfinite(v):
                dst.append(float(v))
    q = lambda v: [float(x) for x in np.percentile(v, [5, 25, 50, 75, 95])] if v else None   # noqa: E731
    return {"n": len(roll_err), "roll_p": q(roll_err), "rot_p": q(rot_err), "dir_p": q(dir_err), "epe_p": q(epe),
            "dir_mean": float(np.mean(dir_err)) if dir_err else None, "epe_mean": float(np.mean(epe)) if epe else None,
            "within15": float(np.mean(np.asarray(roll_err) <= 15.0)) if roll_err else None,
            "roll_sorted": [float(x) for x in np.sort(roll_err)[:: max(1, len(roll_err) // 400)]],
            "ms_median": float(np.median(ms)) if ms else None, "ms_mean": float(np.mean(ms)) if ms else None,
            "gate_mean": float(np.mean(gate)) if gate else None}


def aggregate_all(results, runs_dir):
    R = Path(results)
    D = {"generated": time.strftime("%Y-%m-%d %H:%M:%S")}

    # -- matchers alone, no roll -----------------------------------------------------------------------
    alone = {}
    for b in BENCHES:
        alone[b] = per_method(merge(cells(records_of(R, run_name("", b).lstrip("_") + "_raw")),
                                    cells(records_of(R, b + "_ext")),
                                    cells(records_of(R, run_name("", b).lstrip("_") + "_ext"))),
                              "raw", 0.0)
    D["alone"] = alone
    log("alone:", {b: len(v) for b, v in alone.items()})

    # -- roll stress of the matchers alone ---------------------------------------------------------------
    roll = {}
    for b in BENCHES:
        roll[b] = by_roll_method_arm(cells(records_of(R, run_name("roll", b))), ("raw", "deroll_sift", "deroll_oracle", "deroll_n5", "deroll_n15"))
    D["roll"] = roll
    log("roll:", {b: {r: len(v) for r, v in d.items()} for b, d in roll.items()})

    # -- the main table arms (the final model) -------------------------------------------------------------
    final = {}
    for b in BENCHES:
        final[b] = by_roll_method_arm(cells(records_of(R, f"final_{b}")), FINAL_ARMS)
    D["final"] = final
    log("final:", {b: {r: len(v) for r, v in d.items()} for b, d in final.items()})

    # -- extreme rolls ------------------------------------------------------------------------------------
    extreme = {}
    for b in ("megadepth1500", "tum", "scannet1500", "egodeform"):
        extreme[b] = by_roll_method_arm(cells(records_of(R, f"extreme_{b}")), ("raw", "deroll_model", "deroll_oracle"))
    D["extreme"] = extreme

    # -- a geometry foundation model (VGGT) as the decoupler -----------------------------------------------
    vggt = {}
    for b in ("megadepth1500", "scannet1500", "tum", "7scenes", "egodeform"):
        recs = records_of(R, run_name("fm_vggt_roll", b))
        own = [x for x in recs if x["method"] == "vggt_prior"]
        vggt[b] = by_roll_method_arm(cells(recs), ("deroll_model", "warp_model", "bias_model"))
        vggt[b]["_dec"] = {str(int(float(x["roll"]))): dec_errors(own, roll=float(x["roll"])) for x in own}
    D["vggt"] = vggt
    for b in ("megadepth1500", "tum", "scannet1500", "egodeform"):         # VGGT on the pairs of the extreme-roll runs, for a like-for-like chart
        want = {}
        for x in records_of(R, f"extreme_{b}"):
            if x.get("arm") == "raw":
                want.setdefault(float(x["roll"]), set()).add(x["pair"])
        groups = {}
        for x in records_of(R, run_name("fm_vggt_roll", b)):
            if x.get("pair") in want.get(float(x.get("roll", "nan")), ()):
                groups.setdefault((x["roll"], x["method"], x["arm"]), []).append(x)
        agg = {}
        for (r_, m_, a_), v_ in groups.items():
            if m_ != "vggt_prior":
                try:
                    agg[f"{r_} | {m_} | {a_}"] = RB.aggregate(v_)
                except Exception as e:  # noqa: BLE001
                    log(f"VGGT subset {b} {r_} {m_} {a_}: {e!r}")
        vggt[b]["_sub"] = by_roll_method_arm(agg, ("deroll_model", "warp_model", "bias_model"))
        vggt[b]["_sub_dec"] = {str(int(float(r_))): dec_errors(v_, roll=float(r_)) for (r_, m_, a_), v_ in groups.items() if m_ == "vggt_prior"}
        log(f"VGGT on the extreme pairs, {b}:", {r_: {m_: {a_: c["pairs"] for a_, c in d.items()} for m_, d in v.items()} for r_, v in vggt[b]["_sub"].items()})

    # -- the decoupler's own error per benchmark ------------------------------------------------------------
    dec = {}
    for b in BENCHES:
        recs = [x for x in records_of(R, f"final_{b}") if x["method"] == "epihdec"]
        dec[b] = {str(int(float(x["roll"]))): dec_errors(recs, roll=float(x["roll"])) for x in recs}
    for b in ("megadepth1500", "tum", "scannet1500", "egodeform"):
        recs = [x for x in records_of(R, f"extreme_{b}") if x["method"] == "epihdec"]
        for x in recs:
            dec[b][str(int(float(x["roll"])))] = dec_errors(recs, roll=float(x["roll"]))
    D["dec"] = dec
    log("dec roll medians:", {b: {r: (d["roll_p"] or [None] * 5)[2] for r, d in v.items()} for b, v in dec.items()})

    # -- HPatches (the final model), real laparoscopy, the full endoscopy benchmark -----------------------------
    D["hp"] = by_roll_method_arm(cells(records_of(R, "final_hpatches")), ("raw", "deroll_model", "deroll_oracle", "warp_model", "deroll_sift"))
    scared_recs = records_of(R, "scared_final")
    D["scared"] = by_roll_method_arm(cells(scared_recs), ("raw", "deroll_sift", "deroll_model", "deroll_oracle", "warp_model", "warp_gt"))
    D["egodeform_full"] = by_roll_method_arm(cells(records_of(R, "egodeform_final")),
                                             ("raw", "deroll_sift", "deroll_model", "deroll_oracle", "warp_model", "warp_gt"))

    # -- SCARED by rotation bin ---------------------------------------------------------------------------
    bins = {}
    for r in scared_recs:
        if r["method"] == "epihdec":
            continue
        for g in r.get("groups", []):
            if g.startswith("rot_bin="):
                bins.setdefault((g[8:], r["method"], r["arm"]), []).append(r)
    D["scared_bins"] = {}
    for (b, m, a), recs in bins.items():
        s = slim(RB.aggregate(recs))
        if s:
            D["scared_bins"].setdefault(b, {}).setdefault(m, {})[a] = s

    # -- the nine ablation runs ----------------------------------------------------------------------------
    abl = {}
    for run in ("abl_base", "abl_vit_s", "abl_no_vit", "abl_frozen", "abl_rays8", "abl_rays32", "abl_no_roll", "abl_vit_l", "abl_cross"):
        entry = {"run": run}
        stdout = Path(runs_dir) / run / "train.stdout.log"
        if stdout.is_file():
            last = None
            for line in open(stdout, errors="replace"):
                m = re.match(r"VALIDATION step (\d+): (.*)", line)
                if m:
                    vals = {}
                    for part in m.group(2).split(" | "):
                        k, _, v = part.partition(" ")
                        try:
                            vals[k] = float(v)
                        except ValueError:
                            pass
                    last = {"step": int(m.group(1)), **vals}
            entry["val"] = last
        for b in BENCHES:
            recs = records_of(R, f"{run}/{b}", "decoupler")
            if recs:
                entry[b] = by_roll_method_arm(cells(recs), ("raw", "deroll_model", "warp_model", "bias_model"))
        abl[run] = entry
    D["abl"] = abl
    log("abl:", {k: (v.get("val") or {}).get("step") for k, v in abl.items()})
    # VGGT's forward pass per pair, as its roll exports timed it (results/external/<run>_vggt*.jsonl: the model on the
    # pair with its track query, autocast bf16, the GPU synchronized before and after); the median over the pairs
    # without a roll.  The bench records of the fm_vggt_* runs hold a file read instead, not the model.
    speed = {}
    for f in sorted((R / "external").rglob("*vggt*.jsonl")):
        bench = next((b for b, tag in (("megadepth1500", "md1500"), ("scannet1500", "scannet1500"), ("7scenes", "7scenes"), ("egodeform", "egodeform"), ("tum", "tum"))
                      if tag in f.name), None)
        if bench is None:
            continue
        ms = []
        for line in open(f, errors="replace"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in r and r.get("ms") and float(r.get("roll", 0.0)) == 0.0:
                ms.append(float(r["ms"]))
        if len(ms) >= 20:
            speed[bench] = float(np.median(ms))
    D["speed"] = {"vggt_ms": speed}
    log("VGGT forward pass, median ms without a roll:", speed)
    return D


def traj_all(results, data):
    """Chains of the four held-out TUM sequences (the arithmetic of tools/traj_bench.py) with what an animation needs:
    the camera centres along the chain (ground truth, and the estimate aligned to it), the running mean of the
    per-link rotation error and the frame index of every node."""
    R = Path(results)
    out = {}
    for seq in SEQS:
        recs = records_of(R, f"trajf_{seq}")
        seq_dir = next(iter(sorted(Path(data).glob("tum_rgbd/*" + seq))), None)
        if not recs or seq_dir is None:
            continue
        links = {}
        for r in recs:
            if r["method"] == "epihdec":
                continue
            s, ij = r["pair"].rsplit("/", 1)
            i, j = (int(v) for v in ij.split("-"))
            links.setdefault((float(r["roll"]), r["method"], r["arm"]), {}).setdefault(s, {})[i] = (
                j, (np.asarray(r["est_R"], float), np.asarray(r["est_t"], float).reshape(3)) if "est_R" in r else (None, None))
        T = [f[2] for f in P.tum_frames(str(seq_dir))]
        K = P.tum_intrinsics(str(seq_dir))
        out[seq] = {"frames": len(T), "chains": {}, "folder": seq_dir.name}
        for (roll, method, arm), per_seq in sorted(links.items()):
            cell = per_seq.get(seq) or next(iter(per_seq.values()))
            back = TB.roll_of(roll, K) if roll % 360 else np.eye(4)
            order = sorted(cell)
            gt0 = T[order[0]]
            C, node = np.eye(4), order[0]
            est, gt, rot_errs, fails, nodes, n_err = [np.zeros(3)], [np.zeros(3)], [], 0, [order[0]], [0]
            for i in order:
                j, (R_, t_) = cell[i]
                if i < node:
                    continue
                step = np.eye(4)
                if R_ is None:
                    fails += 1
                else:
                    step[:3, :3], step[:3, 3] = R_, t_
                    step = np.linalg.inv(back) @ step
                    if j < len(T):
                        rot_errs.append(TB.angle_of((np.linalg.inv(T[i]) @ T[j])[:3, :3] @ step[:3, :3].T))
                C = C @ np.linalg.inv(step)
                node = j
                est.append(C[:3, 3].copy())
                gt.append((gt0 @ np.linalg.inv(T[node]))[:3, 3].copy() if node < len(T) else est[-1])
                nodes.append(node)
                n_err.append(len(rot_errs))
            E, G = np.asarray(est), np.asarray(gt)
            s, R_, t_ = TB.umeyama(E, G)
            aligned = (s * (R_ @ E.T)).T + t_
            ate = float(np.sqrt(((aligned - G) ** 2).sum(1).mean()))
            take = np.arange(len(E)) if len(E) <= 2000 else np.unique(np.linspace(0, len(E) - 1, 2000).round().astype(int))   # whole chains: they are short
            cum = np.cumsum(rot_errs) / np.arange(1, len(rot_errs) + 1)
            out[seq]["chains"][f"{int(roll)}|{method}|{arm}"] = {
                "links": len(order), "failures": fails, "ate": ate, "scale": float(s),
                "rot_per_link": float(np.mean(rot_errs)) if rot_errs else None,
                "node": [int(v) for v in np.asarray(nodes)[take]],
                "gt": [[round(float(c), 5) for c in v] for v in G[take]],
                "est": [[round(float(c), 5) for c in v] for v in aligned[take]],
                "err": [round(float(cum[min(e, len(cum) - 1)]), 3) for e in np.asarray(n_err)[take]] if rot_errs else [],
                "gt_extent": [float(v) for v in (G.max(0) - G.min(0))],
            }
    return out


# ===================================================================================================
# 2. match caches
# ===================================================================================================

def correctness(k0, k1, gt, tol=3.0):
    """Per match: 0 within tol of the true correspondence, 1 not, 2 no trustworthy correspondence at the source."""
    if gt is None or len(k0) == 0:
        return np.full(len(k0), 2, np.uint8)
    uv1, reliable = gt
    k0 = np.asarray(k0, np.float64)
    h, w = reliable.shape
    x = np.clip(np.rint(k0[:, 0]), 0, w - 1).astype(int)
    y = np.clip(np.rint(k0[:, 1]), 0, h - 1).astype(int)
    inside = reliable[y, x] & (k0[:, 0] >= 0) & (k0[:, 0] < w) & (k0[:, 1] >= 0) & (k0[:, 1] < h)
    err = np.linalg.norm(np.asarray(k1, np.float64) - uv1[y, x], axis=1)
    code = np.where(err <= tol, 0, 1).astype(np.uint8)
    code[~inside] = 2
    return code


def match_arm(suite, m, a, rolled, est):
    """(k0, k1, pair, theta) of one arm: the raw arm in the pixels of the rolled pair; 'ours' de-rolls image B by the
    roll the decoupler estimates and matches in the pixels of the un-rolled image (as tools/run_bench.py does)."""
    if a == "raw":
        k0, k1 = suite.match(m, rolled.image0, rolled.image1)
        return k0, k1, rolled, np.nan
    unrolled, back, valid = A.deroll_pair(rolled, float(est["roll"]))
    k0, k1 = suite.match(m, unrolled.image0, unrolled.image1)
    keep = A.valid_at(valid, k1)
    return k0[keep], k1[keep], unrolled, float(est["roll"])


def record(store, key, k0, k1, pair, theta):
    gt = RB.dense_gt(pair)
    numbers = RB.evaluate(pair, k0, k1, gt, ("poselib",))
    p = np.concatenate([k0, k1], 1) if len(k0) else np.zeros((0, 4), np.float32)
    mma = numbers.get("mma@3", float("nan"))
    st = store.setdefault(key, {"pts": [], "code": [], "off": [0], "meta": []})
    st["pts"].append(p.astype(np.float32))
    st["code"].append(correctness(k0, k1, gt))
    st["off"].append(st["off"][-1] + len(p))
    st["meta"].append([len(p), numbers.get("inliers_poselib", 0), numbers.get("pose_err_poselib", 90.0),
                       -1.0 if not np.isfinite(mma) else mma, theta, numbers.get("n_eval", 0)])


def link_stream(pairs, methods, suite, runner, roll, out, name, out_dir, log_every=20, ours_all=True):
    """Matches of consecutive pairs (a stream of frames) at one camera roll; ``out`` already holds the frames."""
    store = {}
    for k, pr in enumerate(pairs):
        rolled = A.roll_pair(pr, float(roll))
        est = runner.run(rolled, float(roll))
        for m in methods:
            for a in ("raw", "ours"):
                if a == "ours" and m not in ours_all:
                    continue
                record(store, (m, a), *match_arm(suite, m, a, rolled, est))
        if k % log_every == 0:
            log(f"  {name} link {k + 1}/{len(pairs)}")
    flush(store, out)
    savez(out_dir, name, **out)


def sweep_cache(pair, rolls, methods, arms, suite, runner, tag, log_every=30, every=None):
    """Matches of one pair over a roll sweep.  ``meta`` columns: matches, inliers, pose error, MMA@3, estimated roll,
    matches with a trustworthy correspondence."""
    store = {(m, a): {"pts": [], "code": [], "off": [0], "meta": []} for m in methods for a in arms}
    t0 = time.time()
    for n, roll in enumerate(rolls):
        rolled = A.roll_pair(pair, float(roll))
        est = runner.run(rolled, float(roll)) if runner is not None else None
        for (m, a), st in store.items():
            k = (every or {}).get(m, 1)
            if n % k and st["pts"]:                       # a heavy matcher: its last match stands until the next k-th roll
                st["pts"].append(st["pts"][-1])
                st["code"].append(st["code"][-1])
                st["off"].append(st["off"][-1] + len(st["pts"][-1]))
                st["meta"].append(st["meta"][-1])
                continue
            k0, k1, seen, theta = match_arm(suite, m, a, rolled, est)
            record(store, (m, a), k0, k1, seen, theta)
        if n % log_every == 0:
            log(f"  {tag} roll {roll:g} ({n + 1}/{len(rolls)}, {time.time() - t0:.0f} s)")
    out = {"im0": np.ascontiguousarray(pair.image0), "im1": np.ascontiguousarray(pair.image1),
           "rolls": np.asarray(rolls, np.float32), "name": np.array(pair.name), "size": np.asarray(pair.image0.shape[:2])}
    flush(store, out)
    # the camera term (depth + pose, exact) and what is left of the correspondence field without it
    try:
        gy, gx = np.mgrid[0:pair.image0.shape[0], 0:pair.image0.shape[1]]
        uv1, reliable = RB.dense_gt(pair)
        ego, _ = A.ego_flow(pair)
        res = (uv1 - np.stack([gx, gy], -1)) - ego
        res[~reliable] = 0.0
        out["ego"], out["res"], out["reliable"] = ego.astype(np.float16), res.astype(np.float32), reliable.astype(np.uint8)
    except Exception as e:  # noqa: BLE001
        log(f"  {tag}: no dense ground truth for the flow fields ({e!r})")
    return out


def flush(store, out):
    for (m, a), st in store.items():
        out[f"pts_{m}_{a}"] = np.concatenate(st["pts"], 0) if st["pts"] else np.zeros((0, 4), np.float32)
        out[f"code_{m}_{a}"] = np.concatenate(st["code"], 0) if st["code"] else np.zeros((0,), np.uint8)
        out[f"off_{m}_{a}"] = np.asarray(st["off"], np.int64)
        out[f"meta_{m}_{a}"] = np.asarray(st["meta"], np.float32)


def savez(out_dir, fname, **arrays):
    path = Path(out_dir) / fname
    np.savez_compressed(path, **arrays)
    log(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


def new_suite(methods, **kw):
    from egomatch.bench.matchers import Matchers
    return Matchers(methods, device="cuda", **kw)


class _PosixToWindows:                                                # checkpoints saved on Linux hold PosixPath objects
    """pickle_module shim for torch.load on Windows: pathlib.PosixPath is unpickled as WindowsPath."""

    def __init__(self):
        import pickle
        base = pickle.Unpickler

        class Unpickler(base):
            def find_class(self, module, name):
                if module == "pathlib" and name == "PosixPath":
                    import pathlib
                    return pathlib.WindowsPath
                return super().find_class(module, name)
        self.Unpickler, self.load, self.loads, self.__name__ = Unpickler, pickle.load, pickle.loads, "pickle"


def gpu_caches(args, ckpt, out_dir):
    import torch
    if os.name == "nt":
        original = torch.load
        shim = _PosixToWindows()

        def load(*a, **kw):
            kw.setdefault("pickle_module", shim)
            return original(*a, **kw)
        torch.load = load
    from egomatch.bench.epihdec import EpiHDecRunner
    data = Path(args.data)
    parts = set(args.parts.split(","))
    runner = EpiHDecRunner(ckpt, device="cuda", size=(512, 640), amp=os.environ.get("EGOMATCH_VIDEO_AMP", "bf16"))   # fp32 on the local RTX 2080 Ti

    if "world" in parts:
        # ---- candidate pairs of the other benchmarks: two matchers, raw and behind our de-roll -------------------
        suite = new_suite(args.world_methods.replace(",", " ").split())
        rolls = list(range(0, 181, args.world_step))
        worlds = {
            "scannet1500": dict(root=str(data / "scannet_1500")),
            "tum": dict(root=str(data / "tum_rgbd"), sequences=["freiburg3_walking_halfsphere"], strides=[25], per_stride=10),
            "7scenes": dict(root=str(data / "7scenes")),
            "egodeform": dict(root=str(data / "egodeform_stride16"), per_scene=1),
            "hpatches": dict(root=str(data / "hpatches" / "extracted"), split="v"),
            "scared": dict(root=str(data / "scared")),
        }
        methods = args.world_methods.replace(",", " ").split()
        for b, kw in worlds.items():
            root = kw.pop("root")
            if not Path(root).is_dir():
                log(f"{b}: no data at {root} -- skipped")
                continue
            try:
                pairs = load_named(b, root, example_pairs(args.results, b, args.candidates))      # the typical pairs of the records
                if len(pairs) < args.candidates:
                    pairs += P.load_pairs(b, root, step=1, workers=4, max_pairs=args.candidates, **kw)[: args.candidates - len(pairs)]
            except Exception as e:  # noqa: BLE001
                log(f"{b}: cannot load pairs ({e!r})")
                continue
            for k, pr in enumerate(pairs[: args.candidates]):
                out = sweep_cache(pr, rolls, methods, ["raw", "ours"], suite, runner, f"{b}[{k}]", log_every=30)
                out["size"] = np.asarray(pr.image0.shape[:2])
                out["tag"] = np.array(json.dumps({k2: (v if isinstance(v, (int, float, str)) else str(v)) for k2, v in pr.tag.items()}))
                savez(out_dir, f"world_{b}_{k}.npz", **out)
        del suite
        torch.cuda.empty_cache()

    if "strip" in parts:
        # ---- the film strip: consecutive frames of one TUM sequence, every fifth-frame link, roll 60 --------------
        methods = args.world_methods.replace(",", " ").split()
        suite = new_suite(methods)
        seq_dir = next(iter(sorted((data / "tum_rgbd").glob("*" + args.strip_seq))), None)
        if seq_dir is None:
            log(f"strip: no {args.strip_seq} under the TUM root -- skipped")
        else:
            frames = P.tum_frames(str(seq_dir))
            K = P.tum_intrinsics(str(seq_dir))
            n0, stride, links = args.strip_start, 5, args.strip_links
            pairs = []
            for k in range(links):
                (p0, d0, T0), (p1, d1, T1) = frames[n0 + k * stride], frames[n0 + (k + 1) * stride]
                pairs.append(P.make_pair(P._rgb(p0), P._rgb(p1), (480, 640), K, K, np.linalg.inv(T1) @ T0,
                                         P._depth_png(d0, 5000.0), P._depth_png(d1, 5000.0)))
            out = {"frames": np.stack([pairs[0].image0] + [p.image1 for p in pairs]), "roll": np.asarray(args.strip_roll, np.float32),
                   "seq": np.array(seq_dir.name), "first": np.asarray(n0), "stride": np.asarray(stride)}
            link_stream(pairs, methods, suite, runner, args.strip_roll, out, "trajstrip.npz", out_dir)
        del suite
        torch.cuda.empty_cache()

    if "ego" in parts:
        # ---- a stream of the endoscopy simulation: consecutive frames, roll 60 ------------------------------------
        methods = args.world_methods.replace(",", " ").split()
        suite = new_suite(methods)
        try:
            jobs = P.egodeform_jobs(str(data / "egodeform_stride16"), per_scene=1)
            root, scene, version = jobs[0][0], jobs[0][1], jobs[0][2]
            if not Path(root).is_dir():
                raise FileNotFoundError(root)
            a0, step, n = args.ego_start, 8, 6

            def load(a, b):
                return P._load_egodeform((root, scene, version, a, b, f"egodeform/{scene}/{version}/{a}-{b}", {}), (256, 320))
            pairs = [load(a0 + k * step, a0 + (k + 1) * step) for k in range(n)]
            out = {"frames": np.stack([pairs[0].image0] + [p.image1 for p in pairs]), "roll": np.asarray(60.0, np.float32),
                   "scene": np.array(f"{scene}/{version}"), "first": np.asarray(a0), "step": np.asarray(step)}
            link_stream(pairs, methods, suite, runner, 60.0, out, "egostream.npz", out_dir)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            log("egostream failed:", repr(e))
        del suite
        torch.cuda.empty_cache()

    if "md" in parts:
        # ---- one MegaDepth pair: six matchers raw, three behind our de-roll, every degree ------------------------
        names = [args.pair] if args.pair else example_pairs(args.results, "megadepth1500", 1)
        pairs_md = load_named("megadepth1500", str(data / "megadepth_1500"), names)
        if not pairs_md:
            pairs_md = P.load_pairs("megadepth1500", str(data / "megadepth_1500"), (840, 840), step=1, workers=2, max_pairs=1)
        pair = pairs_md[0]
        log("md pair", pair.name)
        md_methods = args.md_methods.replace(",", " ").split()
        suite = new_suite(md_methods)
        rolls = list(range(0, args.md_max + 1, args.md_step))
        out = sweep_cache(pair, rolls, md_methods, ["raw", "ours"], suite, runner,
                          "md18", every={"roma": max(1, args.roma_every // args.md_step)})
        # the ego flow / residual of the pair and the epipolar-parallax prior of the model at three rolls
        gy, gx = np.mgrid[0:pair.image0.shape[0], 0:pair.image0.shape[1]]
        grid = np.stack([gx, gy], -1).astype(np.float32)
        uv1, reliable = RB.dense_gt(pair)
        ego, _ = A.ego_flow(pair)
        res = (uv1 - grid) - ego
        res[~reliable] = 0.0
        out["ego"], out["res"], out["reliable"] = ego.astype(np.float16), res.astype(np.float16), reliable.astype(np.uint8)
        for roll in (0.0, 90.0, 180.0):
            rolled = A.roll_pair(pair, roll)
            est = runner.run(rolled, roll)
            pr = est["prior"]
            raw_np = lambda t: t.detach().float().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)      # noqa: E731
            if getattr(pr, "Fmat", None) is not None:                  # the model's fundamental matrix, in the pixels of the rolled pair
                fm = raw_np(pr.Fmat)
                out[f"F_{int(roll)}"] = np.asarray(fm[0] if fm.ndim == 3 else fm, np.float64)
            out[f"flow_{int(roll)}"] = np.ascontiguousarray(raw_np(pr.flow)[0].transpose(1, 2, 0)).astype(np.float16)
            out[f"lvp_{int(roll)}"] = np.ascontiguousarray(raw_np(pr.log_var_perp).squeeze()).astype(np.float16)
            out[f"lva_{int(roll)}"] = np.ascontiguousarray(raw_np(pr.log_var_para).squeeze()).astype(np.float16)
            out[f"prior_meta_{int(roll)}"] = np.asarray([est["roll"], est["roll_conf"], est["gate"], est["dec_roll_err"]], np.float32)
        savez(out_dir, "md18.npz", **out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True)
    p.add_argument("--runs", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--parts", default="world,strip,ego,md")
    p.add_argument("--pair", default=None, help="the MegaDepth pair of the fine sweep, by its name; default: the typical pair of the records (example_pairs)")
    p.add_argument("--md-step", type=int, default=1)
    p.add_argument("--md-max", type=int, default=180)
    p.add_argument("--md-methods", default="sp_lg aliked_lg eloftr roma sift xfeat_star")
    p.add_argument("--world-methods", default="sp_lg eloftr")
    p.add_argument("--strip-seq", default="freiburg2_desk")
    p.add_argument("--roma-every", type=int, default=3, help="RoMa, the slow one, is matched every n degrees and held in between")
    p.add_argument("--world-step", type=int, default=3)
    p.add_argument("--candidates", type=int, default=2)
    p.add_argument("--strip-start", type=int, default=1000)
    p.add_argument("--strip-links", type=int, default=60)
    p.add_argument("--strip-roll", type=float, default=60.0)
    p.add_argument("--ego-start", type=int, default=10)
    p.add_argument("--skip-aggregates", action="store_true")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.skip_aggregates:
        t0 = time.time()
        D = aggregate_all(args.results, args.runs)
        (out / "data.json").write_text(json.dumps(D))
        log(f"wrote data.json ({(out / 'data.json').stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f} s)")
        D["traj"] = traj_all(args.results, args.data)             # separate: it needs the TUM ground-truth files
        (out / "data.json").write_text(json.dumps(D))
        log("trajectories:", {s: len(v["chains"]) for s, v in D["traj"].items()})
    if args.parts and args.ckpt:
        gpu_caches(args, args.ckpt, out)


if __name__ == "__main__":
    main()
