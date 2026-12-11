"""Match caches of the image-first paper video (tools/video/s_show.py): real pairs whose image B is rolled over
0..180 degrees, and real frame streams at a camera roll -- every matcher plain and behind our de-roll.  Nothing here
is drawn; the renderer reads these files.

    python tools/video_streams.py --ckpt <final checkpoint> --out <video data> [--data <datasets root>] [--results <bench>]
        [--only tum,egodeform,hpatches,megadepth1500,scannet1500,7scenes,scared] [--pairs 6] [--roll-step 3]
        [--methods "sp_lg aliked_lg disk_lg eloftr sift"] [--amp fp32|bf16] [--no-streams] [--force]

The pairs a benchmark shows are read from its records (video_prep.example_pairs): pairs where the plain matcher fails
at a 60 degree roll and the roll reading behind the de-roll is the typical one -- not hand-picked, not the best.

Written into --out:
  sw_<bench>_<k>.npz   pair k of a benchmark: im0, im1 (as the benchmark feeds them), rolls; per matcher and arm
                       (raw | ours) pts_<m>_<a> (x0 y0 x1 y1; 'ours' in the pixels of the un-rolled image), code_<m>_<a>
                       (0 within 3 px of the true correspondence, 1 not, 2 no truth there), off_<m>_<a>, meta_<m>_<a>
                       ([matches, inliers, pose error, MMA@3, estimated roll, matches with a truth] per roll); the camera
                       term / residual of the pair (ego, res, reliable) and the model's prior at 0, 90 and 180 degrees
  stm_<name>.npz       a stream of consecutive frames at a roll: frames (F, H, W, 3), roll, first frame, stride, seq;
                       per link the same arrays (off has F entries); for the TUM streams the pose of every link
  stm0_<name>.npz      the same stream without a roll, plain matchers (the reference the viewer compares with)
  chains.json          the trajectory chains of the TUM streams, in the format of data.json's "traj"
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import os.path as osp
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
for r in ("EfficientLoFTR", "accelerated_features", "UFM"):                # local checkouts of the matchers
    if (ROOT.parent / "repos" / r).is_dir():
        sys.path.insert(0, str(ROOT.parent / "repos" / r))
for r in os.environ.get("EGOMATCH_REPOS", "").split(":"):
    if r:
        sys.path.insert(0, r)

from egomatch.bench import arms as A                                     # noqa: E402
from egomatch.bench import metrics as MT                                  # noqa: E402
from egomatch.bench import pairs as P                                      # noqa: E402
import run_bench as RB                                                     # noqa: E402
import traj_bench as TB                                                    # noqa: E402
import video_prep as V                                                     # noqa: E402

log = V.log
BENCHES = ("megadepth1500", "scannet1500", "tum", "7scenes", "egodeform", "hpatches", "scared")
EGO_ROOTS = ("egodeform_stride16", "H:/ego_motion_re3D_data/training_pairs/expanded_v2_stride16")     # the cloud's link, the user's own copy


def find_root(args, bench):
    """The benchmark's folder: under --data, or one of the known places."""
    names = {"egodeform": EGO_ROOTS, "hpatches": ("hpatches/extracted", "hpatches"), "tum": ("tum_rgbd", "tum"),
             "megadepth1500": ("megadepth_1500",), "scannet1500": ("scannet_1500",)}.get(bench, (bench,))
    bases = [args.data] if args.data else []
    bases += ["J:/ego_feature_matching/datasets", "/data/egomatch_work/datasets"]
    for base in bases:
        for n in names:
            if (Path(base) / n).is_dir():
                return Path(base) / n
    return None


def match2(suite, m, a, rolled, est):
    """(k0, k1, seen, theta, k1_rolled): as video_prep.match_arm, plus the second ends carried back into the pixels of
    the rolled image (for the pose, which the benchmark estimates there)."""
    if a == "raw":
        k0, k1 = suite.match(m, rolled.image0, rolled.image1)
        return k0, k1, rolled, np.nan, k1
    unrolled, back, valid = A.deroll_pair(rolled, float(est["roll"]))
    k0, k1 = suite.match(m, unrolled.image0, unrolled.image1)
    keep = A.valid_at(valid, k1)
    k0, k1 = k0[keep], k1[keep]
    k1r = np.asarray(k1, np.float64) @ back[:2, :2].T + back[:2, 2]
    return k0, k1, unrolled, float(est["roll"]), k1r


def new_store(methods, arms):
    return {(m, a): {"pts": [], "code": [], "off": [0], "meta": []} for m in methods for a in arms}


def prior_fields(runner, pair, out):
    """The model's prior of the pair at three rolls: its fundamental matrix (pixels of the rolled pair), ego flow,
    log-variances across / along the ray, and (roll read, roll confidence, gate, roll error)."""
    raw_np = lambda t: t.detach().float().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)   # noqa: E731
    for roll in (0.0, 90.0, 180.0):
        rolled = A.roll_pair(pair, roll)
        est = runner.run(rolled, roll)
        pr = est["prior"]
        if getattr(pr, "Fmat", None) is not None:
            fm = raw_np(pr.Fmat)
            out[f"F_{int(roll)}"] = np.asarray(fm[0] if fm.ndim == 3 else fm, np.float64)
        out[f"flow_{int(roll)}"] = np.ascontiguousarray(raw_np(pr.flow)[0].transpose(1, 2, 0)).astype(np.float16)
        out[f"lvp_{int(roll)}"] = np.ascontiguousarray(raw_np(pr.log_var_perp).squeeze()).astype(np.float16)
        out[f"lva_{int(roll)}"] = np.ascontiguousarray(raw_np(pr.log_var_para).squeeze()).astype(np.float16)
        out[f"prior_meta_{int(roll)}"] = np.asarray([est["roll"], est["roll_conf"], est["gate"], est.get("dec_roll_err", np.nan)], np.float32)


def sweep(pair, rolls, methods, suite, runner, tag, log_every=30, every=None):
    """video_prep.sweep_cache for every matcher, plus the prior fields."""
    store = new_store(methods, ("raw", "ours"))
    t0 = time.time()
    for n, roll in enumerate(rolls):
        rolled = A.roll_pair(pair, float(roll))
        est = runner.run(rolled, float(roll)) if runner is not None else None
        for (m, a), st in store.items():
            k = (every or {}).get(m, 1)
            if n % k and st["pts"]:                           # a heavy matcher: its last match stands until the next k-th roll
                st["pts"].append(st["pts"][-1])
                st["code"].append(st["code"][-1])
                st["off"].append(st["off"][-1] + len(st["pts"][-1]))
                st["meta"].append(st["meta"][-1])
                continue
            k0, k1, seen, theta, _ = match2(suite, m, a, rolled, est)
            V.record(store, (m, a), k0, k1, seen, theta)
        if n % log_every == 0:
            log(f"  {tag} roll {roll:g} ({n + 1}/{len(rolls)}, {time.time() - t0:.0f} s)")
    out = {"im0": np.ascontiguousarray(pair.image0), "im1": np.ascontiguousarray(pair.image1),
           "rolls": np.asarray(rolls, np.float32), "name": np.array(pair.name), "size": np.asarray(pair.image0.shape[:2])}
    V.flush(store, out)
    try:                                                      # the camera term (depth + pose, exact) and what is left of it
        gy, gx = np.mgrid[0:pair.image0.shape[0], 0:pair.image1.shape[1]]
        uv1, reliable = RB.dense_gt(pair)
        ego, _ = A.ego_flow(pair)
        res = (uv1 - np.stack([gx, gy], -1)) - ego
        res[~reliable] = 0.0
        out["ego"], out["res"], out["reliable"] = ego.astype(np.float16), res.astype(np.float32), reliable.astype(np.uint8)
    except Exception as e:  # noqa: BLE001
        log(f"  {tag}: no dense ground truth for the flow fields ({e!r})")
    if runner is not None:
        try:
            prior_fields(runner, pair, out)
        except Exception as e:  # noqa: BLE001
            log(f"  {tag}: no prior fields ({e!r})")
    return out


def plain_pick(pairs, n):
    """Without records (a sequence that is not in the benchmark): the n pairs with the most trustworthy correspondence
    and a mid-sized motion, spread over the list."""
    scored = []
    for i, pr in enumerate(pairs):
        gt = pr.flow_0to1 is not None or pr.depth0 is not None
        try:
            uv1, reliable = RB.dense_gt(pr)
            cov = float(reliable.mean())
            flow = float(np.linalg.norm(uv1 - np.stack(np.meshgrid(np.arange(pr.image1.shape[1]), np.arange(pr.image0.shape[0])), -1), axis=-1)[reliable].mean()) if reliable.any() else 0.0
        except Exception:  # noqa: BLE001
            cov, flow = 0.0, 0.0
        scored.append((cov * (1.0 if gt else 0.0) * min(1.0, flow / 8.0), i))
    scored.sort(reverse=True)
    take = sorted(i for _, i in scored[: min(len(scored), 6 * n): 3])[:n]
    return [pairs[i] for i in sorted(take)]


def chain(T, cell, roll, K):
    """The camera chain of a stream: the arithmetic of tools/traj_bench.py (video_prep.traj_all)."""
    back = TB.roll_of(roll, K) if roll % 360 else np.eye(4)
    order = sorted(cell)
    gt0 = T[order[0]]
    C = np.eye(4)
    est, gt, rot_errs, fails = [np.zeros(3)], [np.zeros(3)], [], 0
    for i in order:
        j, (R_, t_) = cell[i]
        step = np.eye(4)
        if R_ is None:
            fails += 1
        else:
            step[:3, :3], step[:3, 3] = R_, t_
            step = np.linalg.inv(back) @ step
            rot_errs.append(TB.angle_of((np.linalg.inv(T[i]) @ T[j])[:3, :3] @ step[:3, :3].T))
        C = C @ np.linalg.inv(step)
        est.append(C[:3, 3].copy())
        gt.append((gt0 @ np.linalg.inv(T[j]))[:3, 3].copy())
    E, G = np.asarray(est), np.asarray(gt)
    s, R_, t_ = TB.umeyama(E, G)
    aligned = (s * (R_ @ E.T)).T + t_
    cum = np.cumsum(rot_errs) / np.arange(1, len(rot_errs) + 1)
    return {"links": len(order), "failures": fails, "ate": float(np.sqrt(((aligned - G) ** 2).sum(1).mean())), "scale": float(s),
            "rot_per_link": float(np.mean(rot_errs)) if rot_errs else None,
            "gt": [[round(float(c), 5) for c in v] for v in G], "est": [[round(float(c), 5) for c in v] for v in aligned],
            "err": [round(float(cum[min(e, len(cum) - 1)]), 3) for e in np.cumsum([0] + [1] * len(rot_errs))[:len(est)]],
            "gt_extent": [float(v) for v in (G.max(0) - G.min(0))]}


def stream(name, pairs, methods, suite, runner, roll, frames, out_dir, tag, with_poses=False, log_every=20, force_ours=False):
    """Matches of consecutive pairs at one roll; ``frames`` = (F, H, W, 3), F = len(pairs) + 1 (or None when im0s/im1s are passed separately)."""
    arms = ("raw", "ours") if (roll or force_ours) and runner is not None else ("raw",)
    store = new_store(methods, arms)
    R = {k: [] for k in store}
    T = {k: [] for k in store}
    t0 = time.time()
    for i, pr in enumerate(pairs):
        rolled = A.roll_pair(pr, float(roll)) if roll else pr
        est = runner.run(rolled, float(roll)) if "ours" in arms else None
        for (m, a), st in store.items():
            k0, k1, seen, theta, k1r = match2(suite, m, a, rolled, est)
            V.record(store, (m, a), k0, k1, seen, theta)
            if with_poses and rolled.K0 is not None and rolled.T_0to1 is not None:
                r = MT.pose_from_matches(k0, k1r, rolled.K0, rolled.K1, rolled.T_0to1, raw=True)
                R[(m, a)].append(r["est_R"] if "est_R" in r else [[np.nan] * 3] * 3)
                T[(m, a)].append(r["est_t"] if "est_t" in r else [np.nan] * 3)
        if i % log_every == 0:
            log(f"  {tag} link {i + 1}/{len(pairs)} ({time.time() - t0:.0f} s)")
    out = {"roll": np.asarray(float(roll), np.float32)}
    if frames is not None:
        out["frames"] = np.ascontiguousarray(frames)
    V.flush(store, out)
    if with_poses:
        for k in store:
            out[f"R_{k[0]}_{k[1]}"] = np.asarray(R[k], np.float64).reshape(len(pairs), 3, 3)
            out[f"t_{k[0]}_{k[1]}"] = np.asarray(T[k], np.float64).reshape(len(pairs), 3)
    return out


def tum_pairs(seq_dir, start, stride, links):
    """Consecutive-frame pairs of a TUM sequence and the frames themselves."""
    frames, K = P.tum_frames(str(seq_dir)), P.tum_intrinsics(str(seq_dir))
    end = min(start + links * stride, len(frames) - 1)
    pairs, imgs, T = [], [], []
    for k in range(start, end, stride):
        (p0, d0, T0), (p1, d1, T1) = frames[k], frames[k + stride]
        pairs.append(P.make_pair(P._rgb(p0), P._rgb(p1), (480, 640), K, K, np.linalg.inv(T1) @ T0, P._depth_png(d0, 5000.0), P._depth_png(d1, 5000.0)))
        imgs.append(P._rgb(p0))
        T.append(T0)
    imgs.append(P._rgb(frames[end][0]))
    T.append(frames[end][2])
    return pairs, np.ascontiguousarray(np.stack(imgs)), np.stack(T), K, osp.basename(str(seq_dir).rstrip("/\\")), start, stride


def ego_pairs(root, scene, version, start, links):
    """Consecutive stride-16 pairs of one EgoDeform sequence (file s joins frame s with frame s + 1)."""
    files = sorted(glob.glob(osp.join(str(root), scene, version, "*.npz")))
    end = min(start + links, len(files) - 1)
    pairs, imgs = [], []
    for s in range(start, end):
        pr = P._load_egodeform((str(root), scene, version, s, s + 1, f"egodeform/{scene}/{version}/{s}-{s + 1}", {}), (256, 320))
        pairs.append(pr)
        imgs.append(pr.image0)
    if pairs:
        imgs.append(pairs[-1].image1)
    return pairs, np.ascontiguousarray(np.stack(imgs)) if imgs else np.zeros((0, 256, 320, 3), np.uint8), f"{scene}/{version}", start, 1


def hp_pairs(root, seqs):
    """The chain 1 -> 2 -> ... -> 5 of HPatches sequences."""
    pairs, imgs, names = [], [], []
    for seq in seqs:
        folder = osp.join(str(root), "hpatches-sequences-release", seq)
        if not osp.isdir(folder):
            folder = osp.join(str(root), seq)
        if not osp.isdir(folder):
            continue
        first = True
        h_from_1 = [np.eye(3)] + [np.loadtxt(osp.join(folder, f"H_1_{k}")) for k in range(2, 6)]        # HPatches stores H_1_k only (no extension)
        for k in range(1, 5):
            pr = P._load_hpatches((osp.join(folder, f"{k}.ppm"), osp.join(folder, f"{k + 1}.ppm"), np.linalg.inv(h_from_1[k - 1]) @ h_from_1[k], seq, k + 1), (544, 720))
            pairs.append(pr)
            names.append(f"{seq}/{k}")
            if first:
                imgs.append(pr.image0)
                first = False
            imgs.append(pr.image1)
    return pairs, np.ascontiguousarray(np.stack(imgs)) if imgs else np.zeros((0, 544, 720, 3), np.uint8), names


def scared_stream_pairs(root, max_seqs=4):
    """Real laparoscopy target streams from SCARED sequences that undergo natural endoscope rotation (no artificial roll)."""
    jobs = P.scared_jobs(str(root), per_sequence=0, step=1)
    by_seq = {}
    for j in jobs:
        seq = j[5]["seq"]
        by_seq.setdefault(seq, []).append(j)
    # Pick sequences with the largest span of natural rotation
    scored = []
    for seq, js in by_seq.items():
        with open(osp.join(js[0][0], "meta.json")) as f:
            meta = json.load(f)
        rots = [float(meta["targets"][j[1]]["rot_deg"]) for j in js]
        if max(rots, default=0.0) >= 8.0 and len(js) >= 6:
            scored.append((max(rots), seq, js, rots))
    scored.sort(reverse=True)
    pairs, im0s, im1s, gt_rots, labels = [], [], [], [], []
    for _, seq, js, rots in scored[:max_seqs]:
        for j, rot in zip(js, rots):
            pr = P._load_scared(j, tuple(P.BENCHMARKS["scared"]["size"]))
            pairs.append(pr)
            im0s.append(pr.image0)
            im1s.append(pr.image1)
            gt_rots.append(rot)
            labels.append(f"{seq}#{j[1]}")
    if not pairs:
        return [], None, None, None, []
    return pairs, np.ascontiguousarray(np.stack(im0s)), np.ascontiguousarray(np.stack(im1s)), np.asarray(gt_rots, np.float32), labels


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=None, help="the datasets root (default: the local one, or /data/egomatch_work/datasets)")
    ap.add_argument("--results", default="J:/ego_feature_matching/results/cloud_backup_2026-12-09_1328/extracted/results",
                    help="a bench results folder (results/bench/<run>/records.jsonl), for the choice of the pairs")
    ap.add_argument("--only", default=",".join(BENCHES))
    ap.add_argument("--pairs", type=int, default=6, help="pairs per benchmark in the galleries")
    ap.add_argument("--roll-step", type=int, default=3)
    ap.add_argument("--methods", default="sp_lg aliked_lg disk_lg eloftr sift")
    ap.add_argument("--amp", default="fp32" if os.name == "nt" else "bf16")
    ap.add_argument("--no-streams", action="store_true")
    ap.add_argument("--no-gallery", action="store_true")
    ap.add_argument("--force", action="store_true", help="redo caches that exist")
    ap.add_argument("--tum-seq", default=None, help="the TUM sequence folder name of the stream (default: the first one found)")
    ap.add_argument("--tum-start", type=int, default=20)
    ap.add_argument("--tum-stride", type=int, default=5)
    ap.add_argument("--tum-links", type=int, default=110)
    ap.add_argument("--ego-streams", default="camera_04_orbit_smooth_point_to_point/camera_only,core_local_push_optical_4.0mm/both,tissue_respiration/both")
    ap.add_argument("--ego-links", type=int, default=60)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    import torch
    if os.name == "nt":                                       # checkpoints saved on Linux hold PosixPath objects
        original, shim = torch.load, V._PosixToWindows()

        def load(*a, **kw):
            kw.setdefault("pickle_module", shim)
            return original(*a, **kw)
        torch.load = load
    from egomatch.bench.epihdec import EpiHDecRunner
    from egomatch.bench.matchers import Matchers
    cv2.setNumThreads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runner = EpiHDecRunner(args.ckpt, device=device, size=(512, 640), amp=args.amp)
    log(f"model: {args.ckpt} (step {runner.step}), amp {args.amp}, device {device}")
    methods = []
    for m in args.methods.replace(",", " ").split():
        try:
            Matchers([m], device=device, verbose=False)
            methods.append(m)
        except Exception as e:  # noqa: BLE001
            log(f"matcher {m} is not available here ({e!r})")
    suite = Matchers(methods, device=device, verbose=False)
    log("matchers:", methods)
    only = [b for b in args.only.split(",") if b]
    rolls = list(range(0, 181, args.roll_step))
    todo = not args.force

    # ---- galleries: pairs rolled over 0..180 -----------------------------------------------------------
    if not args.no_gallery:
        for bench in BENCHES:
            if bench not in only:
                continue
            root = find_root(args, bench)
            if root is None:
                log(f"{bench}: no data found -- skipped")
                continue
            names = V.example_pairs(args.results, bench, args.pairs)
            try:
                pairs = V.load_named(bench, root, names)
                if len(pairs) < args.pairs:                     # a sequence the benchmark does not list: choose by its ground truth
                    jobs, load = V.job_list(bench, root)
                    pick_from = [load(j) for j in jobs[:: max(1, len(jobs) // 400)]]
                    pairs += [p for p in plain_pick(pick_from, args.pairs - len(pairs)) if p.name not in {q.name for q in pairs}]
            except Exception as e:  # noqa: BLE001
                log(f"{bench}: cannot load its pairs ({e!r})")
                traceback.print_exc()
                continue
            for k, pr in enumerate(pairs[: args.pairs]):
                path = out_dir / f"sw_{bench}_{k}.npz"
                if todo and path.is_file() and path.stat().st_size > 1000:
                    continue
                log(f"== {bench} pair {k}: {pr.name}")
                out = sweep(pr, rolls, methods, suite, runner, f"{bench}[{k}]")
                out["bench"] = np.array(bench)
                V.savez(out_dir, path.name, **out)

    # ---- streams: consecutive frames at a roll ---------------------------------------------------------
    if not args.no_streams:
        chains = {}
        path = out_dir / "chains.json"
        if path.is_file():
            chains = json.loads(path.read_text())
        tum = find_root(args, "tum")
        if tum is not None and "tum" in only:
            all_seqs = sorted(d for d in glob.glob(osp.join(str(tum), "*")) if osp.isdir(osp.join(d, "rgb")))
            want_seqs = [w.strip() for w in (args.tum_seq or "freiburg2_desk,freiburg3_walking_rpy").split(",") if w.strip()]
            chosen = []
            for w in want_seqs:
                hit = [s for s in all_seqs if w in s]
                if hit and hit[0] not in chosen:
                    chosen.append(hit[0])
            if not chosen:
                chosen = all_seqs[:1]
            for seq in chosen:
                t_start = 1000 if "freiburg2_desk" in seq else args.tum_start
                pairs, frames, T, K, sname, start, stride = tum_pairs(seq, t_start, args.tum_stride, args.tum_links)
                log(f"== TUM stream {sname}: {len(pairs)} links from frame {start}, stride {stride}")
                for roll in (60.0, 0.0):
                    name = f"tum_{sname.replace('rgbd_dataset_', '')}"
                    f = out_dir / f"stm{'0' if not roll else ''}_{name}.npz"
                    if todo and f.is_file() and f.stat().st_size > 1000:
                        continue
                    z = stream(name, pairs, methods, suite, runner, roll, frames, out_dir, f"tum[{name}]", with_poses=roll > 0)
                    z.update({"seq": np.array(sname), "first": np.asarray(start), "stride": np.asarray(stride), "Tgt": T, "Kgt": K})
                    if roll > 0:
                        entry = chains.setdefault(name, {"seq": sname, "roll": roll, "frames": int(len(frames)), "chains": {}})
                        for (m, a) in [(m, a) for m in methods for a in ("raw", "ours")]:
                            cell = {}
                            for i in range(len(pairs)):
                                R_, t_ = z[f"R_{m}_{a}"][i], z[f"t_{m}_{a}"][i]
                                cell[i] = (i + 1, (None if np.isnan(R_).any() else R_, t_))     # chain() reads (next frame, (R, t))
                            entry["chains"][f"{int(roll)}|{m}|{a}"] = chain(T, cell, roll, K)
                    V.savez(out_dir, f.name, **z)
        ego = find_root(args, "egodeform")
        if ego is not None and "egodeform" in only:
            for sv in [s for s in args.ego_streams.split(",") if s]:
                scene, _, version = sv.partition("/")
                try:
                    pairs, frames, sname, start, step = ego_pairs(ego, scene, version, 0, args.ego_links)
                except Exception as e:  # noqa: BLE001
                    log(f"EgoDeform stream {sv}: cannot be loaded ({e!r})")
                    continue
                if not pairs:
                    log(f"EgoDeform stream {sv}: no files")
                    continue
                name = f"ego_{scene}__{version}"
                for roll in (60.0, 0.0):
                    f = out_dir / f"stm{'0' if not roll else ''}_{name}.npz"
                    if todo and f.is_file() and f.stat().st_size > 1000:
                        continue
                    log(f"== EgoDeform stream {sname}: {len(pairs)} links")
                    z = stream(name, pairs, methods, suite, runner, roll, frames, out_dir, f"ego[{scene[:18]}/{version}]")
                    z.update({"seq": np.array(sname), "first": np.asarray(start), "stride": np.asarray(step)})
                    V.savez(out_dir, f.name, **z)
        hp = find_root(args, "hpatches")
        if hp is not None and "hpatches" in only:
            names = V.example_pairs(args.results, "hpatches", 10)
            seqs = sorted({n.split("/")[1] for n in names}) or ["v_calder", "i_fog"]
            pairs, frames, names_ = hp_pairs(hp, seqs)
            if pairs:
                for roll in (60.0, 0.0):
                    name = "hpatches"
                    f = out_dir / f"stm{'0' if not roll else ''}_{name}.npz"
                    if todo and f.is_file() and f.stat().st_size > 1000:
                        continue
                    log(f"== HPatches stream: {len(pairs)} links of {len(seqs)} sequences")
                    z = stream(name, pairs, methods, suite, runner, roll, frames, out_dir, "hpatches")
                    z.update({"seq": np.array(" ".join(names_)), "first": np.asarray(0), "stride": np.asarray(1)})
                    V.savez(out_dir, f.name, **z)
        sc = find_root(args, "scared")
        if sc is not None and "scared" in only:
            f = out_dir / "stm_scared.npz"
            if not (todo and f.is_file() and f.stat().st_size > 1000):
                pairs, im0s, im1s, gt_rots, labels = scared_stream_pairs(sc, max_seqs=4)
                if pairs:
                    log(f"== SCARED natural laparoscopy stream: {len(pairs)} target frames across sequences")
                    z = stream("scared", pairs, methods, suite, runner, 0.0, None, out_dir, "scared", force_ours=True)
                    z.update({"im0s": im0s, "im1s": im1s, "gt_rots": gt_rots, "seq": np.array(" ".join(labels)), "first": np.asarray(0), "stride": np.asarray(1)})
                    V.savez(out_dir, f.name, **z)
        if chains:
            path.write_text(json.dumps(chains))
            log("wrote", path, {k: sorted(v["chains"])[:3] for k, v in chains.items()})
    log("done")


if __name__ == "__main__":
    main()
