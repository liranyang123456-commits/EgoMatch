"""Run benchmark arms and write per-pair records plus a summary.

    python tools/run_bench.py --bench scannet1500 --root <data>/scannet_1500 --methods sift sp_lg roma --arms raw --out <results>/bench/a
    python tools/run_bench.py --bench megadepth1500 --root <data>/megadepth_1500 --roll 0 30 60 90 \
        --arms raw deroll_oracle deroll_n15 --max-pairs 300
    python tools/run_bench.py --bench tum --root <data>/tum_rgbd --sequences freiburg1_desk --methods eloftr \
        --arms raw warp_gt warp_n8 warp_rot bias_gt bias_n8 bias_rot

Every pair is evaluated in the pixels it is given (a roll updates the ground truth), so all arms and methods share
one evaluation: relative pose (poselib and OpenCV estimators, failures = 90 deg), matching accuracy against the
depth / homography correspondence, homography accuracy on planar pairs.  Records go to <out>/records.jsonl and a
run that is started again on the same directory continues where it stopped.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomatch.bench import arms as A  # noqa: E402
from egomatch.bench import metrics as M  # noqa: E402
from egomatch.bench.arms import needs_model  # noqa: E402
from egomatch.bench.gpu_memory import guarded, load_with_room, transient_mib, vram_need_mib  # noqa: E402
from egomatch.bench.matchers import ALL, Matchers  # noqa: E402
from egomatch.bench.pairs import BENCHMARKS, load_pairs  # noqa: E402

# tag keys that split a benchmark into the groups the paper reports
GROUPS = {"megadepth1500": ["scene", "overlap_bin"], "scannet1500": ["scene"], "hpatches": ["type", "seq"], "tum": ["seq", "stride"],
           "7scenes": ["scene", "stride"], "egodeform": ["group", "version", "scene"], "scared": ["rot_bin", "dataset", "seq"],
           "bonn": ["seq", "stride"], "stereomis": ["seq", "stride", "rot_bin"], "kitti": ["seq", "stride", "rot_bin"],
           "sintel": ["pass", "seq"], "yfcc": ["scene"], "c3vd": ["seq", "stride", "rot_bin"]}
INDOOR = ("scannet1500", "tum", "7scenes", "egodeform", "scared", "bonn", "stereomis", "c3vd")

# Selection by RANSAC inliers: two de-rolls of the same matcher, the pose with more inliers is kept (ties: the first,
# the de-roll of the run's runner).  Every component must be among --arms; "deroll_alt" needs --prior2.
SELECT_ARMS = {"deroll_sel_sift": ("deroll_model", "deroll_sift"), "deroll_sel_alt": ("deroll_model", "deroll_alt")}
NEEDS_ALT = ("deroll_alt", "deroll_sel_alt")


def inlier_score(rec):
    """What a selection between two matchings compares: the RANSAC inliers of the pose (pose pairs) or of the
    homography (planar pairs); None when the benchmark has neither."""
    for k in ("inliers_poselib", "h_inliers"):
        if k in rec:
            return int(rec[k] or 0)
    return None


def add_overlap_bin(tag):
    if "overlap" in tag:
        o = tag["overlap"]
        tag["overlap_bin"] = "0.1-0.3" if o < 0.3 else ("0.3-0.5" if o < 0.5 else "0.5-0.7")
    return tag


def evaluate(pair, k0, k1, gt, estimators=("poselib",)):
    """Metrics of one match set; ``gt`` = (uv_1, reliable) of the pair (None when there is no dense GT)."""
    out = {"n": int(len(k0))}
    out.update(M.pose_from_matches(k0, k1, pair.K0, pair.K1, pair.T_0to1, estimators=estimators,
                                   raw=bool(os.environ.get("EGOMATCH_DUMP_POSES"))))   # for tools/traj_bench.py
    if gt is not None:
        out.update(M.mma(k0, k1, gt[0], gt[1]))
    if pair.H_0to1 is not None:
        h, w = pair.image0.shape[:2]
        H_est, n_inl = M.estimate_homography(k0, k1, return_inliers=True)
        err = float("inf") if H_est is None else M.homography_error(H_est, pair.H_0to1, h, w)
        out.update(M.homography_metrics(err) | {"corner_err": None if not np.isfinite(err) else float(err), "h_inliers": int(n_inl)})
    return out


def dense_gt(pair):
    if pair.flow_0to1 is not None:                                  # stored GT flow: the tissue deformation counts too
        return M.gt_correspondence_flow(pair.flow_0to1, pair.valid)
    if pair.depth0 is not None and pair.T_0to1 is not None and pair.K0 is not None:
        return M.gt_correspondence(pair.depth0, pair.K0, pair.K1, pair.T_0to1, pair.depth1)
    if pair.H_0to1 is not None:
        return M.gt_correspondence_homography(pair.H_0to1, *pair.image0.shape[:2])
    return None


def arms_for(method, arms):
    """Attention-bias arms exist for the matchers with a zero-retraining adapter (EfficientLoFTR, the LightGlue
    family); every other arm applies to every matcher."""
    from egomatch.bench.matchers import LIGHTGLUE_FEATURES
    return [a for a in arms if not a.startswith("bias_") or method == "eloftr" or method in LIGHTGLUE_FEATURES]


def decoupler_metrics(est):
    """Record of the EpiHDec itself (method 'epihdec', arm 'model')."""
    return decoupler_side(est) | {"n": 0}


def decoupler_side(est):
    """The decoupler's own numbers, kept on every record of a ``*_model`` arm (gate-threshold curves, error attribution)."""
    from egomatch.bench.epihdec import DEC_KEYS
    flat = est | {"dec_gate": est["gate"], "dec_roll_conf": est["roll_conf"]}       # the runner names them without the prefix
    return {k: flat[k] for k in DEC_KEYS if k in flat} | {"est_roll": est["roll"]}


def nanmean(values):
    values = np.asarray([v for v in values if v is not None], np.float64)
    return float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")


def aggregate(records):
    out = {"pairs": len(records), "errors": sum("error" in r for r in records)}
    if not records:
        return out
    out["skipped"] = sum("skipped" in r for r in records)            # selection arms whose de-rolls all failed on the pair
    for r in records:                                                 # a pair without a result is a failure: score it at 90
        if "error" in r:                                              # degrees, as in the paper, instead of dropping it
            for k in ("pose_err_poselib", "pose_err_cv2"):
                r.setdefault(k, 90.0)
    good = [r for r in records if "skipped" not in r]
    if not good:
        return out
    out["n_mean"] = float(np.mean([r["n"] for r in good]))
    out["ms_mean"] = float(np.mean([r.get("ms", np.nan) for r in good]))
    for est in ("poselib", "cv2"):
        if f"pose_err_{est}" in good[0]:
            out[f"auc_{est}"] = M.pose_auc([r[f"pose_err_{est}"] for r in good])
            out[f"rot_med_{est}"] = float(np.nanmedian([r[f"rot_err_{est}"] for r in good]))
    for k in ("dec_rot_err", "dec_dir_err", "dec_roll_err"):
        if k in good[0] and any(k in r for r in good):
            vals = [r[k] for r in good if k in r]
            out[k] = float(np.nanmedian(vals)) if vals else float("nan")
    for k in ("dec_epe", "dec_gate", "dec_roll_conf", "dec_ms"):
        vals = [r[k] for r in good if k in r]
        if k in good[0] and vals:
            out[k] = float(np.nanmean(vals))
    keys = [k for k in good[0] if k.startswith("mma@")]
    if keys:
        usable = [r for r in good if r.get("n_eval", 0) >= 50]
        out["mma_pairs"] = len(usable)
        out.update({k: nanmean([r[k] for r in usable]) for k in keys})
        out["n_eval_mean"] = float(np.mean([r["n_eval"] for r in usable])) if usable else 0.0
    if "h_acc" in good[0]:
        for k in ("correct@1", "correct@2", "correct@3", "h_acc"):
            out[k] = float(np.mean([r[k] for r in good]))
        ce = [r["corner_err"] for r in good if r.get("corner_err") is not None]
        out["corner_med"] = float(np.median(ce)) if ce else float("inf")
    return out


def summarize(records):
    """Per (group, roll, method, arm) aggregates; group "all" plus every group key of the benchmark."""
    cells = defaultdict(list)
    for r in records:
        cells[("all", r["roll"], r["method"], r["arm"])].append(r)
        for g in r.get("groups", []):
            cells[(g, r["roll"], r["method"], r["arm"])].append(r)
    return {" | ".join(str(v) for v in key): aggregate(recs) for key, recs in cells.items()}


def headline(rec):
    """The number a table cell shows for one aggregate."""
    if "auc_poselib" in rec:
        return rec["auc_poselib"]["auc@5"]
    if "correct@3" in rec:
        return 100.0 * rec["correct@3"]
    if "mma@3" in rec:
        return 100.0 * rec["mma@3"]
    return float("nan")


def print_table(summary, rolls, methods, arms):
    for group in sorted({k.split(" | ")[0] for k in summary}):
        for roll in rolls:
            rows = [k for k in summary if k.startswith(f"{group} | {roll} | ")]
            if not rows:
                continue
            print(f"\n=== group '{group}', roll {roll:g} deg  (cell = {'AUC@5 pose' if 'auc_poselib' in summary[rows[0]] else ('homography correct@3 %' if 'correct@3' in summary[rows[0]] else 'MMA@3 %')}; n = pairs) ===")
            print(f"{'method':11s} " + " ".join(f"{a:>22s}" for a in arms))
            for m in methods:
                cells = []
                for a in arms:
                    rec = summary.get(f"{group} | {roll} | {m} | {a}")
                    if rec is None:
                        cells.append(f"{'-':>22s}")
                    else:
                        extra = f"n={rec['pairs']}" + (f" err={rec['errors']}" if rec.get("errors") else "")
                        cells.append(f"{headline(rec):8.2f}  {extra:>12s}")
                print(f"{m:11s} " + " ".join(cells))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", choices=sorted(BENCHMARKS), required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--size", type=int, nargs=2, default=None, help="working size (H W); default the benchmark's")
    p.add_argument("--step", type=int, default=1, help="take every k-th pair")
    p.add_argument("--max-pairs", type=int, default=None)
    p.add_argument("--split", default="v", help="hpatches: v | i | all")
    p.add_argument("--sequences", nargs="*", default=None, help="tum / bonn / stereomis: sequence folders containing any of these")
    p.add_argument("--calib", default=None, help="stereomis: the full release holding <P1|P2_k|P3>/StereoCalibration.ini")
    p.add_argument("--strides", type=int, nargs="*", default=(10, 25, 45))
    p.add_argument("--per-stride", type=int, default=50, help="tum: pairs per stride and sequence")
    p.add_argument("--per-scene", type=int, default=None,
                   help="7scenes: pairs per scene (default 100); egodeform: pairs per scene and version (default 6); scared: target frames per sequence (all)")
    p.add_argument("--gaps", type=int, nargs="+", default=(30, 45), help="egodeform: range of the frame gap of the keyframe pairs; sintel: the frame gaps of the pairs")
    p.add_argument("--passes", nargs="+", default=("clean", "final"), help="sintel: the passes to evaluate")
    p.add_argument("--versions", nargs="*", default=None, help="egodeform: motion versions containing any of these (camera_only / tissue_only / both)")
    p.add_argument("--methods", nargs="+", default=list(ALL))
    p.add_argument("--arms", nargs="+", default=["raw"])
    p.add_argument("--roll", type=float, nargs="*", default=[0.0], help="camera rolls of image 1 (degrees)")
    p.add_argument("--top-k", type=int, default=2048)
    p.add_argument("--roma-variant", default="auto", choices=["auto", "outdoor", "indoor"])
    p.add_argument("--estimators", nargs="+", default=["poselib"], choices=["poselib", "cv2"],
                   help="pose estimators to run (cv2 = LoFTR protocol, slow on dense matchers)")
    p.add_argument("--epihdec", default=None, help="trained EpiHDec checkpoint: adds method 'epihdec' (its own metrics) "
                    "and the arms deroll_model / warp_model / bias_model that use its prediction")
    p.add_argument("--epihdec-size", type=int, nargs=2, default=(512, 640), help="canvas the decoupler runs on")
    p.add_argument("--prior", default=None,
                   help="ego-motion estimates of another model, <export dir>:<method> as tools/external_match.py --geometry writes them: "
                        "the *_model arms then run with that model's prior (egomatch.bench.prior_file)")
    p.add_argument("--prior2", default=None,
                   help="a second estimate of the same form, for the arms deroll_alt / deroll_sel_alt (e.g. the training-free anchor)")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda", help="device of the matchers (cpu for smoke tests without a GPU)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=int(os.environ.get("EGOMATCH_LOAD_WORKERS", "32")),
                   help="processes loading the pairs (next to a training run the queue sets EGOMATCH_LOAD_WORKERS=4)")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--vram-wait-hours", type=float, default=240.0,
                   help="on a shared card: wait for room before the matchers are loaded, at most this long (default ten days: a training "
                        "reserves a third of the card for two days; EGOMATCH_NO_VRAM_WAIT=1 or 0 = never wait)")
    p.add_argument("--min-baseline", type=float, default=None,
                   help="c3vd: only pairs whose two cameras are at least this far apart in mm (default 3: the poses of this copy are too "
                        "coarse for less)")
    args = p.parse_args()
    if "EGOMATCH_CPU_THREADS" in os.environ:                       # the light lanes of the cloud queue leave the cores to the training
        import torch
        torch.set_num_threads(int(os.environ["EGOMATCH_CPU_THREADS"]))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    variant = args.roma_variant if args.roma_variant != "auto" else ("indoor" if args.bench in INDOOR else "outdoor")
    pairs = load_pairs(args.bench, args.root, args.size, args.step, args.max_pairs, args.workers,
                       split=args.split, sequences=args.sequences, strides=tuple(args.strides), per_stride=args.per_stride,
                       per_scene=args.per_scene, seed=args.seed, gaps=tuple(args.gaps), calib_root=args.calib,
                       passes=tuple(args.passes), versions=args.versions, min_baseline=args.min_baseline)
    if not pairs:
        sys.exit("no pairs loaded")
    for pair in pairs:
        add_overlap_bin(pair.tag)
    print(f"{len(pairs)} pairs of {args.bench} at {pairs[0].shape}, methods {args.methods}, arms {args.arms}, rolls {args.roll}", flush=True)

    records_path = out / "records.jsonl"
    done, records = set(), {}
    if records_path.exists():
        for line in open(records_path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (float(r["roll"]), r["pair"], r["method"], r["arm"])
            done.add(key)
            records[key] = r
        print(f"resuming: {len(done)} records already in {records_path}", flush=True)

    methods = [m for m in args.methods]
    need = vram_need_mib(list(set(args.methods)) + ["epihdec"] * int(bool(args.epihdec))
                         + ["sift"] * int(bool({"deroll_sift", "warp_sift"} & set(args.arms)) and "sift" not in args.methods),
                         pairs[0].shape)
    state = {}

    def load_models():
        """The decoupler(s) and the matchers go on the card (with the checks of the arms)."""
        runner = None
        if args.epihdec:
            from egomatch.bench.epihdec import EpiHDecRunner
            runner = EpiHDecRunner(args.epihdec, device=args.device, size=tuple(args.epihdec_size))
            print(f"EpiHDec {runner.ckpt} (step {runner.step}) on a {tuple(args.epihdec_size)} canvas", flush=True)
        elif args.prior:
            from egomatch.bench.prior_file import PriorFileRunner
            runner = PriorFileRunner.from_spec(args.prior, device=args.device)
            print(f"prior of {runner.method}: {len(runner.files)} geometry files under {runner.dump}", flush=True)
        alt = None
        if args.prior2:
            from egomatch.bench.prior_file import PriorFileRunner
            alt = PriorFileRunner.from_spec(args.prior2, device=args.device)
            print(f"second estimate of {alt.method}: {len(alt.files)} geometry files under {alt.dump}", flush=True)
        for sel, parts in SELECT_ARMS.items():
            if sel in args.arms and any(part not in args.arms for part in parts if part != "deroll_alt"):
                sys.exit(f"arm {sel} needs its components among --arms: {' '.join(parts)}")
        if any(a in args.arms for a in NEEDS_ALT) and alt is None:
            sys.exit("arms deroll_alt / deroll_sel_alt need --prior2 <export dir>:<method>")
        (out / "meta.json").write_text(json.dumps(vars(args) | {"roma_variant": variant, "size": list(pairs[0].shape)}, default=str))
        suite_methods = [m for m in methods if m != "epihdec"]                # the decoupler is no matcher here
        if {"deroll_sift", "warp_sift"} & set(args.arms) and "sift" not in suite_methods:
            suite_methods.append("sift")                 # the bootstrap arms estimate the roll / the warp from SIFT matches
        state.update(runner=runner, alt=alt, suite=Matchers(suite_methods, top_k=args.top_k, roma_variant=variant, device=args.device))

    if args.device.startswith("cuda"):                     # the shared card first needs room for the models (pairs are loaded);
        load_with_room(load_models, need, max_wait_s=int(args.vram_wait_hours * 3600),   # loaded under a lock, again when it ran
                       name=out.name, log=lambda s: print(s, flush=True))               # out of memory all the same
    else:
        load_models()
    runner, alt, suite = state["runner"], state["alt"], state["suite"]
    group_keys = GROUPS.get(args.bench, [])
    on_gpu = args.device.startswith("cuda")

    def call(fn, method):
        """A matcher or decoupler call: on the shared card only when its transient allocations fit (guarded)."""
        return guarded(fn, transient_mib(method), name=f"{out.name}-{method}") if on_gpu else fn()

    n_new, t_start = 0, time.time()
    with open(records_path, "a") as sink:
        for roll in args.roll:
            for index, base in enumerate(pairs):
                pair = A.roll_pair(base, roll) if roll else base
                gt, priors = dense_gt(pair), A.Priors(pair, np.random.default_rng([args.seed, index, int(roll * 10)]))
                est = {}                                                                  # the decoupler runs once per pair

                def decoupler():
                    """The decoupler's output for the pair (None when it failed: the arms then fall back to 'raw')."""
                    if "est" not in est:
                        try:
                            est["est"] = call(lambda: runner.run(pair, roll), "epihdec")
                        except Exception as error:  # noqa: BLE001 -- a failing decoupler must not fail the pair
                            if os.environ.get("EGOMATCH_TRACEBACK"):
                                traceback.print_exc()
                            est["est"], est["error"] = None, f"{type(error).__name__}: {error}"[:300]
                    return est["est"]
                if runner is not None and (roll, pair.name, runner.label, "model") not in done:
                    rec = {"roll": roll, "pair": pair.name, "method": runner.label, "arm": "model", "index": index,
                           "groups": [f"{k}={pair.tag[k]}" for k in group_keys if k in pair.tag]}
                    try:
                        side = decoupler()
                        if side is None:
                            raise RuntimeError(est["error"])
                        rec.update(decoupler_metrics(side))
                    except Exception as error:  # noqa: BLE001
                        rec["error"] = f"{type(error).__name__}: {error}"[:300]
                        if os.environ.get("EGOMATCH_TRACEBACK"):
                            traceback.print_exc()
                    sink.write(json.dumps(rec) + "\n")
                    sink.flush()
                    records[(roll, pair.name, runner.label, "model")] = rec
                    n_new += 1
                est_alt = {}                                                         # the second runner runs once per pair as well

                def second():
                    """The second runner's output for the pair (None when it failed: ``deroll_alt`` then falls back to 'raw')."""
                    if "est" not in est_alt:
                        try:
                            est_alt["est"] = call(lambda: alt.run(pair, roll), "epihdec")
                        except Exception as error:  # noqa: BLE001
                            if os.environ.get("EGOMATCH_TRACEBACK"):
                                traceback.print_exc()
                            est_alt["est"], est_alt["error"] = None, f"{type(error).__name__}: {error}"[:300]
                    return est_alt["est"]
                if alt is not None and (roll, pair.name, alt.label, "model") not in done:
                    rec = {"roll": roll, "pair": pair.name, "method": alt.label, "arm": "model", "index": index,
                           "groups": [f"{k}={pair.tag[k]}" for k in group_keys if k in pair.tag]}
                    try:
                        side = second()
                        if side is None:
                            raise RuntimeError(est_alt["error"])
                        rec.update(decoupler_metrics(side))
                    except Exception as error:  # noqa: BLE001
                        rec["error"] = f"{type(error).__name__}: {error}"[:300]
                    sink.write(json.dumps(rec) + "\n")
                    sink.flush()
                    records[(roll, pair.name, alt.label, "model")] = rec
                    n_new += 1
                for method in methods:
                    for arm in arms_for(method, args.arms):
                        if arm in SELECT_ARMS or (roll, pair.name, method, arm) in done:    # selection arms: below
                            continue
                        rec = {"roll": roll, "pair": pair.name, "method": method, "arm": arm, "index": index,
                               "groups": [f"{k}={pair.tag[k]}" for k in group_keys if k in pair.tag]}
                        try:
                            to_run = arm
                            if needs_model(arm):
                                if runner is None:
                                    raise ValueError(f"arm {arm} needs --epihdec or --prior")
                                side = decoupler()
                                if side is None:
                                    rec["dec_failed"] = est["error"]
                                    to_run = "raw"                                                    # fall back to the plain matcher
                                else:
                                    rec.update(decoupler_side(side))
                            elif arm in NEEDS_ALT and second() is None:
                                rec["dec_failed"] = est_alt["error"]
                                to_run = "raw"
                            k0, k1 = call(lambda: A.run_arm(suite, method, to_run, pair, roll, priors, est.get("est"), est_alt.get("est")),
                                          method)
                            rec.update(evaluate(pair, k0, k1, gt, tuple(args.estimators)))
                            rec["ms"] = suite.last_ms
                        except Exception as error:  # noqa: BLE001 -- one broken pair must not stop the benchmark
                            rec["error"] = f"{type(error).__name__}: {error}"[:300]
                            if os.environ.get("EGOMATCH_TRACEBACK"):
                                traceback.print_exc()
                            if "out of memory" in str(error).lower():
                                import torch
                                torch.cuda.empty_cache()
                        sink.write(json.dumps(rec) + "\n")
                        sink.flush()
                        records[(roll, pair.name, method, arm)] = rec
                        n_new += 1
                    for sel, parts in SELECT_ARMS.items():                       # selection by RANSAC inliers, from the
                        if sel not in args.arms or (roll, pair.name, method, sel) in done:   # components' records of this pair
                            continue
                        comps = [records.get((roll, pair.name, method, part)) for part in parts]
                        if any(c is None for c in comps):
                            continue
                        rec = {"roll": roll, "pair": pair.name, "method": method, "arm": sel, "index": index,
                               "groups": [f"{k}={pair.tag[k]}" for k in group_keys if k in pair.tag]}
                        scores = [inlier_score(c) for c in comps]
                        if all(s is None for s in scores):           # a de-roll that failed on the pair has no score: the
                            rec["skipped"] = "no RANSAC inliers on this benchmark" if "error" not in comps[0] and inlier_score(comps[0]) is None \
                                else "every de-roll failed on this pair"   # other one is taken; nothing is left only when all failed
                        else:
                            pick = max(range(len(comps)), key=lambda i: scores[i] if scores[i] is not None else -1)
                            rec.update({k: v for k, v in comps[pick].items()
                                        if k not in ("roll", "pair", "method", "arm", "index", "groups", "ms")})
                            rec.update({"picked": parts[pick], "sel_inliers": {p: s for p, s in zip(parts, scores)},
                                        "ms": float(sum(float(c.get("ms", 0.0) or 0.0) for c in comps))})
                        sink.write(json.dumps(rec) + "\n")
                        sink.flush()
                        records[(roll, pair.name, method, sel)] = rec
                        n_new += 1
                if (index + 1) % args.log_every == 0 or index == len(pairs) - 1:
                    print(f"roll {roll:g}: {index + 1}/{len(pairs)} pairs, {n_new} new records, {time.time() - t_start:.0f} s", flush=True)

    ordered = list(records.values())
    bad = {"error": sum("error" in r for r in ordered), "skipped": sum("skipped" in r for r in ordered),        # records without a result:
          "dec_failed_out_of_memory": sum("out of memory" in str(r.get("dec_failed", "")).lower() for r in ordered)}   # the table leaves them out
    summary = {"config": vars(args) | {"roma_variant": variant, "size": list(pairs[0].shape), "pairs": len(pairs)},
               "summary": summarize(ordered), "without_result": bad}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print_table(summary["summary"], args.roll, methods + ([runner.label] if runner is not None else []), args.arms)
    print(f"\nwrote {records_path} ({len(ordered)} records) and {out / 'summary.json'}", flush=True)
    if sum(bad.values()):
        print(f"INCOMPLETE: {sum(bad.values())} records have no result ({bad}) -- the table leaves them out; tools/fix_run.py "
              f"<this run> --requeue strips them and puts the run back in its lane", flush=True)


if __name__ == "__main__":
    main()
