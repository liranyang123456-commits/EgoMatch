"""Audit the data sources on the target machine BEFORE spending GPU time on them.

    python tools/audit_data.py --data tum:/data/tum/rgbd_dataset_freiburg1_desk megadepth:/data/md:index=/data/md/indices
    python tools/audit_data.py --data <the --data specs of the training> --out runs/s0/data_audit.json

Per source: number of pairs, loading time per item, fraction of pixels with ground truth, rotation / baseline range.
Then a model-free check of the ground truth itself: image A warped into image B by the ground-truth ego flow must be
closer to B than the unwarped image, and closer than with the *inverse* pose.  A wrong pose or intrinsics convention
(e.g. camera-to-world read as world-to-camera, unscaled intrinsics) fails this check whatever the file format.
Runs on the CPU; no model and no weights are needed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomatch import data as D  # noqa: E402
from egomatch import geometry as G  # noqa: E402
from egomatch.decoupler import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from egomatch.losses import make_targets  # noqa: E402


def denormalize(image):
    """ImageNet-normalized (3, H, W) -> RGB in [0, 1]."""
    mean = image.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = image.new_tensor(IMAGENET_STD).view(3, 1, 1)
    return (image * std + mean).clamp(0.0, 1.0)


def photometric(image_a, image_b, flow, valid):
    """Mean |A - B(p + f)| over ``valid`` pixels whose target lies inside B (flow in pixels, pixel-center convention)."""
    _, H, W = image_a.shape
    v, u = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    gx = (2.0 * (u + flow[0]) + 1.0) / W - 1.0
    gy = (2.0 * (v + flow[1]) + 1.0) / H - 1.0
    warped = F.grid_sample(image_b[None], torch.stack([gx, gy], -1)[None], mode="bilinear", padding_mode="zeros",
                           align_corners=False)[0]
    inside = (gx.abs() < 1) & (gy.abs() < 1)
    mask = valid & inside
    if int(mask.sum()) < 50:
        return float("nan")
    return float((image_a[:, mask] - warped[:, mask]).abs().mean())


def audit_item(dataset, index):
    item = dataset[index]
    batch = D.collate([item])
    t = make_targets(batch)
    R, t_vec = t["R"][0], t["t"][0]
    K0, K1 = t["K0"][0], t["K1"][0]
    depth0n = batch["depth0"].float()[0] / t["unit"][0]
    a, b = denormalize(item["image0"]), denormalize(item["image1"])
    has_flow = bool(item["has_flow"] > 0.5)
    flow = (t["observed_flow"] if has_flow else t["ego_flow"])[0]
    valid = (t["valid_observed"] if has_flow else t["valid_ego"])[0, 0]
    # Same mask for the assumed pose and for its inverse: pixels of A with depth whose target falls inside B.
    base = (depth0n > 1e-6) & (batch["valid0"][0] > 0.5)
    flow_inv = G.flow_from_pose_depth(depth0n[None], R.T[None], (-R.T @ t_vec)[None], K0[None], K1[None])[0][0]
    moving = flow.norm(dim=0)[valid]
    # ScanNet-1500 ships a relative pose per pair: angle between our T_0to1 rotation and it (or its transpose).
    reference = getattr(dataset, "rel_poses", None)
    R_ref = None if reference is None or reference[index] is None else torch.from_numpy(np.asarray(reference[index][:3, :3], np.float32))
    return {
        "shape": list(item["image0"].shape), "has_flow": has_flow,
        "valid_observed": float(t["valid_observed"].float().mean()), "valid_ego": float(t["valid_ego"].float().mean()),
        "rot_deg": float(G.rotation_error_deg(R[None], torch.eye(3)[None])[0]), "baseline": float(t_vec.norm()),
        "roll_deg": float(t["roll_deg"][0]),
        "ref_rot_err_deg": float("nan") if R_ref is None else float(G.rotation_error_deg(R[None], R_ref[None])[0]),
        "ref_rot_err_inv_deg": float("nan") if R_ref is None else float(G.rotation_error_deg(R[None], R_ref.T[None])[0]),
        "flow_median_px": float(moving.median()) if moving.numel() > 50 else float("nan"),
        "finite": bool(torch.isfinite(flow).all()),
        "photo_raw": float((a[:, base] - b[:, base]).abs().mean()) if int(base.sum()) > 50 else float("nan"),
        "photo_gt": photometric(a, b, flow, base), "photo_inverse_pose": photometric(a, b, flow_inv, base)}


def audit_source(spec, out_hw, n_pairs):
    name = spec.split(":", 1)[0]
    report = {"spec": spec, "name": name}
    try:
        dataset = D.build_datasets([spec], out_hw)[0]
    except Exception as error:  # the reader could not even be built: report instead of crashing the whole audit
        report.update({"status": "FAIL", "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()[-1500:]})
        return report
    report["pairs"] = len(dataset)
    if len(dataset) == 0:
        report.update({"status": "FAIL", "error": "no pairs"})
        return report
    rows = []
    for k in np.linspace(0, len(dataset) - 1, min(n_pairs, len(dataset))).round().astype(int):
        start = time.time()
        try:
            row = audit_item(dataset, int(k))
        except Exception as error:
            row = {"index": int(k), "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()[-1500:]}
        row["load_s"] = time.time() - start
        rows.append(row)
    report["items"] = rows
    ok = [r for r in rows if "error" not in r]
    report["errors"] = sum("error" in r for r in rows)
    if not ok:
        report["status"] = "FAIL"
        return report
    def med(key):
        values = np.array([r[key] for r in ok], dtype=float)
        return float(np.nanmedian(values)) if np.isfinite(values).any() else float("nan")
    report.update({"load_s_median": med("load_s"), "valid_observed": med("valid_observed"), "valid_ego": med("valid_ego"),
                   "rot_deg_median": med("rot_deg"), "rot_deg_max": float(np.nanmax([r["rot_deg"] for r in ok])),
                   "baseline_median": med("baseline"), "flow_median_px": med("flow_median_px"),
                   "ref_rot_err_deg": med("ref_rot_err_deg"), "ref_rot_err_inv_deg": med("ref_rot_err_inv_deg"),
                   "photo_raw": med("photo_raw"), "photo_gt": med("photo_gt"), "photo_inverse_pose": med("photo_inverse_pose"),
                   "all_finite": all(r["finite"] for r in ok)})
    raw, gt, inv = report["photo_raw"], report["photo_gt"], report["photo_inverse_pose"]
    if report["errors"] or not report["all_finite"]:
        report["status"] = "FAIL"
    elif not (gt < 0.9 * raw):
        report["status"] = "WARN"          # ground-truth warp does not help: tiny motion, dynamic scene, or wrong convention
    elif inv < 0.9 * gt:
        report["status"] = "FAIL"          # the inverse pose explains the images better: the convention is flipped
    else:
        report["status"] = "PASS"
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True, help='name:/path[:key=value ...] per source (as for training)')
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--pairs", type=int, default=8, help="pairs loaded and checked per source")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    torch.set_num_threads(4)
    reports = []
    for spec in args.data:
        report = audit_source(spec, (args.height, args.width), args.pairs)
        reports.append(report)
        if "error" in report:
            print(f"[{report['status']:4s}] {spec}\n        {report['error']}\n{report.get('traceback', '')}", flush=True)
            continue
        print(f"[{report['status']:4s}] {spec}  ({report['pairs']} pairs, load {report.get('load_s_median', float('nan')):.2f} s/item)",
              flush=True)
        for r in report["items"]:
            if "error" in r:
                print(f"        item {r['index']}: {r['error']}\n{r.get('traceback', '')}")
        if "photo_raw" not in report:
            continue
        print(f"        valid px: observed {100 * report['valid_observed']:.0f}%  ego {100 * report['valid_ego']:.0f}%  |  "
              f"rotation median {report['rot_deg_median']:.2f} deg (max {report['rot_deg_max']:.1f})  |  "
              f"baseline {report['baseline_median']:.4f}  |  flow median {report['flow_median_px']:.1f} px")
        print(f"        photometric |A-B| on valid pixels: unwarped {report['photo_raw'] * 255:.1f}  |  ground-truth warp "
              f"{report['photo_gt'] * 255:.1f}  |  inverse pose {report['photo_inverse_pose'] * 255:.1f}   (grey levels; "
              f"ground truth must be the lowest by a margin)")
        if np.isfinite(report["ref_rot_err_deg"]):
            print(f"        rotation vs the shipped rel_pose: {report['ref_rot_err_deg']:.3f} deg (its transpose: "
                  f"{report['ref_rot_err_inv_deg']:.3f} deg)  -- the small one tells which pose the benchmark expects")
    bad = [r for r in reports if r["status"] != "PASS"]
    print("\nSUMMARY: " + ", ".join(f"{r['name']}={r['status']}" for r in reports)
          + ("\nWARNING: sources that are not PASS must be fixed before training on them (see docs/EgoMatch_design_v2.md)."
             if bad else "  -- every source passes."))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        json.dump(reports, open(args.out, "w"), indent=1, default=str)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
