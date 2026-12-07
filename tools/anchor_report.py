"""Training-free roll anchor (egomatch.anchor.RotaryAnchor): where it works and where it does not.

    python tools/anchor_report.py --tum /data/tum_rgbd/rgbd_dataset_freiburg1_desk --out runs/s0/anchor_report.json
    python tools/anchor_report.py --tum <TUM sequence> --out results/anchor_report.json --tex <table>.tex   # paper table

A. identical content, exact synthetic camera roll about the principal point (18 TUM frames x 12 angles on the circle);
B. natural pairs of the same sequence (gap 20 / 45 frames): real translation and parallax, roll from the GT trajectory.
The anchor is a zero-shot helper for the pure-rotation regime, not part of the learned model: B is what limits it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomatch import data as D  # noqa: E402
from egomatch import geometry as G  # noqa: E402
from egomatch.anchor import RotaryAnchor  # noqa: E402

N_FRAMES, ANGLES, GAPS, N_NATURAL = 18, [0, 30, 60, 90, 120, 135, 150, 180, 210, 240, 270, 315], [20, 45], 30


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def summary(err, psr, conf):
    err = np.abs(np.asarray(err))
    return {"n": int(err.size), "abs_err_median": float(np.median(err)), "abs_err_max": float(err.max()),
            "abs_err_p90": float(np.percentile(err, 90)), "within_5_deg": float((err <= 5.0).mean()),
            "psr_median": float(np.median(psr)), "confidence_mean": float(np.mean(conf))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tum", required=True, help="TUM RGB-D sequence with rgb/ and groundtruth.txt")
    parser.add_argument("--out", type=Path, default=None, help="JSON report")
    parser.add_argument("--tex", type=Path, default=None, help="LaTeX table body (paper)")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = D.TUMPairDataset(args.tum, (480, 640), gap_range=(1, 1))
    try:
        K = torch.from_numpy(dataset.intrinsics()).float()
    except FileNotFoundError:                               # only the principal point matters here
        K = torch.tensor([[1.0, 0.0, 320.0], [0.0, 1.0, 240.0], [0.0, 0.0, 1.0]])
    K = K.to(device)

    def load(i):
        image = cv2.cvtColor(cv2.imread(str(dataset.frames[i]["rgb"])), cv2.COLOR_BGR2RGB)
        return torch.from_numpy(image).permute(2, 0, 1).float().div(255.0).to(device)

    h, w = load(0).shape[-2:]
    anchor = RotaryAnchor().to(device)
    report = {"sequence": str(args.tum)}

    # ---- A. identical content, exact roll about the principal point --------------------------------------
    pick = np.linspace(0, len(dataset.frames) - 1, N_FRAMES).round().astype(int)
    image_a = torch.cat([load(i)[None].expand(len(ANGLES), -1, -1, -1) for i in pick])        # frame-major
    theta = torch.tensor(ANGLES, dtype=torch.float32, device=device).repeat(N_FRAMES)        # roll of B relative to A
    image_b = G.warp_image(image_a, G.H_from_RK(G.rot_z(theta), K[None].expand(len(theta), -1, -1)))
    with torch.no_grad():
        out = anchor(image_a, image_b, K=K[None].expand(len(theta), -1, -1))
    err = wrap(out["roll_deg"].cpu().numpy() - theta.cpu().numpy())
    psr, conf = out["psr"].cpu().numpy(), out["confidence"].cpu().numpy()
    per_angle = {str(t): summary(err[i::len(ANGLES)], psr[i::len(ANGLES)], conf[i::len(ANGLES)]) for i, t in enumerate(ANGLES)}
    report["synthetic_roll"] = summary(err, psr, conf) | {"signed_err_median": float(np.median(err)), "per_angle": per_angle,
                                                           "signed_errors": [float(v) for v in err]}

    # ---- B. natural pairs: real translation and parallax ---------------------------------------------------
    for gap in GAPS:
        idx = np.linspace(0, len(dataset.frames) - gap - 1, N_NATURAL).round().astype(int)
        ia = torch.stack([load(i) for i in idx])
        ib = torch.stack([load(i + gap) for i in idx])
        R = torch.from_numpy(np.stack([(np.linalg.inv(dataset.frames[j]["T_cw"]) @ dataset.frames[i]["T_cw"])[:3, :3]
                                       for i, j in zip(idx, idx + gap)])).float().to(device)
        gt = G.roll_deg_of_rotation(R, K[None].expand(len(idx), -1, -1), h, w)
        with torch.no_grad():
            out = anchor(ia, ib, K=K[None].expand(len(idx), -1, -1))
        err = wrap(out["roll_deg"].cpu().numpy() - gt.cpu().numpy())
        psr, conf = out["psr"].cpu().numpy(), out["confidence"].cpu().numpy()
        report[f"natural_gap{gap}"] = summary(err, psr, conf) | {
            "gt_abs_roll_median": float(np.median(np.abs(wrap(gt.cpu().numpy())))), "signed_errors": [float(v) for v in err]}

    for key in ["synthetic_roll"] + [f"natural_gap{g}" for g in GAPS]:
        s = report[key]
        print(f"{key:14s} n={s['n']:3d} |err| median {s['abs_err_median']:6.2f} deg, p90 {s['abs_err_p90']:6.2f}, max {s['abs_err_max']:6.2f}, "
              f"within 5 deg {100 * s['within_5_deg']:5.1f}% | PSR median {s['psr_median']:.2f} | confidence {s['confidence_mean']:.2f}"
              + (f" | GT |roll| median {s['gt_abs_roll_median']:.2f}" if "gt_abs_roll_median" in s else ""))
    print("signed err median (synthetic):", report["synthetic_roll"]["signed_err_median"])
    print("per angle (synthetic) median / max:", {k: (round(v["abs_err_median"], 2), round(v["abs_err_max"], 2)) for k, v in per_angle.items()})

    rows = [("same frame, exact roll", report["synthetic_roll"])] + [(f"real pair, gap {g}", report[f"natural_gap{g}"]) for g in GAPS]
    lines = [f"{name} & {s['n']} & {s['abs_err_median']:.2f} & {s['abs_err_max']:.2f} & {100 * s['within_5_deg']:.0f} & {s['psr_median']:.1f} & {s['confidence_mean']:.2f}\\\\"
             for name, s in rows]
    for path in (args.tex,):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(lines) + "\n")
            print("wrote", path)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        import json
        json.dump(report, open(args.out, "w"), indent=1)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
