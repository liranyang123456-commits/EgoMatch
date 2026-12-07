"""Go / No-Go gates of a trained EpiHDec on a held-out source (stage S2), before investing in matcher fine-tuning.

    python tools/eval_decoupler.py --ckpt runs/s1_epihdec_512x640/checkpoint_step00100000.pt \
        --data tum:/data/tum_rgbd/rgbd_dataset_freiburg1_desk --out runs/s2/eval.json

G1  decoupler latency at the evaluation resolution (batch 1): reported against --latency-target (default 15 ms)
G2  accuracy without teacher forcing -- median rotation, translation-direction and roll errors, ego-flow EPE, ray
    accuracy and gate -- on the plain pairs and on the same pairs under random camera roll (0-360 deg, exact GT):
        rotation < 5 deg, ego-flow EPE < 5 px, roll error under roll < 8 deg
Only G2 blocks the next stage: the geometric solvers are bound by kernel-launch overhead, so G1 depends more on the
software stack than on the model quality.  The metrics are those of the validation of train/train_decoupler.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))

from egomatch import data as D  # noqa: E402
from egomatch.data.augment import RollCamera  # noqa: E402
from egomatch.decoupler import EpiHDec  # noqa: E402
from egomatch.synthetic import synthetic_batch  # noqa: E402
from train_decoupler import amp_dtype, validate  # noqa: E402

GATES = {"plain": {"rot_err_deg": 5.0, "epe_ego": 5.0}, "rolled": {"roll_err_deg": 8.0}}


def latency_ms(model, height, width, dtype, warmup=10, runs=50):
    """Decoupler-only latency, batch 1, on a synthetic rigid-plane pair (geometry solvers included)."""
    batch = synthetic_batch(1, height, width, next(model.parameters()).device)
    args = (batch["image0"], batch["image1"], batch["K0"])
    kwargs = {"K_target": batch["K1"], "valid_a": batch["valid0"], "valid_b": batch["valid1"]}
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
        for _ in range(warmup):
            model(*args, **kwargs)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            model(*args, **kwargs)
        torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - start) / runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--data", nargs="+", required=True, help='held-out "name:/path[:key=value ...]" specs')
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--batches", type=int, default=8, help="validation batches of --batch pairs (plain and rolled)")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp32"])
    parser.add_argument("--latency-target", type=float, default=15.0,
                        help="ms per pair at the evaluation resolution; G1 is reported but only G2 blocks S3")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dtype = amp_dtype(args.amp)

    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    train_args = checkpoint["args"]
    # Checkpoints saved before the matcher flags existed were trained with every flag off.
    model = EpiHDec(train_args["arch"], coarse_layers=train_args["coarse_layers"], num_ray_bins=train_args.get("ray_bins", 16),
                    pretrained=False, unfreeze_dino_blocks=train_args["unfreeze_dino_blocks"],
                    flow_mode=train_args.get("flow_mode", "soft"), learn_scale=train_args.get("learn_scale", False),
                    sweep_detach=train_args.get("sweep_detach", "none"),
                    readout=train_args.get("readout", "cross"), token_detach=train_args.get("token_detach", False)).to(device)   # before 2026-12-05 21:10: cross
    model.load_state_dict(checkpoint["model"])
    model.eval()
    precision = str(dtype).replace("torch.", "") if dtype is not None else "fp32"
    print(f"checkpoint step {checkpoint['step']} | {train_args['arch']} | trained at {train_args['height']}x{train_args['width']} "
          f"| evaluated at {args.height}x{args.width} in {precision}")

    report = {"ckpt": str(args.ckpt), "step": int(checkpoint["step"]), "height": args.height, "width": args.width, "precision": precision}
    report["latency_ms"] = latency_ms(model, args.height, args.width, dtype)
    g1 = report["latency_ms"] < args.latency_target
    print(f"G1 latency {report['latency_ms']:.1f} ms / pair -> {'PASS' if g1 else 'FAIL'} "
          f"(target < {args.latency_target:g} ms; reported, not blocking: the geometric solvers are launch-bound)")

    for name, augment in (("plain", None), ("rolled", RollCamera(1.0))):
        sets = D.build_datasets(args.data, (args.height, args.width), augment)
        loader = DataLoader(D.MixedPairs(sets), batch_size=args.batch, shuffle=False, num_workers=args.workers)
        summary = validate(model, loader, device, dtype, args.batches, args.batch)
        model.eval()
        report[name] = summary
        print(f"G2 {name:6s}: " + " | ".join(f"{k} {v:.3f}" for k, v in summary.items()))
    report["gates"] = {"G1_latency": bool(g1)}
    for name, limits in GATES.items():
        for key, limit in limits.items():
            report["gates"][f"G2_{name}_{key}"] = bool(np.isfinite(report[name][key]) and report[name][key] < limit)
    failed = [k for k, ok in report["gates"].items() if not ok and k.startswith("G2")]
    print("GATES: " + "  ".join(f"{k} {'PASS' if ok else 'FAIL'}" for k, ok in report["gates"].items()))
    print("Do not start S3 (matcher fine-tuning) on a decoupler that fails a G2 gate: check the S0 data audit and the "
          "training curves first." if failed else "all gates pass")
    out = args.out or args.ckpt.with_suffix(".eval.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
