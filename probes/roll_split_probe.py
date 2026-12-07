"""probes/roll_split_probe.py -- the coarse accuracy of a checkpoint on training pairs WITH the training augmentation, split
by the relative roll of the pair (straight: below a limit; rolled: above): can the matcher follow a large roll, and does the
answer depend on the data source?  Also prints the motion of the true targets and the valid share of the canvas.
usage on the cloud (main venv, CPU):
    python probes/roll_split_probe.py --data <specs...> --roll-prob 0.5 --min-scale 0.75 --limit 15 --ckpt <checkpoint> --weights-dir <dir>
"""
import argparse
import sys

sys.path.insert(0, "/data/coding/egomatch")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import egomatch.data as D  # noqa: E402
from egomatch import geometry as G  # noqa: E402
from egomatch.data.augment import RollCamera  # noqa: E402
from egomatch.decoupler import EpiHDec  # noqa: E402
from egomatch.losses import make_targets  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--roll-prob", type=float, default=0.5)
    p.add_argument("--min-scale", type=float, default=0.75)
    p.add_argument("--limit", type=float, default=15.0, help="degrees: a pair below is straight, above is rolled")
    p.add_argument("--pairs", type=int, default=24)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--weights-dir", default=None)
    args = p.parse_args()
    device = torch.device("cpu")
    torch.manual_seed(20261205)
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = state["args"]
    model = EpiHDec(a["arch"], coarse_layers=a["coarse_layers"], num_ray_bins=a.get("ray_bins", 16), pretrained=False,
                    unfreeze_dino_blocks=a["unfreeze_dino_blocks"], flow_mode=a.get("flow_mode", "soft"),
                    learn_scale=a.get("learn_scale", False), sweep_detach=a.get("sweep_detach", "none"),
                    readout=a.get("readout", "cross"), token_detach=a.get("token_detach", False))
    model.load_state_dict(state["model"])
    model = model.to(device).eval()
    tag = f"{args.ckpt.split('/runs/')[-1]}"
    sets = D.build_datasets(args.data, (512, 640), RollCamera(args.roll_prob, min_scale=args.min_scale))
    h, w, stride = 32, 40, 16
    pts = G.cell_centers(h, w, stride, device).flatten(0, 1)
    print(f"=== {tag}; {args.pairs} augmented training pairs per source (roll prob {args.roll_prob}, min scale {args.min_scale}); "
          f"straight = relative roll < {args.limit} deg")
    print(f"{'source':10s} {'pairs st/ro':>11s} {'valid':>6s} {'|t-own| cells':>13s} | {'hit16 straight':>14s} {'hit16 rolled':>12s} {'own-cell ans':>12s}")
    with torch.no_grad():
        for spec, ds in zip(args.data, sets):
            n = min(args.pairs, len(ds))
            acc = torch.zeros(10)                                   # straight hit / n, rolled hit / n, own hit / n, motion sum / n, valid sum / n, canvas valid / n, pairs st, pairs ro
            for start in range(0, n, args.batch):
                items = [ds[i] for i in range(start, min(start + args.batch, n))]
                vb = {k: v.to(device) for k, v in D.collate(items).items()}
                vt = make_targets(vb)
                rows = F.avg_pool2d(vb["valid0"][:, None].float(), stride)[:, 0].flatten(1) > 0.5
                cols = F.avg_pool2d(vb["valid1"][:, None].float(), stride)[:, 0].flatten(1) > 0.5
                (f4a, f4b), (f8a, f8b), (f16a, f16b) = model.encoder(vb["image0"], vb["image1"])
                out = model.coarse(f16a, f16b, valid_a=rows, valid_b=cols)
                arg = out["similarity"].argmax(dim=2)
                B = arg.shape[0]
                target = vt["ego_target_cells"]
                valid = vt["cell_valid"].float() * rows.float()
                err = torch.linalg.vector_norm(pts[arg] - target, dim=-1)
                motion = torch.linalg.vector_norm(target - pts[None], dim=-1) / stride
                rolled = (vt["roll_deg"].abs() >= args.limit).float()            # (B,)
                straight = 1.0 - rolled
                qi = torch.arange(h * w)[None]
                own = (((arg % w - qi % w).abs() <= 2) & ((arg // w - qi // w).abs() <= 2)).float()
                for b in range(B):
                    m = valid[b]
                    acc[0] += ((err[b] < 16).float() * m * straight[b]).sum(); acc[1] += ((err[b] < 16).float() * m * rolled[b]).sum()
                    acc[2] += (own[b] * m).sum(); acc[3] += (motion[b] * m).sum(); acc[4] += m.sum()
                    acc[5] += (vb["valid0"][b] > 0.5).float().mean(); acc[6] += straight[b]; acc[7] += rolled[b]
                    acc[8] += m.sum() * straight[b]; acc[9] += m.sum() * rolled[b]
            print(f"{spec.split(':')[0]:10s} {int(acc[6]):5d}/{int(acc[7]):<5d} {100 * acc[5] / n:5.0f}% {acc[3] / acc[4].clamp_min(1):13.1f} | "
                  f"{100 * acc[0] / acc[8].clamp_min(1):13.1f}% {100 * acc[1] / acc[9].clamp_min(1):11.1f}% {100 * acc[2] / acc[4].clamp_min(1):11.1f}%", flush=True)


if __name__ == "__main__":
    main()
