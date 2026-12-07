"""probes/sim_diag.py -- the two softmax directions of the coarse similarity measured apart, per data source, at init and
on checkpoints; on the training sources with the training augmentation when asked.  Columns (valid cells of A, truth):
    row hit    the row argmax of the similarity (over the cells of B) lies within 16 px of the true position of the cell of A
    own cell   the row argmax lies within 2 cells of the query's own cell ("the target is where the query is")
    col hit    the cell of A is the column argmax of its true cell of B
    H row      mean entropy (nats) of the row softmax (log 1280 = 7.15: uniform)
    -log row / -log col   the two terms of the coarse loss at the true cell;  loss = the coarse loss of the training
usage on the cloud (main venv):
    python probes/sim_diag.py --data <specs...> [--augment <roll prob> <min scale>] --pairs 16 [--ckpt <checkpoint>]...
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


def build(weights_dir, ckpt):
    if ckpt is None:
        return EpiHDec("dinov2_b", pretrained=True, unfreeze_dino_blocks=2, weights_dir=weights_dir), "init"
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    a = state["args"]
    model = EpiHDec(a["arch"], coarse_layers=a["coarse_layers"], num_ray_bins=a.get("ray_bins", 16), pretrained=False,
                    unfreeze_dino_blocks=a["unfreeze_dino_blocks"], flow_mode=a.get("flow_mode", "soft"),
                    learn_scale=a.get("learn_scale", False), sweep_detach=a.get("sweep_detach", "none"),
                    readout=a.get("readout", "cross"), token_detach=a.get("token_detach", False))
    model.load_state_dict(state["model"])
    return model, f"{ckpt.split('/runs/')[-1]} (step {state['step']})"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--pairs", type=int, default=16)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--weights-dir", default=None)
    p.add_argument("--ckpt", nargs="*", default=[])
    p.add_argument("--augment", nargs=2, type=float, default=None, metavar=("ROLL_PROB", "MIN_SCALE"))
    args = p.parse_args()
    device = torch.device("cuda")
    torch.manual_seed(20261203)
    transform = RollCamera(args.augment[0], min_scale=args.augment[1]) if args.augment else None
    sets = D.build_datasets(args.data, (args.height, args.width), transform)
    H, W = args.height, args.width
    h, w = H // 16, W // 16
    pts_b = G.cell_centers(h, w, 16, device).flatten(0, 1)
    note = f" with the training augmentation (roll prob {args.augment[0]}, min scale {args.augment[1]})" if args.augment else ""
    print(f"=== the coarse similarity per source; {args.pairs} pairs each{note}; log(1280) = {torch.log(torch.tensor(1280.0)):.2f}")
    print(f"{'model':30s} {'source':9s} {'hit16':>6s} {'own':>5s} {'colhit':>6s} {'Hrow':>5s} {'-lrow':>6s} {'-lcol':>6s} {'loss':>6s} | {'|argmax-target| cells: med':>6s} {'<=2':>5s} {'<=4':>5s} {'<=8':>5s} {'hub':>5s}")
    batches = [[D.collate([ds[i] for i in range(start, min(start + args.batch, args.pairs, len(ds)))])
                for start in range(0, min(args.pairs, len(ds)), args.batch)] for ds in sets]
    for ckpt in [None] + list(args.ckpt):
        model, tag = build(args.weights_dir, ckpt)
        model = model.to(device).eval()
        with torch.no_grad():
            for spec, chunks in zip(args.data, batches):
                acc = torch.zeros(13, device=device)
                pairs = 0
                for batch in chunks:
                    vb = {k: v.to(device) for k, v in batch.items()}
                    vt = make_targets(vb)
                    rows = F.avg_pool2d(vb["valid0"][:, None].float(), 16)[:, 0].flatten(1) > 0.5
                    cols = F.avg_pool2d(vb["valid1"][:, None].float(), 16)[:, 0].flatten(1) > 0.5
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        (f4a, f4b), (f8a, f8b), (f16a, f16b) = model.encoder(vb["image0"], vb["image1"])
                        out = model.coarse(f16a, f16b, valid_a=rows, valid_b=cols)
                    sim = out["similarity"].float()
                    target = vt["ego_target_cells"]
                    valid = vt["cell_valid"].float() * rows.float()
                    B = sim.shape[0]
                    qi = torch.arange(sim.shape[1], device=device)[None].expand(B, -1)
                    gt = (((target[..., 1] + 0.5) // 16).long().clamp(0, h - 1)) * w + ((target[..., 0] + 0.5) // 16).long().clamp(0, w - 1)
                    row_softmax, col_softmax = sim.softmax(dim=2), sim.softmax(dim=1)
                    arg = sim.argmax(dim=2)
                    err = torch.linalg.vector_norm(torch.gather(pts_b[None].expand(B, -1, -1), 1, arg[..., None].expand(-1, -1, 2)) - target, dim=-1)
                    own = ((arg % w - qi % w).abs() <= 2) & ((arg // w - qi // w).abs() <= 2)
                    col_arg = sim.masked_fill(~rows[:, :, None], -1e4).argmax(dim=1)
                    col_hit = torch.gather(col_arg, 1, gt) == qi
                    h_row = -(row_softmax * row_softmax.clamp_min(1e-12).log()).sum(dim=2)
                    log_row = torch.gather(row_softmax, 2, gt[..., None]).squeeze(-1).clamp_min(1e-12).log()
                    log_col = torch.gather(col_softmax, 1, gt[..., None]).squeeze(-1).clamp_min(1e-12).log()
                    sigma = 0.8 * 16                                    # the coarse loss of the training, on the true cell's neighbourhood
                    weight = torch.exp(-(pts_b[None, None] - target[:, :, None]).square().sum(-1) / (2 * sigma * sigma)) * valid[..., None]
                    weight = weight / weight.sum(dim=2, keepdim=True).clamp_min(1e-6)
                    conf = (row_softmax * col_softmax).clamp_min(1e-9)
                    loss_i = -(weight * conf.log()).sum(dim=2)
                    # how far the row argmax is from the true target (cells), and the most wanted cell of B (a hub)
                    off = ((arg % w - gt % w).float() * rows.float(), (arg // w - gt // w).float() * rows.float())
                    dist = torch.sqrt(off[0] ** 2 + off[1] ** 2)
                    hub = torch.stack([torch.bincount(arg[b][valid[b] > 0.5], minlength=h * w).max().float() / (valid[b] > 0.5).float().sum().clamp_min(1.0)
                                       for b in range(B)]).sum()
                    acc += torch.stack([((err < 16.0).float() * valid).sum(), (own.float() * valid).sum(), (col_hit.float() * valid).sum(),
                                        (h_row * valid).sum(), (-log_row * valid).sum(), (-log_col * valid).sum(), (loss_i * valid).sum(), valid.sum(),
                                        (dist * valid).sum(), (((dist <= 2).float()) * valid).sum(), (((dist <= 4).float()) * valid).sum(),
                                        (((dist <= 8).float()) * valid).sum(), hub])
                    pairs += B
                n = acc[7]
                print(f"{tag[:30]:30s} {spec.split(':')[0]:9s} {100 * acc[0] / n:6.2f} {100 * acc[1] / n:5.1f} {100 * acc[2] / n:6.2f} "
                      f"{acc[3] / n:5.2f} {acc[4] / n:6.2f} {acc[5] / n:6.2f} {acc[6] / n:6.2f} | {acc[8] / n:26.1f} "
                      f"{100 * acc[9] / n:4.0f}% {100 * acc[10] / n:4.0f}% {100 * acc[11] / n:4.0f}% {100 * acc[12] / pairs:4.0f}%", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
