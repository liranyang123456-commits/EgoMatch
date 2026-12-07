"""probes/raw_match_probe.py -- coarse matching on appearance alone, before anything is learned, on the held-out pairs
of the training run (unrolled): coarse_acc16 / coarse_acc32 with the training script's definition (the row-argmax of a
cosine similarity x 10 on the 1/16 grid lies within 16 / 32 px of the true position of the cell; valid cells only) of
    dino      the frozen DINOv2 tokens after the ViT's final norm
    stem      the local CNN features at 1/16
    fused     the encoder's fused 256-channel features (random 1x1 fusion at init)
    matcher   the coarse matcher at init (random blocks)
    ckpt      the same three of a checkpoint (--ckpt): its trained encoder and matcher
Also the oracle question the sweep head relies on: is the true cell among the top-k of the appearance similarity?
Usage on the cloud (main venv):
    python probes/raw_match_probe.py --data "${EGOMATCH_EVAL[@]}" --weights-dir "${EGOMATCH_WEIGHTS}" --pairs 48 [--ckpt <checkpoint>]
"""
import argparse
import sys

sys.path.insert(0, "/data/coding/egomatch")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import egomatch.data as D  # noqa: E402
from egomatch import geometry as G  # noqa: E402
from egomatch.decoupler import EpiHDec  # noqa: E402
from egomatch.losses import make_targets  # noqa: E402


def cos_sim(fa, fb):
    a = F.normalize(fa.flatten(2).transpose(1, 2), dim=-1)
    b = F.normalize(fb.flatten(2).transpose(1, 2), dim=-1)
    return torch.einsum("blc,bsc->bls", a.float(), b.float()) * 10.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--pairs", type=int, default=48, help="pairs per source")
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--weights-dir", default=None)
    p.add_argument("--ckpt", default=None)
    args = p.parse_args()
    device = torch.device("cuda")
    torch.manual_seed(0)
    sets = D.build_datasets(args.data, (args.height, args.width), None)
    print("val sources:", [(s, len(d)) for s, d in zip(args.data, sets)], flush=True)
    model = EpiHDec("dinov2_b", pretrained=True, unfreeze_dino_blocks=2, weights_dir=args.weights_dir).to(device).eval()
    tag = "init"
    if args.ckpt:
        state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        a = state["args"]
        model = EpiHDec(a["arch"], coarse_layers=a["coarse_layers"], num_ray_bins=a.get("ray_bins", 16), pretrained=False,
                        unfreeze_dino_blocks=a["unfreeze_dino_blocks"], flow_mode=a.get("flow_mode", "soft"),
                        learn_scale=a.get("learn_scale", False), sweep_detach=a.get("sweep_detach", "none"), readout=a.get("readout", "cross"), token_detach=a.get("token_detach", False)).to(device).eval()
        model.load_state_dict(state["model"])
        tag = f"step {state['step']}"
        del state
    enc = model.encoder
    H, W = args.height, args.width
    h, w = H // 16, W // 16
    pts_b = G.cell_centers(h, w, 16, device).flatten(0, 1)
    hits = {}                                   # name -> [acc16 cells, acc32 cells, valid cells]
    topk = {}                                   # name -> [hits of the true cell in the top-k of its row, cells]
    names = ["dino", "stem", "fused", "matcher"]

    def add(table, name, a, b, c):
        v = table.setdefault(name, [0.0, 0.0, 0.0])
        v[0], v[1], v[2] = v[0] + float(a), v[1] + float(b), v[2] + float(c)

    n_pairs = 0
    with torch.no_grad():
        for source, dataset in enumerate(sets):
            for start in range(0, min(args.pairs, len(dataset)), args.batch):
                items = [dataset[i] for i in range(start, min(start + args.batch, args.pairs, len(dataset)))]
                batch = D.collate(items) if hasattr(D, "collate") else torch.utils.data.default_collate(items)
                vb = {k: v.to(device) for k, v in batch.items()}
                vt = make_targets(vb)
                n_pairs += vb["image0"].shape[0]
                rows = F.avg_pool2d(vb["valid0"][:, None].float(), 16)[:, 0].flatten(1) > 0.5
                cols = F.avg_pool2d(vb["valid1"][:, None].float(), 16)[:, 0].flatten(1) > 0.5
                allow = rows[:, :, None] & cols[:, None, :]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    feats = []
                    for key in ("image0", "image1"):
                        img = vb[key]
                        sem = enc._forward_dino(img, h, w)
                        _, _, loc = enc.local_stem(img)
                        fused = enc.fuse16(torch.cat([loc, sem.to(loc.dtype)], dim=1))
                        feats.append((sem, loc, fused))
                    coarse = model.coarse(feats[0][2], feats[1][2], valid_a=rows, valid_b=cols)
                sims = {"dino": cos_sim(feats[0][0], feats[1][0]), "stem": cos_sim(feats[0][1], feats[1][1]),
                        "fused": cos_sim(feats[0][2], feats[1][2]), "matcher": coarse["similarity"].float()}
                target = vt["ego_target_cells"]                                   # (B, L, 2)
                valid = vt["cell_valid"].float()                                  # (B, L)
                # the cell of B that holds the true position of every cell of A (cell i spans 16 i - 0.5 .. 16 i + 15.5)
                gt_idx = (((target[..., 1] + 0.5) // 16).long().clamp(0, h - 1)) * w + ((target[..., 0] + 0.5) // 16).long().clamp(0, w - 1)
                for name, sim in sims.items():
                    sim = sim.masked_fill(~allow, -1e4)
                    arg = sim.argmax(dim=2)
                    err = torch.linalg.vector_norm(torch.gather(pts_b[None].expand(arg.shape[0], -1, -1), 1, arg[..., None].expand(-1, -1, 2))
                                                   - target, dim=-1)
                    add(hits, name, ((err < 16.0).float() * valid).sum(), ((err < 32.0).float() * valid).sum(), valid.sum())
                    row = sim.gather(2, gt_idx[..., None]).squeeze(-1)             # the logit of the true cell
                    v = topk.setdefault(name, [0.0, 0.0, 0.0])
                    v[0] += float((((sim > row[..., None]).sum(dim=2) < 1) & (valid > 0.5)).float().sum())     # top-1
                    v[1] += float((((sim > row[..., None]).sum(dim=2) < 5) & (valid > 0.5)).float().sum())     # top-5
                    v[2] += float(valid.sum())
                print(f"source {source}: {n_pairs} pairs", flush=True)
    print(f"=== coarse matching on appearance alone ({tag}); {args.pairs} pairs per source; similarity = cosine x 10")
    print(f"{'features':10s} {'acc16':>7s} {'acc32':>7s} {'true in top-1':>14s} {'top-5':>7s}")
    for name in names:
        a16, a32, n = hits[name]
        t1, t5, _ = topk[name]
        print(f"{name:10s} {100 * a16 / n:7.2f} {100 * a32 / n:7.2f} {100 * t1 / n:14.2f} {100 * t5 / n:7.2f}")


if __name__ == "__main__":
    main()
