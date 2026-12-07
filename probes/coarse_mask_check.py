"""probes/coarse_mask_check.py -- one REAL training batch of the GPU lane: how many cells the coarse loss supervises and what
it evaluates to, with the training augmentation, the weighted sampler, autocast and the model's own outputs.
usage (main venv, GPU free): python probes/coarse_mask_check.py <train specs...> -- --source-weights 0.40 0.15 0.15
"""
import random
import sys

sys.path.insert(0, "/data/coding/egomatch")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import egomatch.data as D  # noqa: E402
from egomatch import geometry as G  # noqa: E402
from egomatch.data.augment import RollCamera  # noqa: E402
from egomatch.decoupler import EpiHDec  # noqa: E402
from egomatch.losses import _coarse_matching_loss, decoupler_losses, make_targets  # noqa: E402


def main():
    args = sys.argv[1:]
    split = args.index("--")
    specs, weights = args[:split], [float(x) for x in args[split + 1:]]
    torch.manual_seed(20261203), random.seed(20261203), np.random.seed(20261203)
    train_sets = D.build_datasets(specs, (512, 640), RollCamera(0.2, min_scale=0.75))
    mixed = D.MixedPairs(train_sets, weights)
    loader = DataLoader(mixed, batch_size=64, sampler=mixed.sampler(), num_workers=8, pin_memory=True)
    model = EpiHDec("dinov2_b", pretrained=True, unfreeze_dino_blocks=2, weights_dir="/data/egomatch_work/weights/dinov2_vitb14",
                    readout="local", sweep_detach="all", flow_mode="argmax").cuda().train()
    for it, batch in enumerate(loader):
        if it >= 2:
            break
        batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
        t = make_targets(batch)
        teacher = torch.where(t["cell_valid"][..., None], t["target_cells"], t["cells"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch["image0"], batch["image1"], batch["K0"], K_target=batch["K1"], valid_a=batch["valid0"],
                        valid_b=batch["valid1"], teacher_target=teacher, teacher_valid=t["cell_valid"])
        sim = out["coarse_similarity"]
        B, _, H, W = t["ego_flow"].shape
        pts = G.cell_centers(H // 16, W // 16, 16, sim.device).flatten(0, 1)[None].expand(B, -1, -1)
        straight = (((t["roll_deg"] + 180.0) % 360.0 - 180.0).abs() < 15.0)
        cv = t["cell_valid"].float() * straight.float()[:, None]
        d_own = torch.linalg.vector_norm(t["target_cells"] - pts, dim=-1)
        d_id = torch.linalg.vector_norm(t["target_cells"] - t["identity_cells"], dim=-1)
        n_own = (cv * (d_own >= 64)).sum(1)
        n_both = (cv * (d_own >= 64) * (d_id >= 64)).sum(1)
        print("batch", it, "| straight pairs", int(straight.sum()), "| per-source pairs",
              {int(s): int((batch["source"] == s).sum()) for s in batch["source"].unique().tolist()}, flush=True)
        for s in batch["source"].unique().tolist():
            m = (batch["source"] == s) & straight
            if m.any():
                sel = cv[m] > 0.5
                print("   source %d straight: cells %d | own>=64px %d | both>=64px %d | median own px %.1f | median identity px %.1f" % (
                    s, int(cv[m].sum()), int(n_own[m].sum()), int(n_both[m].sum()), d_own[m][sel].median(), d_id[m][sel].median()), flush=True)
        single = _coarse_matching_loss(sim, t["target_cells"], pts, cv, 16, "pair", 4.0).item()
        double = _coarse_matching_loss(sim, t["target_cells"], pts, cv, 16, "pair", 4.0, t["identity_cells"]).item()
        total = decoupler_losses(out, t, min_motion_cells=4.0, straight_roll_max=15.0)["parts"]["coarse"].item()
        print("   similarity dtype %s | loss single %.4f | double %.4f | decoupler_losses double %.4f" % (sim.dtype, single, double, total), flush=True)
        del out
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
