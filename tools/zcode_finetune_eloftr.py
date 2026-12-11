"""Fine-tune EfficientLoFTR with roll augmentation -- the control the paper lacks: does a matcher that has LEARNT a rolled
second image still need a de-roll?  (zcode, 2026-12-11; training tool, it changes no benchmark code path)

    python tools/zcode_finetune_eloftr.py --data megadepth --root <megadepth_train> --index <megadepth_train>/indices \\
        --ckpt <weights>/eloftr/eloftr_outdoor.ckpt --roll-prob 0.5 --steps 20000 --batch 8 --out <runs>/eloftr_rollft
    python tools/zcode_finetune_eloftr.py ... --roll-prob 0 --out <runs>/eloftr_ft          # the control: fine-tuned without rolls
    python tools/zcode_finetune_eloftr.py --selftest                                           # the roll against egomatch.bench.arms.roll_pair

It runs the training step of the released code (src/loftr/utils/supervision.py, src/losses/loftr_loss.py, AdamW, cosine
learning rate, mixed precision) without Lightning.  The only change sits between the data loader and the step: with
probability --roll-prob the second image of a pair is rolled about the principal point by a random angle of --roll-min ..
--roll-max degrees (random sign), as the benchmark rolls it (egomatch.bench.arms.roll_pair: black corners, intrinsics kept,
the camera motion becomes T' = Rz T).  The image, its validity mask and its depth map rotate; the supervision is then computed
from the rolled depth and the rolled motion, so no new ground truth is needed.
Both arms run without the padding masks IN THE MODEL (the supervision keeps them): ELoFTR's training code crops every
sample's features to its valid rectangle, which a rolled image does not have; see the training step.

Training scenes: every *.npz under --index except the five index sub-scenes of scenes 0015 / 0022 that the benchmark's
MegaDepth-1500 is read from (incl. 0022_0.5_0.7, which LoFTR's own training list still holds).  NOTE 2026-12-11: the index on
the cloud holds scenes 0015 and 0022 whole -- the two scenes MegaDepth-1500 is read from; a matcher fine-tuned on it is not
reported on MegaDepth (the other benchmarks are untouched).  The index files are read by ScenePairs below (the repo's
class as it is does not load under this NumPy).  Evaluation afterwards:
tools/run_bench.py --methods eloftr eloftr_rollft eloftr_ft with EGOMATCH_ELOFTR_ROLLFT / EGOMATCH_ELOFTR_FT pointing at
checkpoint_final.pt (egomatch/bench/matchers.py).

Files under --out: args.json, log.jsonl (every --log-every steps), checkpoint_step<N>.pt (the last two are kept),
checkpoint_final.pt.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("EGOMATCH_REPOS", "J:/ego_feature_matching/repos")) / "EfficientLoFTR"
for _p in (str(REPO), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# MegaDepth-1500 as this repository reads it (the RoMa release, five index files): LoFTR's test AND validation sub-scenes of
# scenes 0015 / 0022, and 0022_0.5_0.7 (which is in LoFTR's training list).  None of their images may be fine-tuned on.
HELD_OUT = ("0015_0.1_0.3", "0022_0.1_0.3", "0015_0.3_0.5", "0022_0.3_0.5", "0022_0.5_0.7")


# ---------------------------------------------------------------------------------------------- the roll
def roll_theta(K, H, W, deg):
    """The 2 x 3 sampling grid of a rotation of an H x W raster about the principal point of ``K`` by ``deg`` degrees:
    what cv2.warpAffine(image, roll_matrix(K, deg)[0]) does, i.e. the benchmark's roll."""
    K = np.asarray(K, np.float64)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    A = K @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.linalg.inv(K)          # image 1 -> rolled image
    D = np.array([[2.0 / W, 0.0, 1.0 / W - 1.0], [0.0, 2.0 / H, 1.0 / H - 1.0], [0.0, 0.0, 1.0]])   # pixel -> normalised
    return torch.tensor((D @ np.linalg.inv(A) @ np.linalg.inv(D))[:2], dtype=torch.float32)      # align_corners=False


def roll_tensor(x, K, deg, nearest=False):
    """Roll every sample of x (N, C, H, W) about its own principal point; outside: zeros."""
    N, C, H, W = x.shape
    theta = torch.stack([roll_theta(K[b], H, W, float(deg[b])) for b in range(N)]).to(x.device)
    grid = F.affine_grid(theta, (N, C, H, W), align_corners=False)
    return F.grid_sample(x.float(), grid, mode="nearest" if nearest else "bilinear", padding_mode="zeros",
                         align_corners=False).to(x.dtype)


def roll_pair_batch(data, prob, lo, hi, gen):
    """The benchmark's roll on a training batch (in place): image1, mask1, depth1, T_0to1 / T_1to0.  Returns how many
    pairs were rolled."""
    N = data["image1"].shape[0]
    on = torch.rand(N, generator=gen) < prob
    mag = torch.rand(N, generator=gen) * (hi - lo) + lo
    sgn = torch.where(torch.rand(N, generator=gen) < 0.5, -1.0, 1.0)
    deg = torch.where(on, sgn * mag, torch.zeros(N))
    keep = deg != 0
    rolled = int(keep.sum())
    if rolled == 0:
        return 0
    idx = torch.nonzero(keep).flatten().numpy()
    K = data["K1"].double().cpu().numpy()[idx]
    scale = data["scale1"].double().cpu().numpy()[idx]                              # [w / w_new, h / h_new]: original / resized
    _, _, H, W = data["image1"].shape
    K_img = K.copy()
    K_img[:, 0] /= scale[:, 0:1]                                                    # intrinsics of the resized image
    K_img[:, 1] /= scale[:, 1:2]
    data["image1"][keep] = roll_tensor(data["image1"][keep], K_img, deg[idx])
    if "mask1" in data:
        Hc, Wc = data["mask1"].shape[-2:]
        K_c = K_img * np.array([[Wc / W], [Hc / H], [1.0]])                         # the coarse raster (1 / 8)
        m = roll_tensor(data["mask1"][keep][:, None].float(), K_c, deg[idx], nearest=True)[:, 0]
        data["mask1"][keep] = m > 0.99
    data["depth1"][keep] = roll_tensor(data["depth1"][keep][:, None], K, deg[idx], nearest=True)[:, 0]   # original raster
    for b, theta in zip(idx.tolist(), deg[idx].tolist()):
        c, s = math.cos(math.radians(float(theta))), math.sin(math.radians(float(theta)))
        Rz = torch.eye(4, dtype=data["T_0to1"].dtype, device=data["T_0to1"].device)
        Rz[0, 0], Rz[0, 1], Rz[1, 0], Rz[1, 1] = c, -s, s, c                        # X_1' = Rz X_1: the rolled camera
        data["T_0to1"][b] = Rz @ data["T_0to1"][b]
        data["T_1to0"][b] = torch.linalg.inv(data["T_0to1"][b])
    return rolled


def selftest():
    """The torch roll against egomatch.bench.arms.roll_pair on a synthetic pair (smooth ramps: white noise would only
    measure the two bilinear samplers' last-digit differences).  Both signs are compared; the pose tells which one was drawn."""
    from egomatch.bench import arms as A
    from egomatch.bench.pairs import Pair
    h, w = 96, 128
    K = np.array([[90.0, 0.0, 71.0], [0.0, 88.0, 41.0], [0.0, 0.0, 1.0]])           # the principal point off the centre
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    image1 = np.stack([xx * 2, yy * 2, xx + yy], -1)
    depth1 = 1.0 + xx / 8 + yy / 16
    T = np.eye(4)
    T[:3, :3] = np.array([[0.98, -0.1, 0.15], [0.1, 0.99, 0.05], [-0.155, -0.035, 0.987]])
    T[:3, 3] = [0.2, -0.1, 0.05]
    worst = {"image": 0.0, "depth_bad": 0.0, "pose": 0.0}
    for deg in (30.0, 60.0, 90.0, 135.0, 180.0, 45.0):
        refs = {s: A.roll_pair(Pair(None, image1.copy(), None, K, T, None, depth1.copy()), s) for s in (deg, -deg)}
        data = {"image1": torch.from_numpy(image1.copy()).permute(2, 0, 1)[None].float(),
                "depth1": torch.from_numpy(depth1.copy())[None],                 # the batch roll works in place: copies
                "K1": torch.tensor(K)[None], "scale1": torch.ones(1, 2), "T_0to1": torch.tensor(T)[None],
                "T_1to0": torch.tensor(np.linalg.inv(T))[None]}
        assert roll_pair_batch(data, 1.0, deg, deg, torch.Generator().manual_seed(0)) == 1
        got, got_d = data["image1"][0].permute(1, 2, 0).numpy(), data["depth1"][0].numpy()
        r, d_T = None, None
        for signed in (deg, -deg):
            r = refs[signed]
            d_T = float(np.abs(r.T_0to1 - data["T_0to1"][0].numpy()).max())        # exact: tells the sign
            if d_T < 1e-5:
                break
        inside = (r.image1.sum(-1) > 0) & (got.sum(-1) > 0)
        d_img = float(np.abs(r.image1 - got)[inside].mean())                          # of 255, ramps of slope 2 / 8 per pixel
        d_dep = float((np.abs(r.depth1 - got_d)[inside] > 0.2).mean())                # more than two nearest steps off
        for k, v in (("image", d_img), ("depth_bad", d_dep), ("pose", d_T)):
            worst[k] = max(worst[k], v)
        print(f"roll {deg:6.1f}: image mean abs diff inside {d_img:.4f} (of 255), depth pixels off {100 * d_dep:.2f} %, "
              f"pose max abs diff {d_T:.2e}")
    ok = worst["image"] < 0.5 and worst["depth_bad"] < 0.05 and worst["pose"] < 1e-4
    print("selftest:", "PASS" if ok else "FAIL", worst)
    return ok


# ---------------------------------------------------------------------------------------------- training
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--data", choices=["megadepth"], default="megadepth")
    p.add_argument("--root", help="MegaDepth training root (the image / depth paths of the indices are relative to it)")
    p.add_argument("--index", help="directory of the LoFTR scene indices (<scene>.npz)")
    p.add_argument("--ckpt", help="the released EfficientLoFTR checkpoint to start from")
    p.add_argument("--min-overlap", type=float, default=0.0)
    p.add_argument("--roll-prob", type=float, default=0.5)
    p.add_argument("--roll-min", type=float, default=20.0)
    p.add_argument("--roll-max", type=float, default=180.0)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--img-resize", type=int, default=832)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--ckpt-every", type=int, default=2000)
    p.add_argument("--accum", type=int, default=1, help="micro-batches of --batch per optimizer update (the effective batch)")
    p.add_argument("--flash", action="store_true", help="PyTorch's scaled-dot-product attention instead of the explicit attention "
                    "matrices (the repo switches it off only to reproduce its timing): the same attention, less memory")
    p.add_argument("--max-steps-now", type=int, default=None, help="stop after this many further steps (a smoke test)")
    p.add_argument("--resume", default=None)
    p.add_argument("--device", default="cuda", help="cpu only for a smoke test without a card (float32, slow)")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    assert a.out and a.root and a.index and a.ckpt, "--root, --index, --ckpt and --out are needed"

    from loguru import logger
    from src.config.default import get_cfg_defaults
    from src.datasets.megadepth import MegaDepthDataset
    from src.loftr import LoFTR
    from src.loftr.utils.supervision import compute_supervision_coarse, compute_supervision_fine
    from src.losses.loftr_loss import LoFTRLoss
    from src.utils.misc import lower_config

    class ScenePairs(MegaDepthDataset):
        """The repo's MegaDepthDataset with the state its __init__ builds, except that the index file is read into a dict:
        that __init__ deletes 'pair_infos' from the NpzFile, which this NumPy does not allow (2026-12-11).  The item is the
        repo's."""

        def __init__(self, root_dir, npz_path, min_overlap_score=0.0, img_resize=None, df=None, img_padding=False,
                     depth_padding=False, coarse_scale=0.125):
            torch.utils.data.Dataset.__init__(self)
            self.root_dir, self.mode = root_dir, "train"
            self.scene_id = os.path.basename(npz_path).split(".")[0]
            with np.load(npz_path, allow_pickle=True) as z:
                self.scene_info = {k: z[k] for k in z.files}
            self.pair_infos = [p for p in self.scene_info["pair_infos"].copy() if p[1] > min_overlap_score]
            self.img_resize, self.df, self.img_padding = img_resize, df, img_padding
            self.depth_max_size = 2000 if depth_padding else None
            self.augment_fn, self.coarse_scale, self.fp16 = None, coarse_scale, False

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device(a.device)
    on_cuda = dev.type == "cuda"
    if on_cuda:
        torch.backends.cudnn.benchmark = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # the upper-case config of the repo's training (train.py: the default + eloftr_full.py).  Its PL_LoFTR hands the LOWERED
    # copy to the model and the loss and the upper-case one to the supervision; the benchmark builds the model from the
    # lowered full_default_cfg alone (src/loftr/utils/full_config.py), which has no loss settings.
    config = get_cfg_defaults()
    config.merge_from_file(str(REPO / "configs" / "loftr" / "eloftr_full.py"))
    config.LOFTR.COARSE.NPE = [a.img_resize] * 4          # train.py: 832 on MegaDepth
    config.LOFTR.MP = True
    if a.flash:
        config.LOFTR.COARSE.NO_FLASH = False
    _config = lower_config(config)
    logger.remove()
    logger.add(str(out / "train.log"))

    scenes = sorted(f for f in os.listdir(a.index) if f.endswith(".npz") and f[:-4] not in HELD_OUT)
    assert scenes, f"no scene index under {a.index}"
    import src.datasets.megadepth as megadepth_module

    def read_depth_npy(path, pad_to=None):
        """The repo's read_megadepth_depth for a copy whose depth is a .npy (float16, <= 0 invalid; tools/prep_megadepth_repack.py)
        instead of LoFTR's HDF5: same padding at the bottom right, same float tensor."""
        depth = np.load(path).astype(np.float32)
        if pad_to is not None:                            # an int pads to a square, as the repo's pad_bottom_right does
            h, w = (pad_to, pad_to) if isinstance(pad_to, int) else pad_to
            depth = np.pad(depth, ((0, h - depth.shape[0]), (0, w - depth.shape[1])))
        return torch.from_numpy(depth).float()

    with np.load(os.path.join(a.index, scenes[0]), allow_pickle=True) as z:
        first_depth = str(z["depth_paths"][0])
    if first_depth.endswith(".npy"):                     # the item of the repo reads the depth through this name
        megadepth_module.read_megadepth_depth = read_depth_npy
        print(f"depth files are .npy (e.g. {first_depth}): read with numpy instead of h5py", flush=True)
    datasets = [ScenePairs(a.root, os.path.join(a.index, s), min_overlap_score=a.min_overlap, img_resize=a.img_resize, df=8,
                           img_padding=True, depth_padding=True, coarse_scale=0.125) for s in scenes]
    sizes, cum = [len(d) for d in datasets], np.cumsum([0] + [len(d) for d in datasets])

    class Pairs(torch.utils.data.Dataset):
        """Every training pair of every scene, flat."""

        def __len__(self):
            return int(cum[-1])

        def __getitem__(self, i):
            j = int(np.searchsorted(cum, i, side="right")) - 1
            return datasets[j][i - int(cum[j])]

    model = LoFTR(config=_config["loftr"])
    sd = torch.load(a.ckpt, map_location="cpu")["state_dict"]
    model.load_state_dict({(k[len("matcher."):] if k.startswith("matcher.") else k): v for k, v in sd.items()})
    model = model.train().to(dev)
    loss_fn = LoFTRLoss(_config).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=on_cuda)
    gen = torch.Generator().manual_seed(a.seed)

    loader = torch.utils.data.DataLoader(
        Pairs(), batch_size=a.batch, shuffle=True, num_workers=a.workers, pin_memory=True, drop_last=True,
        persistent_workers=a.workers > 0, prefetch_factor=(2 if a.workers else None),
        worker_init_fn=lambda w: np.random.seed((torch.initial_seed() + w) % 2**31))

    step = 0
    if a.resume and Path(a.resume).is_file():
        ck = torch.load(a.resume, map_location="cpu")
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        gen.set_state(ck["generator"])
        step = int(ck["step"])
        print(f"resumed from {a.resume} at step {step}", flush=True)
    end = a.steps if a.max_steps_now is None else min(a.steps, step + a.max_steps_now)

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        return 0.5 * a.lr * (1.0 + math.cos(math.pi * min(1.0, (s - a.warmup) / max(1, a.steps - a.warmup))))

    def save(path, s):
        torch.save({"state_dict": model.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                    "generator": gen.get_state(), "step": s, "args": vars(a), "scenes": scenes,
                    "config": config.dump()}, path)

    (out / "args.json").write_text(json.dumps(vars(a) | {"scenes": scenes, "pairs": int(cum[-1])}, indent=1), encoding="utf-8")
    print(f"{len(scenes)} training scenes, {int(cum[-1])} pairs (held out: {' '.join(HELD_OUT)}); device {dev}; roll with probability "
          f"{a.roll_prob}, {a.roll_min}-{a.roll_max} degrees; steps {step}..{end} of {a.steps}, batch {a.batch} x accum {a.accum}, lr {a.lr}",
          flush=True)
    it, window, t_window, t_all = iter(loader), [], time.time(), time.time()
    while step < end:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        ls, rolled = {}, 0
        for _ in range(a.accum):                           # --accum micro-batches make one update: an effective batch of accum x batch
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            batch = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            with torch.no_grad():
                rolled += roll_pair_batch(batch, a.roll_prob, a.roll_min, a.roll_max, gen)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=on_cuda):
                with torch.autocast(dev.type, enabled=False):
                    compute_supervision_coarse(batch, config)
                # the model gets no padding masks: ELoFTR's training crops the features of every sample to its valid RECTANGLE
                # (src/loftr/loftr_module/linear_attention.py crop_feature / pad_feature), which a rolled image has not -- with a
                # rolled mask the padding back raises a shape error (2026-12-11, CPU smoke).  Both arms therefore attend to the whole
                # padded image, as at inference; the supervision still ignores the padded and the rolled-away pixels (the masks
                # stay in the batch for it).
                masks = (batch.pop("mask0", None), batch.pop("mask1", None))
                model(batch)
                for key, value in zip(("mask0", "mask1"), masks):
                    if value is not None:
                        batch[key] = value
                with torch.autocast(dev.type, enabled=False):
                    compute_supervision_fine(batch, config)
                loss_fn(batch)
            scaler.scale(batch["loss"] / a.accum).backward()
            for key, value in batch["loss_scalars"].items():
                if not key.startswith("scaled_"):
                    ls[key] = ls.get(key, 0.0) + float(value) / a.accum
        scaler.step(opt)
        scaler.update()
        step += 1
        pairs_per_update = a.batch * a.accum
        window.append((ls["loss"], ls.get("loss_c", float("nan")), ls.get("loss_f", float("nan")), ls.get("loss_l", float("nan")), rolled))
        if step % a.log_every == 0 or step == end:
            m = np.nanmean(np.asarray(window, float), axis=0)
            rec = {"step": step, "lr": lr_at(step), "loss": m[0], "loss_c": m[1], "loss_f": m[2], "loss_l": m[3],
                   "rolled": m[4] / pairs_per_update, "pairs_per_s": pairs_per_update * len(window) / max(1e-6, time.time() - t_window),
                   "minutes": (time.time() - t_all) / 60,
                   "gpu_gib": torch.cuda.max_memory_allocated() / 2**30 if on_cuda else 0.0,
                   "gpu_reserved_gib": torch.cuda.max_memory_reserved() / 2**30 if on_cuda else 0.0}
            with open(out / "log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
            window, t_window = [], time.time()
        if step % a.ckpt_every == 0 or step == end:
            save(out / f"checkpoint_step{step:06d}.pt", step)
            for old in sorted(out.glob("checkpoint_step*.pt"))[:-2]:
                old.unlink()
    save(out / "checkpoint_final.pt", step)
    print(f"done: step {step} -> {out / 'checkpoint_final.pt'}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
