"""Train EpiHDec, the matching-native ego-motion decoupler of EgoMatch.

Local smoke test (TUM only, RTX 2080 Ti, FP32, a few minutes):
    python train/train_decoupler.py --data tum:J:/ego_feature_matching/datasets/tum_rgbd/rgbd_dataset_freiburg1_desk \
        --height 256 --width 320 --batch 4 --steps 300 --val-every 150 --workers 4 --out runs/smoke_v2

Cloud (A100 80 GB): ``cloud/11_train_decoupler.sh`` probes the largest batch with ``tools/find_max_batch.py`` and
launches a single-stage run at 512x640 (no low-resolution pre-training stage: the trainable network is small).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomatch import data as D  # noqa: E402
from egomatch import geometry as G  # noqa: E402
from egomatch.data.augment import RollCamera  # noqa: E402
from egomatch.decoupler import EpiHDec, count_parameters  # noqa: E402
from egomatch.losses import decoupler_losses, make_targets  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True, help="name:/path[:key=value ...] per source")
    p.add_argument("--val-data", nargs="*", default=None)
    p.add_argument("--source-weights", nargs="*", type=float, default=None, help="sampling weight per --data entry")
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--batch", type=int, default=1, help="pairs per step (see tools/find_max_batch.py)")
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--dino-lr-scale", type=float, default=0.1, help="learning-rate scale of the fine-tuned ViT blocks")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--steps", type=int, default=100000, help="forward/backward passes; pairs seen = steps x batch")
    p.add_argument("--sched-steps", type=int, default=None,
                   help="length of the cosine schedule in passes (default: --steps); a short pilot can thus run under the schedule of a long run")
    p.add_argument("--warmup", type=int, default=2000, help="optimizer updates (one per --accum passes)")
    p.add_argument("--arch", default="dinov2_b", choices=["dinov2_s", "dinov2_b", "dinov2_l", "none"])
    p.add_argument("--weights-dir", default=None, help="directory holding dinov2_*_pretrain.pth (see cloud/00_bootstrap.sh)")
    p.add_argument("--unfreeze-dino-blocks", type=int, default=2)
    p.add_argument("--coarse-layers", type=int, default=4)
    p.add_argument("--ray-bins", type=int, default=16,
                   help="parallax hypotheses per epipolar ray of the sweep head (plus the homography anchor)")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp32"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--prefetch-factor", type=int, default=2,
                   help="batches every loader worker keeps ready in shared memory: workers x prefetch_factor x ~1.4 GB "
                        "(batch 64 at 512x640) stay resident for the whole run, so keep their product within the RAM budget")
    p.add_argument("--roll-prob", type=float, default=0.5, help="probability of a large camera roll per image")
    p.add_argument("--min-scale", type=float, default=1.0,
                   help="camera view augmentation: every training image is shrunk by a scale drawn uniform in log between "
                        "min_scale and 1 about the principal point and placed anywhere in the canvas, with exact ground truth "
                        "(1 = the roll alone).  Without it the coarse matcher learns that the target lies where the query is: "
                        "the cells of the simulation pairs move 0.1 cells in median")
    p.add_argument("--loss-reduction", default="pair", choices=["pair", "cell"],
                   help="how the per-cell losses are reduced: 'pair' = every pair counts once whatever its number of valid cells "
                        "(default since 2026-12-05: with 'cell' the static simulation pairs carried most of the coarse loss and "
                        "the coarse matcher learned only them); 'cell' = a mean over all valid cells of the batch (first design)")
    p.add_argument("--coarse-columns", default="all", choices=["all", "supervised"],
                   help="which cells of A compete in the column softmax of the coarse loss: 'all' (before 2026-12-06) or only "
                        "'supervised' = the cells the loss supervises (the moving, valid ones)")
    p.add_argument("--token-detach", action="store_true",
                   help="with the local / self read-out: the geometry token's heads train the association blocks only, not the "
                        "encoder, so that the matching loss is the only loss that trains the encoder")
    p.add_argument("--coarse-min-motion", type=float, default=0.0,
                   help="cells whose true target lies closer than this many cells to the query get no coarse matching loss "
                        "(0 = every valid cell, the behaviour before 2026-12-05 22:20: the answer 'the target is where the "
                        "query is' is free to learn from the position the tokens carry, and every coarse matcher of the "
                        "pilots p0-p10 stopped there)")
    p.add_argument("--straight-roll-max", type=float, default=None,
                   help="pairs whose relative roll reaches this many degrees get no matching or geometry loss (they are de-rolled "
                        "first at test time); only the roll head learns from them.  Default: every pair everywhere.")
    p.add_argument("--teacher-steps", type=int, default=3000, help="ground-truth coarse targets in the geometry solvers, in passes")
    p.add_argument("--flow-mode", default="soft", choices=["soft", "argmax"],
                   help="how the coarse matcher reads its matches off the similarity: the confidence-weighted mean of all "
                        "cells (soft: it points to the image centre while the similarity is flat) or the row maximum")
    p.add_argument("--learn-scale", action="store_true", help="learn the temperature of the coarse cosine similarity (start 0.1)")
    p.add_argument("--sweep-detach", default="none", choices=["none", "context", "all"],
                   help="what the sweep head's losses (flow, ray, variance) may train: everything (none), not the coarse "
                        "matcher through its context map (context), not through the geometry token either (all)")
    p.add_argument("--readout", default="self", choices=["self", "cross", "local"],
                   help="where the coarse similarity is read off: 'self' = tokens of self-attention within each image only, the "
                        "inter-view blocks and the geometry token follow (the inter-view attention before the read-off let the "
                        "matcher answer 'the target is where the query is'); 'cross' = the first design, for its checkpoints")
    p.add_argument("--lr-new", type=float, default=None, help="learning rate of the new modules, the matcher and the sweep head (default: --lr)")
    p.add_argument("--fine-along", type=int, default=0,
                   help="S3: samples of the second pass of the sweep head along the epipolar ray, centred on the first estimate (0 = off)")
    p.add_argument("--fine-reach", type=float, default=1.5, help="S3: half-window of the second pass in spacings of the first-pass hypotheses")
    p.add_argument("--fine-prior", type=float, default=2.0, help="S3: weight of the second pass's Gaussian prior on the first estimate")
    p.add_argument("--subcell", type=int, default=0, help="S3: sub-cell read-out of the coarse matches, window size (0 = off)")
    p.add_argument("--refine-detach", action="store_true", help="S3: the sub-cell read-out reads the 1/8 features detached")
    p.add_argument("--init-from", type=Path, default=None,
                   help="start from the weights of a checkpoint (parameters the model adds keep their init); the step, the optimizer "
                        "and the schedule start fresh -- unlike --resume")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--val-every", type=int, default=2000, help="passes")
    p.add_argument("--val-batches", type=int, default=32)
    p.add_argument("--ckpt-every", type=int, default=1000, help="passes")
    p.add_argument("--keep-every", type=int, default=0,
                   help="keep every N-th checkpoint for good (training-budget ablations), 0 = only the last three")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", type=Path, default=None)
    return p.parse_args()


def amp_dtype(mode: str):
    if mode == "fp32":
        return None
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    # fp16 overflows where the FP32 geometry layer hands gradients back to half-precision tokens.
    return None if mode == "auto" else torch.float16


def lr_lambda_factory(args):
    """The scheduler is stepped once per optimizer update, so its clock counts updates, not passes."""
    updates = max(1, ((args.sched_steps or args.steps) + args.accum - 1) // args.accum)

    def lambda_(step):
        if step < args.warmup:
            return (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, updates - args.warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return lambda_


def parameter_groups(model, lr, dino_scale, weight_decay, new_lr=None):
    """Fine-tuned ViT blocks get their own (smaller) learning rate; norms, biases and tokens no weight decay.
    ``new_lr`` is the learning rate of everything but the ViT blocks (default ``lr``)."""
    new_lr = new_lr or lr
    dino, decay, no_decay = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("encoder.dino."):
            dino.append(param)
        elif param.dim() <= 1 or name.endswith("geo_token"):
            no_decay.append(param)
        else:
            decay.append(param)
    return [{"params": dino, "lr": lr * dino_scale, "weight_decay": weight_decay},
            {"params": decay, "lr": new_lr, "weight_decay": weight_decay},
            {"params": no_decay, "lr": new_lr, "weight_decay": 0.0}]


def _worker_init(worker_id: int):
    """Module level so that spawn-based loaders (Windows) can pickle it; seeds the roll augmentation per worker."""
    seed = (torch.initial_seed() + worker_id) % 2**31
    np.random.seed(seed)
    random.seed(seed)


def angle_between(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return torch.rad2deg(torch.arccos(torch.nn.functional.cosine_similarity(u, v, dim=1).clamp(-1.0, 1.0)))


@torch.no_grad()
def validate(model, val_loader, device, dtype, batches, batch_size):
    """Held-out accuracy of the decoupler (teacher forcing off)."""
    model.eval()
    rot, dir_err, roll_err, epe, gate, ray_acc, coarse, coarse_far = [], [], [], [], [], [], [], []
    epe_first, target = [], []                                       # S3: the sweep head's first pass, the targets the pose solver got
    per_source = {}                                   # held-out source id -> its rotation / roll errors and ego-flow EPE
    for index, vbatch in enumerate(val_loader):
        if index >= batches:
            break
        vbatch = {k: v.to(device) for k, v in vbatch.items()}
        vt = make_targets(vbatch)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            vo = model(vbatch["image0"], vbatch["image1"], vbatch["K0"], K_target=vbatch["K1"],
                       valid_a=vbatch["valid0"], valid_b=vbatch["valid1"])
        keep = vt["valid_pose"] > 0.5
        rot_t = G.rotation_error_deg(vt["R"], vo["rotation"])[keep]
        roll_t = ((model.roll(vo)[0] - vt["roll_deg"] + 180.0) % 360.0 - 180.0).abs()[keep]
        rot.append(rot_t)
        roll_err.append(roll_t)
        src = vbatch["source"].long() if "source" in vbatch else torch.zeros_like(keep, dtype=torch.long)
        for s in src[keep].unique().tolist():         # every held-out source on its own: one source may hide behind the others
            stat = per_source.setdefault(int(s), {"rot": [], "roll": []})
            stat["rot"].append(rot_t[src[keep] == s])
            stat["roll"].append(roll_t[src[keep] == s])
        gate.append(model.gate(vo)[keep])
        arg = vo["coarse_similarity"].argmax(dim=2)                      # the coarse matcher itself: its best cell against the truth
        err_c = torch.linalg.vector_norm(torch.gather(vo["coarse_pts"], 1, arg[..., None].expand(-1, -1, 2)) - vt["ego_target_cells"], dim=-1)
        cv = vt["cell_valid"]
        hit_c = (err_c < 16.0).float() * cv.float()
        coarse.append(torch.tensor([hit_c.sum().item(), cv.float().sum().item()], device=device))
        # the cells the coarse loss supervises when --coarse-min-motion is 4 (a bump around the query is never right there),
        # and every held-out source on its own: MegaDepth and ScanNet differ by 2 to 1
        far = cv & (torch.linalg.vector_norm(vt["ego_target_cells"] - vo["coarse_pts"], dim=-1) >= 4.0 * int(vt["stride"]))
        coarse_far.append(torch.tensor([(hit_c * far.float()).sum().item(), far.float().sum().item()], device=device))
        if "refine_targets" in vo:                      # within 8 / 4 px of the truth, over the static cells
            err_t = torch.linalg.vector_norm(vo["coarse_target"] - vt["ego_target_cells"], dim=-1)
            cs = vt["cell_static"].float()
            target.append(torch.tensor([((err_t < 8.0).float() * cs).sum().item(), ((err_t < 4.0).float() * cs).sum().item(),
                                        cs.sum().item()], device=device))
        for s in src.unique().tolist():
            of = (src == s).float()[:, None]
            per_source.setdefault(int(s), {"rot": [], "roll": []}).setdefault("coarse", []).append(
                torch.tensor([(hit_c * of).sum().item(), (cv.float() * of).sum().item()], device=device))
        base = keep & (torch.linalg.vector_norm(vt["t"], dim=1) > 0.02)
        if base.any():
            dir_err.append(angle_between(vo["translation"], vt["t"])[base])
        if vt["has_ego_pixels"].any():
            mask = vt["valid_ego"] & vt["has_ego_pixels"][:, None, None, None]      # (B, 1, 1, 1): no (B, B, H, W) broadcast
            dist = torch.linalg.vector_norm(vo["flow_ego"] - vt["ego_flow"], dim=1)                 # (B, H, W)
            epe.append(dist[:, None].expand_as(mask)[mask])
            if "flow_ego_coarse" in vo:
                epe_first.append(torch.linalg.vector_norm(vo["flow_ego_coarse"] - vt["ego_flow"], dim=1)[:, None].expand_as(mask)[mask])
            m = mask[:, 0]
            sample_epe = (dist * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp_min(1.0)              # mean over the pair's pixels
            for i in torch.nonzero(vt["has_ego_pixels"]).flatten().tolist():
                per_source.setdefault(int(src[i]), {"rot": [], "roll": []}).setdefault("epe", []).append(sample_epe[i:i + 1])
        dist2 = (vo["ray_targets"] - vt["ego_target_cells8"][:, None]).square().sum(-1)
        ok = vt["cell_static8"] & (dist2.min(dim=1).values < 16.0)
        pred = vo["ray_probs"].flatten(2).argmax(dim=1)
        ray_acc.append(torch.tensor([((pred == dist2.argmin(dim=1)).float() * ok.float()).sum().item(),     # the hypothesis nearest the target
                                     ok.float().sum().item()], device=device))
    model.train()
    cat = lambda v: torch.cat(v).float().cpu().numpy() if len(v) else np.array([np.nan])
    acc = torch.stack(ray_acc).sum(dim=0).cpu().numpy() if ray_acc else np.array([np.nan, 1.0])
    cac = torch.stack(coarse).sum(dim=0).cpu().numpy() if coarse else np.array([np.nan, 1.0])
    out = {"rot_err_deg": float(np.nanmedian(cat(rot))), "dir_err_deg": float(np.nanmedian(cat(dir_err))),
            "roll_err_deg": float(np.nanmedian(cat(roll_err))), "epe_ego": float(np.nanmean(cat(epe))),
            "gate": float(np.nanmean(cat(gate))), "ray_acc": float(acc[0] / max(acc[1], 1.0)),
            "coarse_acc16": float(cac[0] / max(cac[1], 1.0))}
    for s, stat in sorted(per_source.items()):
        out[f"rot_s{s}"], out[f"roll_s{s}"] = float(np.nanmedian(cat(stat["rot"]))), float(np.nanmedian(cat(stat["roll"])))
        if stat.get("epe"):
            out[f"epe_s{s}"] = float(np.nanmean(cat(stat["epe"])))
    caf = torch.stack(coarse_far).sum(dim=0).cpu().numpy() if coarse_far else np.array([np.nan, 1.0])
    out["far16"] = float(caf[0] / max(caf[1], 1.0))                    # appended last: the pilots' summaries index the keys before
    for s, stat in sorted(per_source.items()):
        if stat.get("coarse"):
            c = torch.stack(stat["coarse"]).sum(dim=0).cpu().numpy()
            out[f"c16_s{s}"] = float(c[0] / max(c[1], 1.0))
    if epe_first:
        out["epe_first"] = float(np.nanmean(cat(epe_first)))          # the sweep head's first pass against its second
    if target:
        t = torch.stack(target).sum(dim=0).cpu().numpy()
        out["target_acc8"], out["target_acc4"] = float(t[0] / max(t[2], 1.0)), float(t[1] / max(t[2], 1.0))
    return out


def main():
    args = parse_args()
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dtype = amp_dtype(args.amp)
    args.out.mkdir(parents=True, exist_ok=True)

    train_sets = D.build_datasets(args.data, (args.height, args.width), RollCamera(args.roll_prob, min_scale=args.min_scale))
    val_sets = D.build_datasets(args.val_data or args.data, (args.height, args.width), None)
    for name, dataset in zip(args.data, train_sets):
        print(f"train source {name}: {len(dataset)} pairs", flush=True)
    mixed = D.MixedPairs(train_sets, args.source_weights)
    loader = DataLoader(mixed, batch_size=args.batch, sampler=mixed.sampler(), num_workers=args.workers,
                        prefetch_factor=args.prefetch_factor if args.workers > 0 else None,
                        pin_memory=True, drop_last=True, persistent_workers=args.workers > 0, worker_init_fn=_worker_init)
    val_mixed = D.MixedPairs(val_sets)
    for i, (spec, dataset) in enumerate(zip(args.val_data or args.data, val_sets)):
        print(f"val source {i}: {spec}: {len(dataset)} pairs", flush=True)
    val_loader = DataLoader(val_mixed, batch_size=args.batch, sampler=val_mixed.interleave(), num_workers=0)

    state = None
    if args.resume is not None:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        # The matcher's flags are architecture: a resumed run takes them from the checkpoint, not from the command line.
        for flag, default in (("flow_mode", "soft"), ("learn_scale", False), ("sweep_detach", "none"), ("readout", "cross"), ("token_detach", False),
                              ("fine_along", 0), ("fine_reach", 1.5), ("fine_prior", 2.0),
                              ("subcell", 0), ("refine_detach", False)):
            setattr(args, flag, state["args"].get(flag, default))
    model = EpiHDec(args.arch, coarse_layers=args.coarse_layers, num_ray_bins=args.ray_bins,
                    pretrained=not args.no_pretrained,
                    unfreeze_dino_blocks=args.unfreeze_dino_blocks, weights_dir=args.weights_dir,
                    flow_mode=args.flow_mode, learn_scale=args.learn_scale, sweep_detach=args.sweep_detach,
                    readout=args.readout, token_detach=args.token_detach,
                    fine_along=args.fine_along, fine_reach=args.fine_reach, fine_prior=args.fine_prior, subcell=args.subcell,
                    refine_detach=args.refine_detach or None).to(device)
    print("EpiHDec:", count_parameters(model), "amp:", dtype or "fp32", f"| flow {args.flow_mode}, learn-scale {args.learn_scale}, "
          f"sweep-detach {args.sweep_detach}, readout {args.readout}, token detach {args.token_detach}, roll prob {args.roll_prob}, min scale {args.min_scale}, loss reduction {args.loss_reduction}, \
          coarse min motion {args.coarse_min_motion} cells, columns {args.coarse_columns}, \
          straight roll max {args.straight_roll_max}",
          flush=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameter_groups(model, args.lr, args.dino_lr_scale, args.weight_decay, args.lr_new))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda_factory(args))
    step = 0
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step = state["step"]
        print(f"resumed from {args.resume} at step {step}", flush=True)
    if args.init_from is not None and state is None:                 # a resumed run keeps its own weights
        init = torch.load(args.init_from, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(init["model"], strict=False)
        names = f" ({', '.join(missing[:3])} ...)" if missing else ""
        unused = f", {len(unexpected)} of the checkpoint not used" if unexpected else ""
        print(f"initialised from {args.init_from} (step {init['step']}): {len(missing)} parameters at their init{names}{unused}", flush=True)

    log_path = args.out / "log.jsonl"
    model.train()
    start = time.time()
    skipped = 0
    optimizer.zero_grad(set_to_none=True)

    def save_checkpoint():
        tmp = args.out / f"checkpoint_step{step:07d}.pt.tmp"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "step": step, "args": vars(args) | {"out": str(args.out), "resume": None}}, tmp)
        os.replace(tmp, args.out / f"checkpoint_step{step:07d}.pt")
        for old in sorted(args.out.glob("checkpoint_step*.pt"))[:-3]:
            milestone = int(old.stem[len("checkpoint_step"):])
            if args.keep_every and milestone % args.keep_every == 0:
                continue
            old.unlink(missing_ok=True)

    # One pass of the WeightedRandomSampler is one epoch: keep drawing epochs until the step budget is reached.
    while step < args.steps:
        for batch in loader:
            if step >= args.steps:
                break
            step += 1
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            targets = make_targets(batch)
            teacher = teacher_valid = None
            if step <= args.teacher_steps:
                teacher = torch.where(targets["cell_valid"][..., None], targets["target_cells"], targets["cells"])
                teacher_valid = targets["cell_valid"]
            with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                outputs = model(batch["image0"], batch["image1"], batch["K0"], K_target=batch["K1"],
                                valid_a=batch["valid0"], valid_b=batch["valid1"],
                                teacher_target=teacher, teacher_valid=teacher_valid)
            losses = decoupler_losses(outputs, targets, reduction=args.loss_reduction, min_motion_cells=args.coarse_min_motion,
                                                    straight_roll_max=args.straight_roll_max, coarse_columns=args.coarse_columns)
            del outputs
            # A degenerate sample must never reach the weights: skip the step, say so, go on.
            if not torch.isfinite(losses["total"]):
                skipped += 1
                print(f"WARNING step {step}: non-finite loss terms "
                      f"{[k for k, v in losses['parts'].items() if not torch.isfinite(v)]}, step skipped", flush=True)
                optimizer.zero_grad(set_to_none=True)
                continue
            (losses["total"] / args.accum).backward()
            if step % args.accum == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
                if torch.isfinite(grad_norm):
                    optimizer.step()
                    scheduler.step()
                else:
                    skipped += 1
                    print(f"WARNING step {step}: non-finite gradient norm, optimizer step skipped", flush=True)
                optimizer.zero_grad(set_to_none=True)
            else:
                grad_norm = torch.zeros((), device=device)
            if step % args.log_every == 0 or step == 1:
                m = losses["metrics"]
                record = {"step": step, "lr": scheduler.get_last_lr()[1],
                          "pairs_per_s": args.batch * args.log_every / max(time.time() - start, 1e-6),
                          "amp": str(dtype), "grad_norm_pre_clip": float(grad_norm),
                          **{f"loss/{k}": float(v) for k, v in losses["parts"].items()},
                          **{f"metric/{k}": float(v) for k, v in m.items()},
                          "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30}
                with open(log_path, "a") as f:
                    f.write(json.dumps(record) + "\n")
                print(f"step {step:6d} | total {float(losses['total']):.3f} | rot {float(m['rot_err_deg']):.2f} deg | "
                      f"dir {float(m['dir_err_deg']):.1f} deg | epe_ego {float(m['epe_ego']):.2f} px | "
                      f"coarse16 {float(m['coarse_acc16']):.3f} | ray_acc {float(m['ray_acc']):.3f} | gate {float(m['gate']):.2f} | "
                      f"|g| {float(grad_norm):.1f} | "
                      f"{record['pairs_per_s']:.1f} pairs/s | {record['peak_mem_gib']:.1f} GiB", flush=True)
                start = time.time()
            if step % args.val_every == 0 or step == args.steps:
                summary = validate(model, val_loader, device, dtype, args.val_batches, args.batch)
                print("VALIDATION step %d: " % step + " | ".join(f"{k} {v:.3f}" for k, v in summary.items()), flush=True)
                with open(log_path, "a") as f:
                    f.write(json.dumps({"step": step, **{f"val/{k}": float(v) for k, v in summary.items()}}) + "\n")
            if step % args.ckpt_every == 0 or step == args.steps:
                save_checkpoint()
    print(f"done: {step} steps, {skipped} skipped (non-finite loss or gradient)", flush=True)


if __name__ == "__main__":
    main()
