"""Find where a non-finite value first appears when EpiHDec is trained on real data.

Runs the training loop of train/train_decoupler.py (same sources, sampler, augmentation and seeds) and checks after
every step that the outputs, every loss term and every gradient are finite.  At the first offender the batch and the
model are kept, and the batch is analysed:
  * module hooks locate the first module whose forward output is not finite (autocast precision);
  * the same batch is run in fp32 to tell a precision problem from a degenerate sample;
  * every sample alone is run to find the offending one(s) and describe them.
The batch and the weights are saved to --dump for further analysis.

usage: python tools/debug_nan.py --data <specs...> --source-weights ... [--steps 400] [--batch 16] [--dump DIR]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from egomatch import data as D  # noqa: E402
from egomatch import geometry as G  # noqa: E402
from egomatch.data.augment import RollCamera  # noqa: E402
from egomatch.decoupler import EpiHDec  # noqa: E402
from egomatch.losses import decoupler_losses, make_targets  # noqa: E402
from train.train_decoupler import amp_dtype, parameter_groups, _worker_init  # noqa: E402


def finite(t):
    return bool(torch.isfinite(t).all()) if torch.is_tensor(t) else True


def first_nonfinite(t):
    t = t.detach()
    if t.numel() == 0 or finite(t):
        return ""
    bad = ~torch.isfinite(t)
    return f"nan={int(torch.isnan(t).sum())} inf={int(torch.isinf(t).sum())} of {t.numel()}"


def forward(model, batch, targets, teacher_on):
    teacher = teacher_valid = None
    if teacher_on:
        teacher = torch.where(targets["cell_valid"][..., None], targets["target_cells"], targets["cells"])
        teacher_valid = targets["cell_valid"]
    return model(batch["image0"], batch["image1"], batch["K0"], K_target=batch["K1"], valid_a=batch["valid0"],
                 valid_b=batch["valid1"], teacher_target=teacher, teacher_valid=teacher_valid)


def describe(batch, targets, i):
    src = int(batch["source"][i])
    fmean = lambda t: float(t.float().mean())  # noqa: E731
    return {"source": src, "valid0": fmean(batch["valid0"][i]), "valid1": fmean(batch["valid1"][i]),
            "valid_pose": float(targets["valid_pose"][i]), "valid_ego_frac": fmean(targets["valid_ego"][i]),
            "valid_obs_frac": fmean(targets["valid_observed"][i]),
            "ego_flow_nonfinite": first_nonfinite(targets["ego_flow"][i]), "t_gt": [float(v) for v in targets["t"][i]],
            "depth0_nonfinite": int((~torch.isfinite(batch["depth0"][i])).sum()),
            "depth0_max": float(batch["depth0"][i][torch.isfinite(batch["depth0"][i])].max()) if torch.isfinite(batch["depth0"][i]).any() else float("nan"),
            "depth0_pos_median": float(batch["depth0"][i][batch["depth0"][i] > 1e-6].median()) if (batch["depth0"][i] > 1e-6).any() else float("nan"),
            "unit": float(targets["unit"][i]),
            "R_gt": [[float(v) for v in row] for row in targets["R"][i]],
            "coarse_cells_valid": int(targets["cell_valid"][i].sum()), "fine_cells_valid": int(targets["cell_valid8"][i].sum()),
            "fine_cells_static": int(targets["cell_static8"][i].sum()),
            "rot_deg": float(G.rotation_error_deg(targets["R"][i:i + 1], torch.eye(3, device=targets["R"].device)[None])[0]),
            "roll_deg": float(targets["roll_deg"][i]), "t_norm": float(torch.linalg.vector_norm(targets["t"][i])),
            "depth0_valid_mean": float(batch["depth0"][i][batch["depth0"][i] > 0].mean()) if (batch["depth0"][i] > 0).any() else 0.0,
            "K0": [float(batch["K0"][i][0, 0]), float(batch["K0"][i][0, 2]), float(batch["K0"][i][1, 1]), float(batch["K0"][i][1, 2])]}


def analyse(model, batch, targets, dtype, dump):
    report = {}
    # 1. hooks: first module with a non-finite forward output, in the training precision
    order, bad = [], []
    hooks = []
    def hook(name):
        def fn(mod, inp, out):
            outs = out if isinstance(out, (tuple, list)) else (out,)
            for o in outs:
                if torch.is_tensor(o) and o.dtype.is_floating_point and not finite(o) and name not in bad:
                    bad.append(f"{name}: {first_nonfinite(o)}")
        return fn
    for name, mod in model.named_modules():
        hooks.append(mod.register_forward_hook(hook(name)))
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
        out = forward(model, batch, targets, True)
    for h in hooks:
        h.remove()
    report["first_nonfinite_modules_amp"] = bad[:8]
    report["outputs_nonfinite_amp"] = {k: first_nonfinite(v) for k, v in out.items() if torch.is_tensor(v) and not finite(v)}
    with torch.no_grad():
        out32 = forward(model, batch, targets, True)
    report["outputs_nonfinite_fp32"] = {k: first_nonfinite(v) for k, v in out32.items() if torch.is_tensor(v) and not finite(v)}
    del out, out32
    # 2. per sample, alone, in the training precision and in fp32 (forward + backward of the total loss)
    B = batch["image0"].shape[0]
    per = []
    for i in range(B):
        sub = {k: v[i:i + 1] for k, v in batch.items()}
        tsub = make_targets(sub)
        row = describe(batch, targets, i)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            o = forward(model, sub, tsub, True)
        row["outputs_nonfinite_amp"] = {k: first_nonfinite(v) for k, v in o.items() if torch.is_tensor(v) and not finite(v)}
        l = decoupler_losses(o, tsub)
        row["loss_parts_amp"] = {k: float(v) for k, v in l["parts"].items()}
        row["loss_nonfinite_amp"] = [k for k, v in l["parts"].items() if not finite(v)]
        l["total"].backward()
        del o, l
        with torch.no_grad():
            o32 = forward(model, sub, tsub, True)
        row["outputs_nonfinite_fp32"] = {k: first_nonfinite(v) for k, v in o32.items() if torch.is_tensor(v) and not finite(v)}
        del o32
        per.append(row)
    grads_bad = {}
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None and not finite(p.grad):
            grads_bad[name] = first_nonfinite(p.grad)
    report["grads_nonfinite_amp"] = grads_bad
    report["per_sample"] = per
    Path(dump).mkdir(parents=True, exist_ok=True)
    torch.save({"batch": {k: v.cpu() for k, v in batch.items()}, "targets": {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in targets.items()}},
               Path(dump) / "batch.pt")
    torch.save(model.state_dict(), Path(dump) / "model.pt")
    (Path(dump) / "report.json").write_text(json.dumps(report, indent=1))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--source-weights", nargs="+", type=float, required=True)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--arch", default="dinov2_b")
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--unfreeze-dino-blocks", type=int, default=2)
    ap.add_argument("--amp", default="bf16")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--teacher-steps", type=int, default=10**9)
    ap.add_argument("--roll-prob", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--dump", default="runs/debug_nan")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dtype = amp_dtype(args.amp)
    train_sets = D.build_datasets(args.data, (args.height, args.width), RollCamera(args.roll_prob))
    mixed = D.MixedPairs(train_sets, args.source_weights)
    loader = torch.utils.data.DataLoader(mixed, batch_size=args.batch, sampler=mixed.sampler(), num_workers=args.workers,
                                         pin_memory=True, drop_last=True, persistent_workers=args.workers > 0, worker_init_fn=_worker_init)
    model = EpiHDec(args.arch, pretrained=True, unfreeze_dino_blocks=args.unfreeze_dino_blocks, weights_dir=args.weights_dir).cuda().train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameter_groups(model, args.lr, 0.1, 0.01))
    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / args.warmup))
    print(f"amp {dtype} | sources {[len(d) for d in train_sets]}", flush=True)
    t0 = time.time()
    for step, batch in enumerate(loader, 1):
        batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
        targets = make_targets(batch)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            outputs = forward(model, batch, targets, step <= args.teacher_steps)
        bad_out = {k: first_nonfinite(v) for k, v in outputs.items() if torch.is_tensor(v) and not finite(v)}
        losses = decoupler_losses(outputs, targets)
        bad_parts = [k for k, v in losses["parts"].items() if not finite(v)]
        del outputs
        losses["total"].backward()
        bad_grads = {n: first_nonfinite(p.grad) for n, p in model.named_parameters() if p.requires_grad and p.grad is not None and not finite(p.grad)}
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        if bad_out or bad_parts or bad_grads or not finite(norm) or step % 20 == 0:
            print(f"step {step:5d} | total {float(losses['total']):.3f} | |g| {float(norm):.2f} | rot {float(losses['metrics']['rot_err_deg']):.2f} | "
                  f"{time.time() - t0:.0f}s" + (f"  <-- NON-FINITE out={bad_out} parts={bad_parts} grads={list(bad_grads)[:6]}" if (bad_out or bad_parts or bad_grads or not finite(norm)) else ""), flush=True)
        if bad_out or bad_parts or bad_grads or not finite(norm):
            print("analysing the offending batch ...", flush=True)
            model.zero_grad(set_to_none=True)
            report = analyse(model, batch, targets, dtype, args.dump)
            print(json.dumps({k: v for k, v in report.items() if k != "per_sample"}, indent=1))
            for i, row in enumerate(report["per_sample"]):
                flag = row["outputs_nonfinite_amp"] or row["loss_nonfinite_amp"] or row["outputs_nonfinite_fp32"]
                print(f"  sample {i:2d} {'** BAD **' if flag else '':10s} src={row['source']} valid0={row['valid0']:.2f} coarse={row['coarse_cells_valid']:4d} "
                      f"fine={row['fine_cells_valid']:5d} static8={row['fine_cells_static']:5d} rot={row['rot_deg']:6.1f} roll={row['roll_deg']:7.1f} "
                      f"t={row['t_norm']:.3f} K={np.round(row['K0'], 1).tolist()}" + (f" amp_out={row['outputs_nonfinite_amp']} fp32_out={row['outputs_nonfinite_fp32']} loss={row['loss_nonfinite_amp']}" if flag else ""))
            return 0
        optimizer.step()
        sched.step()
        optimizer.zero_grad(set_to_none=True)
        if step >= args.steps:
            print(f"no non-finite value in {step} steps")
            return 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
