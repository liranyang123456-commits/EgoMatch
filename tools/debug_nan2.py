"""Second step of the NaN diagnosis: a saved batch + weights (tools/debug_nan.py --dump) are run again.

  1. joint forward / backward in the training precision, repeated: is the non-finite gradient deterministic?
  2. joint forward / backward in fp32: precision or data?
  3. backward of every loss term alone: which term produces it?
  4. the offending term under anomaly detection: which backward node produces the first non-finite value?

usage: python tools/debug_nan2.py --dump runs/debug_nan [--arch dinov2_b]
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from egomatch.decoupler import EpiHDec  # noqa: E402
from egomatch.losses import decoupler_losses, make_targets  # noqa: E402
from tools.debug_nan import finite, forward  # noqa: E402


def grad_report(model):
    bad = {}
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            g = p.grad.float()
            if not torch.isfinite(g).all():
                bad[name] = f"nan={int(torch.isnan(g).sum())} inf={int(torch.isinf(g).sum())} of {g.numel()} max|finite|={float(g[torch.isfinite(g)].abs().max()) if torch.isfinite(g).any() else 0:.3g}"
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="runs/debug_nan")
    ap.add_argument("--arch", default="dinov2_b")
    ap.add_argument("--unfreeze", type=int, default=2)
    ap.add_argument("--amp", default="bf16")
    args = ap.parse_args()
    dump = Path(args.dump)
    saved = torch.load(dump / "batch.pt", map_location="cpu", weights_only=False)
    batch = {k: v.cuda() for k, v in saved["batch"].items()}
    model = EpiHDec(args.arch, pretrained=False, unfreeze_dino_blocks=args.unfreeze).cuda().train()
    model.load_state_dict(torch.load(dump / "model.pt", map_location="cpu", weights_only=True))
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[args.amp]
    targets = make_targets(batch)

    def run(amp_dtype, part=None, repeat=0):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            outputs = forward(model, batch, targets, True)
        losses = decoupler_losses(outputs, targets, detach_parts=part is not None)
        total = losses["total"] if part is None else losses["parts"][part]
        total.backward()
        return grad_report(model), {k: float(v) for k, v in losses["parts"].items()}

    for r in range(3):
        bad, parts = run(dtype)
        print(f"[amp {args.amp}] joint repeat {r}: non-finite grads in {len(bad)} tensors", list(bad.items())[:3], flush=True)
    bad32, _ = run(None)
    print(f"[fp32] joint: non-finite grads in {len(bad32)} tensors", list(bad32.items())[:3], flush=True)
    # every loss term alone (autocast), graph retained between terms
    with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
        outputs = forward(model, batch, targets, True)
    losses = decoupler_losses(outputs, targets, detach_parts=False)
    for name, value in losses["parts"].items():
        model.zero_grad(set_to_none=True)
        try:
            value.backward(retain_graph=True)
        except RuntimeError as e:
            print(f"[term {name}] backward error: {e}")
            break
        bad = grad_report(model)
        if bad:
            print(f"[term {name}] -> non-finite grads in {len(bad)} tensors:", list(bad.items())[:4])
    # anomaly detection on the terms that were flagged (or all): find the node whose backward emits the first NaN
    for name, value in losses["parts"].items():
        model.zero_grad(set_to_none=True)
        try:
            with torch.autograd.detect_anomaly(check_nan=True):
                value.backward(retain_graph=True)
        except RuntimeError as e:
            print(f"\n[anomaly] term {name}: {str(e).splitlines()[0]}")
            lines = str(e).splitlines()
            print("\n".join(l for l in lines if "File" in l or "Error" in l)[:3000])
            break
    print("done")


if __name__ == "__main__":
    main()
