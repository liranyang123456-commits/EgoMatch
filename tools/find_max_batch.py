"""Fill the GPU: find the largest training batch size of EpiHDec that fits a memory budget, then pick the fastest.

    python tools/find_max_batch.py --height 512 --width 640 --amp bf16 --headroom 0.10
    python tools/find_max_batch.py ... --out runs/s1/batch.yaml     # then: --batch from that file

How it works: real training steps (forward, losses, backward, AdamW) on synthetic rigid-plane pairs whose
geometry is exact, with a geometric sweep of the batch size until the peak allocated memory exceeds
``total * (1 - headroom)`` or the GPU runs out.  The largest sizes that fit are then timed and the best
throughput (pairs/s) is reported.  Memory grows linearly with the batch, so the sweep is short.

The synthetic pairs are only used to measure memory and speed; they say nothing about model quality.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomatch.decoupler import EpiHDec  # noqa: E402
from egomatch.losses import decoupler_losses, make_targets  # noqa: E402
from egomatch.synthetic import synthetic_batch  # noqa: E402


def measure(batch_size, height, width, amp_dtype, arch, weights_dir, unfreeze, steps):
    """Peak allocated GiB and pairs/s of ``steps`` real training steps. Returns None on OOM."""
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = EpiHDec(arch, pretrained=weights_dir is not None, unfreeze_dino_blocks=unfreeze, weights_dir=weights_dir).to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    batch = synthetic_batch(batch_size, height, width, device, seed=0)
    targets = make_targets(batch)
    try:
        for index in range(steps + 1):
            if index == 1:
                torch.cuda.synchronize()
                start = time.time()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                outputs = model(batch["image0"], batch["image1"], batch["K0"], K_target=batch["K1"],
                                valid_a=batch["valid0"], valid_b=batch["valid1"])
            losses = decoupler_losses(outputs, targets)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            del outputs, losses
        torch.cuda.synchronize()
        times = (time.time() - start) / steps
        return {"peak_gib": torch.cuda.max_memory_allocated() / 2**30, "pairs_per_s": batch_size / times}
    except torch.cuda.OutOfMemoryError:
        return None
    finally:
        del model, optimizer, batch, targets
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp32"])
    parser.add_argument("--arch", default="dinov2_b")
    parser.add_argument("--weights-dir", default=None, help="DINOv2 weights directory (random init if omitted)")
    parser.add_argument("--unfreeze-dino-blocks", type=int, default=2)
    parser.add_argument("--headroom", type=float, default=0.10, help="fraction of the GPU kept free")
    parser.add_argument("--min-batch", type=int, default=1)
    parser.add_argument("--max-batch", type=int, default=256)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    budget = total * (1.0 - args.headroom)
    dtype = None
    if args.amp == "bf16" or (args.amp == "auto" and torch.cuda.is_bf16_supported()):
        dtype = torch.bfloat16
    print(f"GPU: {torch.cuda.get_device_name(0)}, {total:.1f} GiB, budget {budget:.1f} GiB, amp={dtype or 'fp32'}, "
          f"{args.height}x{args.width}, arch={args.arch}, unfreeze={args.unfreeze_dino_blocks}")

    sizes, size = [], args.min_batch
    while size <= args.max_batch:
        sizes.append(size)
        size *= 2
    results, first_failure = {}, None
    for size in sizes:                                       # geometric climb
        result = measure(size, args.height, args.width, dtype, args.arch, args.weights_dir, args.unfreeze_dino_blocks, args.steps)
        print(f"  batch {size:4d}: " + ("OOM" if result is None else f"peak {result['peak_gib']:6.2f} GiB  {result['pairs_per_s']:6.1f} pairs/s"), flush=True)
        if result is None or result["peak_gib"] > budget:
            first_failure = size
            break
        results[size] = result
    if not results:
        print("even the smallest batch does not fit: reduce the image size")
        return
    # Refine between the last fit and the first failure (memory is linear in the batch).
    low, high = max(results), first_failure
    while high is not None and high - low > max(1, low // 8):
        mid = (low + high) // 2
        result = measure(mid, args.height, args.width, dtype, args.arch, args.weights_dir, args.unfreeze_dino_blocks, args.steps)
        ok = result is not None and result["peak_gib"] <= budget
        print(f"  batch {mid:4d}: " + (f"peak {result['peak_gib']:6.2f} GiB  {result['pairs_per_s']:6.1f} pairs/s" if ok else "OOM / over budget"), flush=True)
        if ok:
            results[mid] = result
            low = mid
        else:
            high = mid
    candidates = sorted(results)[-3:]
    best = max(candidates, key=lambda s: results[s]["pairs_per_s"])
    largest = max(results)
    per_pair = results[largest]["peak_gib"] / largest
    print(f"\nper-pair memory ~{per_pair:.3f} GiB at this size | largest batch within budget: {largest} "
          f"({results[largest]['peak_gib']:.1f} GiB, {100 * results[largest]['peak_gib'] / total:.0f}% of the GPU) | "
          f"fastest: {best} ({results[best]['pairs_per_s']:.1f} pairs/s)")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(f"batch: {largest}\nbatch_fastest: {best}\npeak_gib: {results[largest]['peak_gib']:.3f}\n"
                            f"pairs_per_s: {results[best]['pairs_per_s']:.3f}\nper_pair_gib: {per_pair:.3f}\nheight: {args.height}\nwidth: {args.width}\n"
                            f"amp: {dtype or 'fp32'}\narch: {args.arch}\nunfreeze_dino_blocks: {args.unfreeze_dino_blocks}\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
