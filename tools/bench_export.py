"""Export benchmark pairs (optionally rolled) to files, so that a matcher living in ANOTHER virtual environment can
be run on exactly the pairs of a run (tools/run_bench.py) and its matches be evaluated by tools/bench_import.py.

    python tools/bench_export.py --bench scannet1500 --root <data>/scannet_1500 --step 5 --roll 0 60 --out <dir>

Writes <dir>/pairs.jsonl (one line per rolled pair: roll, index, name, tag, groups, files) and per pair
<dir>/<roll>/<index>_0.jpg, _1.jpg (JPEG q=95) and <index>.npz (K0, K1, T, depth0/1 float16, H_0to1) at the
working size of the benchmark.  Every file is written under a temporary name and renamed, so that a reader never
sees a partial file and two jobs exporting the same directory at once (the CPU lane and the light lane started
together) leave complete files.  Import in the main environment only (it uses egomatch.bench).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_bench import GROUPS, add_overlap_bin  # noqa: E402
from egomatch.bench import arms as A  # noqa: E402
from egomatch.bench.pairs import BENCHMARKS, load_pairs  # noqa: E402


def write_atomic(path, writer, suffix=""):
    """``writer(temporary file)`` and then a rename over ``path``."""
    tmp = f"{path}.{os.getpid()}.part{suffix}"
    writer(tmp)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", choices=sorted(BENCHMARKS), required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--size", type=int, nargs=2, default=None)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--max-pairs", type=int, default=None)
    p.add_argument("--split", default="v")
    p.add_argument("--sequences", nargs="*", default=None)
    p.add_argument("--strides", type=int, nargs="*", default=(10, 25, 45))
    p.add_argument("--per-stride", type=int, default=50)
    p.add_argument("--per-scene", type=int, default=None, help="7scenes / egodeform: pairs per scene (and version)")
    p.add_argument("--gaps", type=int, nargs=2, default=(30, 45), help="egodeform: frame gap range")
    p.add_argument("--roll", type=float, nargs="*", default=[0.0])
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=int(os.environ.get("EGOMATCH_LOAD_WORKERS", "32")))    # 4 next to a training run
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs(args.bench, args.root, args.size, args.step, args.max_pairs, args.workers,
                       split=args.split, sequences=args.sequences, strides=tuple(args.strides), per_stride=args.per_stride,
                       per_scene=args.per_scene, gaps=tuple(args.gaps))
    if not pairs:
        sys.exit("no pairs loaded")
    group_keys = GROUPS.get(args.bench, [])
    lines = []
    for roll in args.roll:
        folder = out / f"{roll:g}"
        folder.mkdir(exist_ok=True)
        for index, base in enumerate(pairs):
            add_overlap_bin(base.tag)
            pair = A.roll_pair(base, roll) if roll else base
            stem = folder / f"{index}"
            if not (stem.with_suffix(".npz").exists() and Path(f"{stem}_0.jpg").exists() and Path(f"{stem}_1.jpg").exists()):
                kw = {"K0": pair.K0, "K1": pair.K1, "T": pair.T_0to1, "H_0to1": pair.H_0to1,
                      "depth0": None if pair.depth0 is None else pair.depth0.astype(np.float16),
                      "depth1": None if pair.depth1 is None else pair.depth1.astype(np.float16),
                      "flow": None if pair.flow_0to1 is None else pair.flow_0to1.astype(np.float16),        # stored GT flow (EgoDeform)
                      "valid": None if pair.valid is None else pair.valid}
                write_atomic(f"{stem}_0.jpg", lambda f: cv2.imwrite(f, pair.image0[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95]), ".jpg")
                write_atomic(f"{stem}_1.jpg", lambda f: cv2.imwrite(f, pair.image1[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95]), ".jpg")
                write_atomic(f"{stem}.npz", lambda f: np.savez_compressed(f, **{k: (v if v is not None else np.zeros(0)) for k, v in kw.items()}),
                             ".npz")
            lines.append(json.dumps({"roll": roll, "index": index, "name": pair.name, "tag": pair.tag, "size": list(pair.shape),
                                     "groups": [f"{k}={pair.tag[k]}" for k in group_keys if k in pair.tag],
                                     "npz": f"{stem}.npz", "image0": f"{stem}_0.jpg", "image1": f"{stem}_1.jpg"}))
        print(f"roll {roll:g}: {len(pairs)} pairs written to {folder}", flush=True)
    write_atomic(out / "pairs.jsonl", lambda f: Path(f).write_text("\n".join(lines) + "\n"))
    meta = {"bench": args.bench, "size": list(pairs[0].shape), "pairs": len(pairs), "rolls": args.roll, "step": args.step,
            "max_pairs": args.max_pairs, "split": args.split, "sequences": args.sequences, "strides": args.strides,
            "per_stride": args.per_stride, "per_scene": args.per_scene, "root": args.root}
    write_atomic(out / "export_meta.json", lambda f: Path(f).write_text(json.dumps(meta, indent=1)))
    print("wrote", out / "pairs.jsonl", len(lines), "pairs")


if __name__ == "__main__":
    main()
