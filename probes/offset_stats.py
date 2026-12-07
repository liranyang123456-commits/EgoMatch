"""probes/offset_stats.py -- how far do the cells of a pair move?  If most training cells have their true position within
a cell or two of themselves, "the target is where the query is" is the best answer a matcher can give before it can match
content, and the matching loss drives it there (the diagnosis of 2026-12-05).  Per source, on unrolled pairs: the median
|offset| of the true target in cells of 16 px and the share of cells within 1 / 2 / 4 cells.  CPU only.
    python probes/offset_stats.py --data <training specs...> --held-out <held-out specs...> [--pairs 64]
"""
import argparse
import sys

sys.path.insert(0, "/data/coding/egomatch")
import numpy as np  # noqa: E402
import torch  # noqa: E402

import egomatch.data as D  # noqa: E402
from egomatch.losses import make_targets  # noqa: E402


def rows(specs, pairs, batch):
    out = []
    for spec, dataset in zip(specs, D.build_datasets(specs, (512, 640), None)):
        offs = []
        for start in range(0, min(pairs, len(dataset)), batch):
            items = [dataset[i] for i in range(start, min(start + batch, pairs, len(dataset)))]
            vt = make_targets(D.collate(items))
            valid = vt["cell_valid"] > 0.5
            offs.append(((vt["ego_target_cells"] - vt["cells"]) / 16.0)[valid].cpu().numpy())
        d = np.concatenate(offs)
        dx, dy = np.abs(d[:, 0]), np.abs(d[:, 1])
        out.append((spec.split(":")[0], len(d), float(np.median(dx)), float(np.median(dy)), float(np.median(np.hypot(d[:, 0], d[:, 1]))),
                    float(((dx <= 1) & (dy <= 1)).mean()), float(((dx <= 2) & (dy <= 2)).mean()), float(((dx <= 4) & (dy <= 4)).mean())))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="*", default=[])
    p.add_argument("--held-out", nargs="*", default=[])
    p.add_argument("--pairs", type=int, default=64)
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()
    print(f"{'source':16s} {'cells':>8s} {'med|dx|':>8s} {'med|dy|':>8s} {'med r':>6s} {'<=1 cell':>9s} {'<=2 cells':>10s} {'<=4 cells':>10s}"
          "   (cells of 16 px, unrolled pairs)")
    for row in rows(args.data, args.pairs, args.batch):
        print(f"{row[0]:16s} {row[1]:8d} {row[2]:8.1f} {row[3]:8.1f} {row[4]:6.1f} {100 * row[5]:8.1f}% {100 * row[6]:9.1f}% {100 * row[7]:9.1f}%")
    for row in rows(args.held_out, args.pairs, args.batch):
        print(f"{'held-out ' + row[0]:16s} {row[1]:8d} {row[2]:8.1f} {row[3]:8.1f} {row[4]:6.1f} {100 * row[5]:8.1f}% {100 * row[6]:9.1f}% {100 * row[7]:9.1f}%")


if __name__ == "__main__":
    main()
