"""Does the MPI Sintel benchmark read correctly -- flow direction, occlusion convention, chaining over several frames?
(zcode, 2026-12-11; run once on every copy of the data, before any benchmark run on it)

    python tools/zcode_check_sintel.py --root <datasets>/sintel [--passes clean final] [--gaps 1 3] [--pairs 12]
                                        [--json out.json]

1. layout: sequences per pass, frames, flow / occlusion files (a flow file and an occlusion mask per frame except the last).
2. flow direction and validity: on sampled pairs the photometric error of image 1 warped to image 0 by the stored flow
   against the error without any warp, on the pixels the loader calls valid (occlusion mask 0, inside the next frame):
   the warp must clearly lower it.  The loader reads "occlusion mask == 0" as visible; that is tested by comparing with the
   error on the pixels the mask marks (they must be WORSE after the warp -- otherwise the convention is inverted).
3. chaining: the same on pairs several frames apart, where the loader chains the per-frame flows.
Exit status 1 when a check fails; --json keeps the numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomatch.bench import pairs as P  # noqa: E402


def photometrics(pair, occlusion_mask):
    """(mean error after the flow warp, mean error without warp, mean error after the warp where the mask marks pixels)."""
    gray = lambda im: cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)  # noqa: E731
    g0, g1 = gray(pair.image0), gray(pair.image1)
    h, w = g0.shape
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = gx + pair.flow_0to1[..., 0], gy + pair.flow_0to1[..., 1]
    warped = cv2.remap(g1, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    err = np.abs(g0 - warped)
    inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    valid, marked = pair.valid & inside, (occlusion_mask > 0) & inside
    e_valid = float(err[valid].mean()) if valid.sum() >= 200 else float("nan")
    e_marked = float(err[marked].mean()) if marked.sum() >= 200 else float("nan")
    return e_valid, float(np.abs(g0 - g1)[valid].mean()) if valid.sum() >= 200 else float("nan"), e_marked


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--passes", nargs="+", default=list(P.SINTEL_PASSES))
    p.add_argument("--gaps", type=int, nargs="+", default=[1, 3])
    p.add_argument("--pairs", type=int, default=12, help="pairs per pass and gap")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    report = {"root": a.root, "passes": {}}
    ok = True
    root_ = P.sintel_root(a.root)
    for pass_ in a.passes:
        scenes = P.sintel_scenes(a.root, pass_)
        if not scenes:
            print(f"FAIL: no sequence under {root_}/training/{pass_}")
            ok = False
            continue
        base = Path(root_, "training")
        flow_files = [q for q in (base / "flow").rglob("*.flo") if q.is_file() and not q.name.startswith("._")] if (base / "flow").is_dir() else []
        occ_dir = next((d for d in (base / f for f in P.SINTEL_OCCLUSION) if d.is_dir()), None)
        n_flow = len(flow_files)
        n_occ = len([q for q in occ_dir.rglob("*.png") if not q.name.startswith("._")]) if occ_dir else 0
        first = P._rgb(str(base / pass_ / scenes[0][0] / "frame_0001.png"))
        missing = [f"{s}_{k:04d}" for s, n in scenes for k in range(1, n)
                   if not Path(P._sintel_file(str(base), ("flow",), s, k, ".flo")).is_file()
                   or not Path(P._sintel_file(str(base), P.SINTEL_OCCLUSION, s, k, ".png")).is_file()]
        entry = {"sequences": len(scenes), "frames": int(sum(n for _, n in scenes)), "image_hw": list(first.shape[:2]),
                 "flow_files": n_flow, "occlusion_files": n_occ, "missing_flow_or_occlusion": len(missing), "gaps": {}}
        print(f"== pass {pass_}: {len(scenes)} sequences, {entry['frames']} frames {first.shape[1]}x{first.shape[0]}; "
              f"{n_flow} flow files, {n_occ} occlusion masks; frames without flow or mask: {len(missing)}")
        if missing:
            print("   missing e.g. " + " ".join(missing[:5]))
            ok = False
        for gap in a.gaps:
            jobs = P.sintel_jobs(a.root, (pass_,), gaps=(gap,), per_sequence=0)
            pick = [jobs[k] for k in np.unique(np.linspace(0, len(jobs) - 1, min(a.pairs * len(scenes), len(jobs))).round().astype(int))]
            rows = []
            for job in pick:
                try:
                    pair = P._load_sintel(job, tuple(first.shape[:2]))
                except (FileNotFoundError, ValueError) as error:
                    print(f"   cannot read {job[-1]}: {error}")
                    ok = False
                    continue
                occ = cv2.imread(P._sintel_file(str(Path(root_, "training")), P.SINTEL_OCCLUSION, job[2], job[3], ".png"), cv2.IMREAD_UNCHANGED)
                e_valid, e_ident, e_marked = photometrics(pair, cv2.resize(occ, pair.image0.shape[1::-1], interpolation=cv2.INTER_NEAREST))
                if np.isfinite(e_valid):
                    rows.append((e_valid, e_ident, e_marked, float(pair.valid.mean())))
            if not rows:
                print(f"   gap {gap}: no pair could be evaluated")
                ok = False
                continue
            r = np.asarray(rows)
            gain = float(np.median(1.0 - r[:, 0] / np.maximum(r[:, 1], 1e-6)))
            marked = r[:, 2][np.isfinite(r[:, 2])]
            marked_med = float(np.median(marked)) if len(marked) else float("nan")
            good = gain >= 0.2 and (not len(marked) or marked_med > float(np.median(r[:, 0])))
            entry["gaps"][str(gap)] = {"pairs": len(rows), "gain_median": gain, "err_valid_median": float(np.median(r[:, 0])),
                                       "err_unwarped_median": float(np.median(r[:, 1])), "err_marked_median": marked_med,
                                       "valid_share": float(r[:, 3].mean()), "pass": bool(good)}
            print(f"   gap {gap}: {len(rows)} pairs -- photometric error on valid pixels: after the flow warp {np.median(r[:, 0]):.2f}, "
                  f"without warp {np.median(r[:, 1]):.2f} (gain {gain:.2f}); on the pixels the occlusion mask marks: {marked_med:.2f}; "
                  f"valid pixels {100 * r[:, 3].mean():.0f} %   {'ok' if good else 'FAIL'}")
            if not good:
                why = ("the pixels the mask marks are better aligned than the others: the occlusion convention is inverted"
                       if len(marked) and marked_med < float(np.median(r[:, 0]))
                       else "the stored flow does not align the frames (wrong direction or wrong pairing)")
                print(f"   <- {why}")
                ok = False
        report["passes"][pass_] = entry
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print("wrote", a.json)
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
