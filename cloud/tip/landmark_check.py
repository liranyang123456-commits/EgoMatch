"""Which MegaDepth training scenes show a test landmark?  DINOv2 CLS retrieval of test images (YFCC100M scenes and
MegaDepth-1500) against sampled images of every candidate training scene.  MegaDepth 0015 / 0022 (the scenes of
MegaDepth-1500; 0022 is Sacre Coeur) are added as positive controls.  A candidate scene is excluded when it receives at
least ``--max-rate`` of the nearest neighbours of a test scene, or when its mean best similarity reaches that of the
positive control minus ``--margin``."""
import argparse
import glob
import json
import os
import random
import re
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, "/data/coding/egomatch")
from egomatch.decoupler import load_dinov2  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        return None
    im = im[..., ::-1].astype(np.float32) / 255.0
    h, w = im.shape[:2]
    s = 224.0 / min(h, w)
    im = cv2.resize(im, (max(224, round(w * s)), max(224, round(h * s))), interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]
    y, x = (h - 224) // 2, (w - 224) // 2
    return ((im[y:y + 224, x:x + 224] - MEAN) / STD).transpose(2, 0, 1)


def embed(model, paths):
    feats = []
    for i in range(0, len(paths), 32):
        batch = [b for b in (load(p) for p in paths[i:i + 32]) if b is not None]
        with torch.no_grad():
            f = model(torch.from_numpy(np.stack(batch)))
        feats.append(torch.nn.functional.normalize(f, dim=-1).numpy())
    return np.concatenate(feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", required=True)
    ap.add_argument("--ctrl", required=True)
    ap.add_argument("--yfcc", required=True)
    ap.add_argument("--md1500", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude-out", required=True)
    ap.add_argument("--per-scene", type=int, default=40)
    ap.add_argument("--per-query", type=int, default=60)
    ap.add_argument("--max-rate", type=float, default=0.10)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--min-control", type=float, default=0.5)   # (ZCode) a control below this does not match its own query
    args = ap.parse_args()
    torch.set_num_threads(16)
    rng = random.Random(0)
    model = load_dinov2("dinov2_b", True, os.environ.get("EGOMATCH_WEIGHTS_DIR")).eval()

    train = {}
    for s in sorted(os.listdir(args.rep)):
        if re.fullmatch(r"\d{4}", s):
            imgs = sorted(glob.glob(os.path.join(args.rep, s, "*", "*.jpg.jpg")))
            if imgs:
                train[s] = rng.sample(imgs, min(args.per_scene, len(imgs)))
    controls = {}
    for s in ("0015", "0022"):
        imgs = sorted(glob.glob(os.path.join(args.ctrl, s, "*", "*.jpg.jpg")))
        controls["ctrl_" + s] = rng.sample(imgs, min(args.per_scene, len(imgs)))
    queries = {}
    for sc in sorted(os.listdir(args.yfcc)):
        imgs = sorted(glob.glob(os.path.join(args.yfcc, sc, "dense", "images", "*.jpg")))
        if imgs:
            queries["yfcc_" + sc] = rng.sample(imgs, min(args.per_query, len(imgs)))
    md = sorted(glob.glob(os.path.join(args.md1500, "**", "*.jpg"), recursive=True))
    for s in ("0015", "0022"):
        imgs = [p for p in md if f"/{s}/" in p]
        if imgs:
            queries["md1500_" + s] = rng.sample(imgs, min(args.per_query, len(imgs)))
    print({k: len(v) for k, v in queries.items()}, len(train), "candidate scenes", flush=True)

    names, labels, bank = [], [], []
    for s, paths in list(train.items()) + list(controls.items()):
        e = embed(model, paths)
        bank.append(e)
        labels += [s] * len(e)
        names.append(s)
    bank = np.concatenate(bank)
    labels = np.array(labels)

    report, exclude = {}, set()
    for q, paths in queries.items():
        e = embed(model, paths)
        sim = e @ bank.T
        nn_lab = labels[sim.argmax(1)]
        rate = {s: float((nn_lab == s).mean()) for s in names}
        meanmax = {s: float(sim[:, labels == s].max(1).mean()) for s in names}
        ctrl = None
        if q in ("yfcc_sacre_coeur", "md1500_0022"):
            ctrl = meanmax["ctrl_0022"]
        elif q == "md1500_0015":
            ctrl = meanmax["ctrl_0015"]
        if ctrl is not None and ctrl < args.min_control:
            # (ZCode, 2026-12-12) on 2026-12-12 15:35 the control of yfcc_sacre_coeur matched its own query with 0.035 only, the
            # margin rule then read "similarity >= -0.015" and excluded all 144 scenes.  Such a control is no control.
            print(f"{q}: the positive control matches its own query with {ctrl:.3f} only: the margin rule is not applied here", flush=True)
            ctrl = None
        top = sorted(names, key=lambda s: -meanmax[s])[:8]
        hits = [s for s in train if rate[s] >= args.max_rate or (ctrl is not None and meanmax[s] >= ctrl - args.margin)]
        exclude.update(hits)
        report[q] = {"top_meanmax": [(s, round(meanmax[s], 3), round(rate[s], 3)) for s in top],
                     "median_meanmax": float(np.median([meanmax[s] for s in train])),
                     "control_meanmax": ctrl, "excluded": hits}
        print(q, json.dumps(report[q]), flush=True)
    json.dump(report, open(args.out, "w"), indent=1)
    open(args.exclude_out, "w").write("".join(s + "\n" for s in sorted(exclude)))
    print("excluded:", sorted(exclude))


if __name__ == "__main__":
    main()
