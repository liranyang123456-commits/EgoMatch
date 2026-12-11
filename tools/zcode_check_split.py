"""Do the training indices of the decoupler hold images of the benchmark's test pairs?  (zcode, 2026-12-11; read-only)

    python tools/zcode_check_split.py megadepth --train <megadepth_train>/indices --test <megadepth_1500>/index
    python tools/zcode_check_split.py scannet   --train <scannet_train>/indices   --test <scannet_1500>/index

megadepth: both directories hold LoFTR-style scene indices (image_paths, pair_infos).  Per test index file: its images,
how many of them a training index file holds (by file name, per scene) and how many of its pairs are also training pairs.
scannet: training indices hold ``name`` = [scene, sub-scene, stem0, stem1]; the test index holds the 1500 test pairs:
the scenes of the test pairs that occur in the training indices are listed.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np


def load_npz(path):
    with open(path, "rb") as f:
        head = f.read(2)
    if head != b"PK":                                     # a pickled dict (the RoMa release)
        with open(path, "rb") as f:
            return pickle.load(f)
    with np.load(path, allow_pickle=True) as d:
        return {k: d[k] for k in d.files}


def megadepth(train, test):
    tr = {}
    for f in sorted(Path(train).glob("*.npz")):
        info = load_npz(f)
        paths = [str(p) for p in info["image_paths"]]
        tr[f.stem] = {"images": {Path(p).name for p in paths}, "scene": f.stem.split("_")[0],
                      "pairs": {(int(p[0]) % len(paths), int(p[1]) % len(paths)) for p, _, _ in info["pair_infos"]}}
    print(f"{len(tr)} training index files under {train}; scenes 0015 / 0022 among them: "
          f"{[k for k in tr if k.split('_')[0] in ('0015', '0022')]}")
    report = {}
    for f in sorted(Path(test).glob("*.npz")):
        info = load_npz(f)
        paths = [str(p) for p in info["image_paths"]]
        images = {Path(p).name for p in paths}
        pairs = {(int(p[0]) % len(paths), int(p[1]) % len(paths)) for p, _, _ in info["pair_infos"]}
        hits = {k: (len(images & v["images"]), len(pairs & v["pairs"])) for k, v in tr.items() if v["scene"] == f.stem.split("_")[0]}
        same = tr.get(f.stem)
        entry = {"images": len(images), "pairs": len(pairs),
                 "training_files_of_the_same_scene": {k: {"shared_images": a, "shared_pair_indices": b} for k, (a, b) in hits.items()},
                 "same_name_in_training": same is not None}
        report[f.stem] = entry
        print(f"test {f.stem}: {len(images)} images, {len(pairs)} pairs | same file name in the training indices: {same is not None} | "
              + ("no training index of this scene" if not hits else "; ".join(f"{k}: {a} shared images, {b} shared pair indices" for k, (a, b) in hits.items())))
    return report


def scannet(train, test):
    tr_scenes = {}
    for f in sorted(Path(train).glob("*.npz")):
        info = load_npz(f)
        for name in info["name"]:
            tr_scenes.setdefault(str(name[0]), set()).add(str(name[1]))
    info = load_npz(Path(test) / "test.npz")
    te_scenes = sorted({str(n[0]) for n in info["name"]})
    both = [s for s in te_scenes if s in tr_scenes]
    print(f"{len(tr_scenes)} training scenes, {len(te_scenes)} test scenes, {len(both)} test scenes also in the training indices: {both[:10]}")
    return {"train_scenes": len(tr_scenes), "test_scenes": len(te_scenes), "both": both}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["megadepth", "scannet"])
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--json", default=None)
    a = p.parse_args()
    rep = megadepth(a.train, a.test) if a.what == "megadepth" else scannet(a.train, a.test)
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
        print("wrote", a.json)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
