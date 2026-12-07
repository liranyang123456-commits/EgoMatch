"""Give the MegaDepth-1500 test set its ground-truth depth: the RoMa release ships images and pair indices but no
depth maps.  The repackaged MegaDepth (HF ``yslan/3dscene_megadepth``) carries the official ``dense0/depths`` of the
same photographs (identical camera poses, checked against the test indices), so they are written next to the test
images in the layout ``egomatch.data.MegaDepthPairDataset`` resolves:

    <test_root>/Undistorted_SfM/<scene>/depths/<base>.h5      dataset "depth", float32, <= 0 = invalid
    <test_root>/<scene> -> Undistorted_SfM/<scene>              convenience link

usage: python tools/prep_megadepth1500_depth.py --index <megadepth_1500>/index --repack <megadepth_repack> \
                                               --test-root <megadepth_1500>/images/megadepth_test_1500
"""
import argparse
import glob
import json
import os
import pickle
import sys

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True)
    ap.add_argument("--repack", required=True)
    ap.add_argument("--test-root", required=True)
    args = ap.parse_args()
    report = {}
    for npz in sorted(glob.glob(os.path.join(args.index, "*.npz"))):
        with open(npz, "rb") as f:
            info = pickle.load(f)
        scene = os.path.basename(npz).split("_")[0]
        used = sorted({int(k) for pair, _, _ in info["pair_infos"] for k in pair})
        n_ok, n_missing, sizes = 0, [], set()
        for k in used:
            path = info["image_paths"][k]
            if path is None:
                n_missing.append(k)
                continue
            base = os.path.basename(path)[:-4] if os.path.basename(path).endswith(".jpg") else os.path.basename(path)
            src = glob.glob(os.path.join(args.repack, scene, "*", base + ".jpg.exr"))
            if not src:
                n_missing.append(base)
                continue
            d = cv2.imread(src[0], cv2.IMREAD_UNCHANGED)
            d = d if d.ndim == 2 else d[..., 0]
            d = np.where(np.isfinite(d) & (d > 0), d, 0.0).astype(np.float32)
            sizes.add(d.shape)
            dst = os.path.join(args.test_root, "Undistorted_SfM", scene, "depths", base + ".h5")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.isfile(dst):
                with h5py.File(dst, "w") as h:
                    h.create_dataset("depth", data=d)
            n_ok += 1
        link = os.path.join(args.test_root, scene)
        if not os.path.lexists(link):
            os.symlink(os.path.join("Undistorted_SfM", scene), link)
        report[scene] = {"images": len(used), "depth_written": n_ok, "missing": n_missing, "depth_shapes": sorted(sizes)[:6]}
        print(scene, json.dumps(report[scene]))
    with open(os.path.join(args.test_root, "depth_sources.json"), "w") as f:
        json.dump({"depth": "yslan/3dscene_megadepth (official MegaDepth v1 dense0/depths, height-600 resolution)",
                   "scenes": report}, f, indent=1)
    return 0 if all(not r["missing"] for r in report.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
