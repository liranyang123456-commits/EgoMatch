"""RoMa v2 (or any external matcher) with the EpiHDec-X de-roll, on the exported roll pairs of the SOTA table.

export: for every exported pair (results/export/roll_<bench>) whose roll estimate exists in the model-247 runs (method
        'epihdec', arm 'model', field 'est_roll'), write image 1 un-rolled by that estimate (PNG), exactly as
        egomatch.bench.arms.deroll_pair does, into a new dump whose pairs.jsonl points image 0 at the original file.
map:    carry the matches of the external matcher on the un-rolled pairs back into the rolled image 1 and drop the
        matches that fall outside the valid area of the un-rolled image (egomatch.bench.arms._deroll), as arm
        'deroll_model', so tools/bench_import.py scores them against the original dump.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/data/coding/egomatch")
from egomatch.bench.arms import centre_intrinsics, roll_matrix, valid_at  # noqa: E402

RESULTS = Path("/data/egomatch_work/results")


def estimates(runs):
    est = {}
    for spec in runs:
        name, rolls = spec.split(":")
        rolls = {float(r) for r in rolls.split(",")}
        for line in open(RESULTS / "bench" / name / "records.jsonl"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line.replace("NaN", "null"))
            if r.get("method") == "epihdec" and r.get("arm") == "model" and float(r["roll"]) in rolls and r.get("est_roll") is not None:
                est[(float(r["roll"]), r["pair"])] = float(r["est_roll"])
    return est


def geometry(meta, dump, shape):
    z = np.load(dump / meta["npz"]) if not Path(meta["npz"]).is_absolute() else np.load(meta["npz"])
    K1 = None if z["K1"].size == 0 else z["K1"].astype(np.float64)
    h, w = shape
    return K1 if K1 is not None else centre_intrinsics(h, w)


def path_of(dump, p):
    return Path(p) if Path(p).is_absolute() else dump / p


def export(args):
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    est = estimates(args.runs)
    lines, n = [], 0
    for line in open(src / "pairs.jsonl"):
        m = json.loads(line)
        key = (float(m["roll"]), m["name"])
        if key not in est:
            continue
        theta = est[key]
        img1 = cv2.imread(str(path_of(src, m["image1"])), cv2.IMREAD_COLOR)
        h, w = img1.shape[:2]
        K = geometry(m, src, (h, w))
        M, _ = roll_matrix(K, -theta)
        un = cv2.warpAffine(img1, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        d = out / str(m["roll"])
        d.mkdir(exist_ok=True)
        f1 = d / f"{m['index']}_1u.png"
        cv2.imwrite(str(f1), un)
        lines.append(json.dumps({**m, "image0": str(path_of(src, m["image0"])), "image1": str(f1),
                                 "npz": str(path_of(src, m["npz"])), "theta_hat": theta, "src_image1": str(path_of(src, m["image1"]))}))
        n += 1
    (out / "pairs.jsonl").write_text("\n".join(lines) + "\n")
    meta = json.load(open(src / "export_meta.json"))
    (out / "export_meta.json").write_text(json.dumps({**meta, "deroll_from": args.runs, "src": str(src)}, indent=1))
    print(f"exported {n} un-rolled pairs of {src.name} into {out}")


def map_back(args):
    dump = Path(args.dump)
    meta = {}
    for line in open(dump / "pairs.jsonl"):
        if line.strip():
            m = json.loads(line)
            meta[(float(m["roll"]), int(m["index"]))] = m
    n = 0
    with open(args.out, "w") as sink:
        for line in open(args.matches):
            r = json.loads(line)
            m = meta[(float(r["roll"]), int(r["index"]))]
            r["arm"] = "deroll_model"
            if "error" not in r:
                img = cv2.imread(m["image1"], cv2.IMREAD_GRAYSCALE)
                h, w = img.shape[:2]
                K = geometry(m, dump, (h, w))
                M, _ = roll_matrix(K, -m["theta_hat"])
                back, _ = roll_matrix(K, m["theta_hat"])
                valid = cv2.warpAffine(np.ones((h, w), np.float32), M, (w, h), flags=cv2.INTER_NEAREST) > 0.99
                valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                k0 = np.asarray(r["kpts0"], np.float64).reshape(-1, 2)
                k1 = np.asarray(r["kpts1"], np.float64).reshape(-1, 2)
                keep = valid_at(valid, k1)
                k1b = (back[:, :2] @ k1[keep].T).T + back[:, 2]
                r["kpts0"] = np.round(k0[keep], 2).tolist()
                r["kpts1"] = np.round(k1b, 2).tolist()
                r["theta_hat"] = m["theta_hat"]
            sink.write(json.dumps(r) + "\n")
            n += 1
    print(f"mapped {n} match records into {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--src", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--runs", nargs="+", required=True, help="<bench run>:<roll,roll,...>")
    mp = sub.add_parser("map")
    mp.add_argument("--dump", required=True)
    mp.add_argument("--matches", required=True)
    mp.add_argument("--out", required=True)
    a = ap.parse_args()
    export(a) if a.cmd == "export" else map_back(a)
