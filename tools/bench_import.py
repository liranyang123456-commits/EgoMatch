"""Evaluate the matches of an external matcher (tools/external_match.py, run in ITS virtual environment) with the
same metrics as tools/run_bench.py and append them to the records of a bench run.

    python tools/bench_import.py --dump <dir> --matches matches.jsonl --run <results>/bench/scannet1500_raw

The run directory (created by run_bench.py or by --new) holds records.jsonl / meta.json; the report tool
(tools/bench_report.py) sees the external method as one more method name.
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

from run_bench import aggregate, dense_gt, evaluate, summarize  # noqa: E402
from egomatch.bench.pairs import Pair  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump", required=True)
    p.add_argument("--matches", nargs="+", required=True)
    p.add_argument("--run", required=True, help="bench run directory (records.jsonl, meta.json, summary.json)")
    p.add_argument("--new", action="store_true", help="create the run directory from the export metadata")
    p.add_argument("--estimators", nargs="+", default=["poselib"])
    args = p.parse_args()
    cv2.setNumThreads(4)
    dump, run = Path(args.dump), Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    if args.new or not (run / "meta.json").exists():
        export = json.load(open(dump / "export_meta.json"))
        (run / "meta.json").write_text(json.dumps({"bench": export["bench"], "size": export["size"], "pairs": export["pairs"],
                                                    "external": True, "rolls": export["rolls"]} | {k: export[k] for k in ("step", "max_pairs", "split", "sequences")}))
    pairs = {}
    for line in open(dump / "pairs.jsonl"):
        m = json.loads(line)
        pairs[(float(m["roll"]), int(m["index"]))] = m
    records = {}
    if (run / "records.jsonl").exists():
        for line in open(run / "records.jsonl"):
            try:
                r = json.loads(line)
                records[(float(r["roll"]), r["pair"], r["method"], r["arm"])] = r
            except json.JSONDecodeError:
                pass
    n = 0
    with open(run / "records.jsonl", "a") as sink:
        for path in args.matches:
            for line in open(path):
                m = json.loads(line)
                meta = pairs[(float(m["roll"]), int(m["index"]))]
                if (float(m["roll"]), m["pair"], m["method"], m["arm"]) in records and "error" not in records[(float(m["roll"]), m["pair"], m["method"], m["arm"])]:
                    continue
                rec = {"roll": m["roll"], "pair": m["pair"], "method": m["method"], "arm": m["arm"], "index": m["index"], "groups": m.get("groups", [])}
                if "error" in m:
                    rec["error"] = m["error"]
                else:
                    z = np.load(dump / meta["npz"])
                    image0 = cv2.cvtColor(cv2.imread(str(dump / meta["image0"])), cv2.COLOR_BGR2RGB)
                    image1 = cv2.cvtColor(cv2.imread(str(dump / meta["image1"])), cv2.COLOR_BGR2RGB)
                    depth0 = None if z["depth0"].size == 0 else z["depth0"].astype(np.float32)
                    depth1 = None if z["depth1"].size == 0 else z["depth1"].astype(np.float32)
                    K0, K1, T, H = (None if z[k].size == 0 else z[k].astype(np.float64) for k in ("K0", "K1", "T", "H_0to1"))
                    flow = z["flow"].astype(np.float32) if "flow" in z.files and z["flow"].size else None
                    valid = z["valid"].astype(bool) if flow is not None and "valid" in z.files else None
                    pair = Pair(image0, image1, K0, K1, T, depth0, depth1, H, m["pair"], meta.get("tag", {}), flow, valid)
                    k0, k1 = np.asarray(m["kpts0"], np.float32).reshape(-1, 2), np.asarray(m["kpts1"], np.float32).reshape(-1, 2)
                    rec.update(evaluate(pair, k0, k1, dense_gt(pair), tuple(args.estimators)))
                    rec["ms"] = m.get("ms")
                sink.write(json.dumps(rec) + "\n")
                records[(float(m["roll"]), m["pair"], m["method"], m["arm"])] = rec
                n += 1
    summary = {"config": json.load(open(run / "meta.json")), "summary": summarize(list(records.values()))}
    (run / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"imported {n} records into {run / 'records.jsonl'} ({len(records)} total)")
    imported = set()
    for key, agg in summary["summary"].items():
        parts = [s.strip() for s in key.split("|")]
        if parts[0] != "all" or float(parts[1]) != 0.0:
            continue
        imported.add(parts[2])
        a = agg.get("auc_poselib", {})
        extra = f"auc@5 {a['auc@5']:.2f}" if a else (f"correct@3 {100 * agg['correct@3']:.1f}" if "correct@3" in agg else "--")
        print(f"{parts[2]:12s} {parts[3]:6s} pairs {agg.get('pairs')} {extra} mma@3 {100 * agg.get('mma@3', float('nan')):.1f} "
              f"n {agg.get('n_mean', 0):.0f} errors {agg.get('errors', 0)}")
    print("methods in the run:", ", ".join(sorted(imported)))


if __name__ == "__main__":
    main()
