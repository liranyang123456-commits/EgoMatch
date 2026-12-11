"""Export the per-pair records behind the paper's tables as compact gzipped CSV files (one per run)."""
from __future__ import annotations

import csv
import gzip
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
from recs import BENCH, records, summary  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "_export_pairs")
os.makedirs(OUT, exist_ok=True)
pat = re.compile(r"^(final3_|final4_|roll_|rs2_roll_hpatches|fm_vggt_roll_|c247x|sel247_|db_|simfull_c247_|yfcc_c247_buckingham|kitti_c247|bonn_c247|stmis_c247|c247_scared)")
FIELDS = ["roll", "pair", "method", "arm", "pose_err_poselib", "rot_err_poselib", "mma@3", "n_eval", "n", "correct@3", "corner_err", "dec_roll_err", "est_roll"]
index = {}
for d in sorted(os.listdir(BENCH)):
    if not pat.match(d) or not os.path.exists(os.path.join(BENCH, d, "records.jsonl")):
        continue
    R = records(d)
    try:
        S = summary(d)
    except FileNotFoundError:
        continue
    # completeness: compare record count per (roll, method, arm) with the summary's 'all' cells
    expected = {k: v.get("pairs") for k, v in S.items() if k.startswith("all |")}
    got = {}
    for (r, p, m, a) in R:
        got[f"all | {r} | {m} | {a}"] = got.get(f"all | {r} | {m} | {a}", 0) + 1
    complete = all(got.get(k, 0) >= (v or 0) for k, v in expected.items())
    fn = os.path.join(OUT, f"{d}.csv.gz")
    with gzip.open(fn, "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for (r, p, m, a), v in sorted(R.items(), key=lambda t: (t[0][0], t[0][2], t[0][3], t[0][1])):
            row = [r, p, m, a] + [("" if v.get(k) is None else (round(v[k], 4) if isinstance(v[k], float) else v[k])) for k in FIELDS[4:]]
            w.writerow(row)
    index[d] = {"records": len(R), "complete_vs_summary": complete, "file": os.path.basename(fn)}
    print(f"{d:36s} {len(R):7d} complete={complete}")
json.dump(index, open(os.path.join(OUT, "index.json"), "w"), indent=1)
