"""RoMa v2 with the EpiHDec-X de-roll vs RoMa v2 and frozen RoMa with EpiHDec-X, on identical pairs and rolls."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from recs import headline, per_pair_value, pose_auc5  # noqa: E402
from sota_common import ROLLS, gather  # noqa: E402

NEW = os.path.join(os.path.dirname(os.path.dirname(__file__)), "server_results", "new1212")
NAMES = {"md": "MegaDepth-1500", "sn": "ScanNet-1500", "tum": "TUM RGB-D", "7s": "7-Scenes", "sim": "Endoscopy", "hp": "HPatches"}


def load_new(b):
    out = {}
    with open(os.path.join(NEW, f"tip_romav2x_{b}", "records.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line.replace("NaN", "null"))
                if r["method"] == "romav2" and r["arm"] == "deroll_model":
                    out.setdefault(float(r["roll"]), {})[r["pair"]] = r
    return out


def score(recs, pairs, hp):
    return headline(recs, pairs, hp)


def boot(vals_a, vals_b, hp, n_boot=2000, seed=0):
    """CI of rolled-mean(a) - rolled-mean(b); vals_*: {roll: array over the same pair order}."""
    rng = np.random.default_rng(seed)
    rolls = sorted(vals_a)
    n = len(vals_a[rolls[0]])
    f = (lambda v: 100.0 * np.mean(v <= 3.0)) if hp else pose_auc5
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs.append(np.mean([f(vals_a[r][idx]) for r in rolls]) - np.mean([f(vals_b[r][idx]) for r in rolls]))
    return [float(x) for x in np.percentile(diffs, [2.5, 97.5])]


res = {}
for b in ("md", "sn", "tum", "7s", "sim", "hp"):
    hp = b == "hp"
    nx = load_new(b)
    per = {}
    cells = {}
    for roll in ROLLS:
        g = gather(b, roll)
        g["romav2|x"] = nx.get(roll, {})
        cells[roll] = g
    labels = ["romav2|raw", "romav2|x", "roma|ours", "roma|oracle"]
    common = None
    for roll in ROLLS:
        for lab in labels:
            s = set(cells[roll].get(lab, {}))
            common = s if common is None else common & s
    common = sorted(common)
    for roll in ROLLS:
        per[roll] = {lab: score(cells[roll][lab], common, hp) for lab in labels}
    rolled = {lab: float(np.mean([per[r][lab] for r in ROLLS if r > 0])) for lab in labels}
    vals = {lab: {r: per_pair_value(cells[r][lab], common, hp) for r in ROLLS if r > 0} for lab in labels}
    ci_v2 = boot(vals["romav2|x"], vals["romav2|raw"], hp)
    ci_roma = boot(vals["romav2|x"], vals["roma|ours"], hp)
    res[b] = {"n": len(common), "per_roll": {str(int(r)): v for r, v in per.items()}, "rolled": rolled,
              "ci_v2x_minus_v2": ci_v2, "ci_v2x_minus_romax": ci_roma}
    print(f"== {NAMES[b]} (n={len(common)})")
    print("   roll   " + "  ".join(f"{l:>12s}" for l in labels))
    for r in ROLLS:
        print(f"   {int(r):4d}   " + "  ".join(f"{per[r][l]:12.1f}" for l in labels))
    print("   rolled " + "  ".join(f"{rolled[l]:12.1f}" for l in labels))
    print(f"   RoMa v2+X - RoMa v2: {rolled['romav2|x'] - rolled['romav2|raw']:+.1f}  CI [{ci_v2[0]:.1f}, {ci_v2[1]:.1f}]"
          f"   RoMa v2+X - RoMa+X: {rolled['romav2|x'] - rolled['roma|ours']:+.1f}  CI [{ci_roma[0]:.1f}, {ci_roma[1]:.1f}]")
json.dump(res, open(os.path.join(os.path.dirname(__file__), "romav2x.json"), "w"), indent=1)
