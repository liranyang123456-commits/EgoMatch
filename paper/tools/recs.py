"""Per-pair record loader for the EgoMatch server snapshot (last record per key wins, as in the runner)."""
from __future__ import annotations

import json
import math
import os
import pickle
from functools import lru_cache

import numpy as np

SNAP = r"G:\Physics-Guided-Specular-Highlight-Removal\EgoMatch_IEEE_TIP\server_results_20261211"
BENCH = os.path.join(SNAP, "full", "results", "bench")
ADDON = os.path.join(SNAP, "addon_for_tip", "summaries")
CACHE = os.path.join(os.path.dirname(__file__), "_cache")
os.makedirs(CACHE, exist_ok=True)

KEEP = ("pose_err_poselib", "rot_err_poselib", "mma@3", "n_eval", "correct@3", "corner_err", "dec_roll_err",
        "est_roll", "n", "inliers_poselib", "dec_failed", "error", "skipped")


def summary(name: str) -> dict:
    for root in (ADDON, BENCH):
        p = os.path.join(root, name, "summary.json")
        if os.path.exists(p):
            return json.loads(open(p, encoding="utf-8").read().replace("NaN", "null"))["summary"]
    raise FileNotFoundError(name)


@lru_cache(maxsize=None)
def records(name: str) -> dict:
    """{(roll, pair, method, arm): {metric: value}}"""
    pk = os.path.join(CACHE, name + ".pkl")
    src = os.path.join(BENCH, name, "records.jsonl")
    if os.path.exists(pk) and os.path.getmtime(pk) >= os.path.getmtime(src):
        return pickle.load(open(pk, "rb"))
    last = {}
    with open(src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line.replace("NaN", "null"))
            key = (float(r["roll"]), r["pair"], r["method"], r["arm"])
            last[key] = {k: r[k] for k in KEEP if k in r}
    pickle.dump(last, open(pk, "wb"))
    return last


def cell(name, roll, method, arm):
    """{pair: record} of one (roll, method, arm)."""
    R = records(name)
    return {k[1]: v for k, v in R.items() if k[0] == float(roll) and k[2] == method and k[3] == arm}


def pose_auc5(errs) -> float:
    e = np.sort(np.asarray([x for x in errs if x is not None and math.isfinite(x)], float))
    if e.size == 0:
        return float("nan")
    rec = np.arange(1, e.size + 1) / e.size
    e, rec = np.r_[0.0, e], np.r_[0.0, rec]
    last = np.searchsorted(e, 5.0, side="right")
    r, x = np.r_[rec[:last], rec[last - 1]], np.r_[e[:last], 5.0]
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(r, x=x) / 5.0 * 100.0)


def headline(recs: dict, pairs, hp: bool) -> float:
    if hp:
        return 100.0 * float(np.mean([recs[p].get("correct@3", 0.0) for p in pairs]))
    return pose_auc5([recs[p].get("pose_err_poselib", 90.0) for p in pairs])


def per_pair_value(recs: dict, pairs, hp: bool) -> np.ndarray:
    """pose error (lower is better) or corner error (lower is better)"""
    if hp:
        out = []
        for p in pairs:
            ce = recs[p].get("corner_err")
            out.append(float("inf") if ce is None else ce)
        return np.asarray(out, float)
    return np.asarray([recs[p].get("pose_err_poselib", 90.0) for p in pairs], float)


def sign_test(a: np.ndarray, b: np.ndarray):
    """wins of a over b (lower is better), losses, two-sided exact sign-test p (ties dropped)."""
    from math import comb
    w = int(np.sum(a < b))
    l = int(np.sum(a > b))
    n = w + l
    if n == 0:
        return w, l, 1.0
    k = min(w, l)
    # exact binomial tail with log-sum to keep precision for large n
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    m = max(logs)
    tail = math.exp(m) * sum(math.exp(x - m) for x in logs)
    return w, l, min(1.0, 2.0 * tail)


def boot_ci_diff(fa, fb, pairs, recs_a, recs_b, hp, n_boot=2000, seed=0):
    """95% paired bootstrap CI of headline(a) - headline(b) over the same pairs."""
    rng = np.random.default_rng(seed)
    pairs = list(pairs)
    va = per_pair_value(recs_a, pairs, hp)
    vb = per_pair_value(recs_b, pairs, hp)
    diffs = []
    n = len(pairs)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if hp:
            da = 100.0 * np.mean(va[idx] <= 3.0)
            db = 100.0 * np.mean(vb[idx] <= 3.0)
        else:
            da = pose_auc5(va[idx])
            db = pose_auc5(vb[idx])
        diffs.append(da - db)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)
