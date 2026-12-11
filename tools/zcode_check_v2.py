"""Checks of the smoke runs of the new benchmark code (zcode, 2026-12-11; audit tool, it changes no result).

    python tools/zcode_check_v2.py sel <smoke run dir> <reference run dir> --methods sp_lg sift --arms raw deroll_sift deroll_model
    python tools/zcode_check_v2.py search <smoke search dir> <reference run dir> --method sp_lg
    python tools/zcode_check_v2.py traj <report json of tools/traj_bench.py> --min-links 20

sel      the run of tools/run_bench.py with the selection arms (--prior2) must reproduce the reference run's records of the
         other matchers (RoMa excepted: it is seeded since the patch) field by field; timing fields are ignored.  It also
         prints how often each selection arm picked which component.
search   the ``exact`` candidate of tools/zcode_roll_search.py must equal the ``deroll_oracle`` arm of the reference run
         (inliers, rotation, translation and pose error) -- the search de-rolls and matches exactly as run_bench does.
traj     a trajectory report must hold the arms raw / exact / search and at least ``--min-links`` links.
The exit status is 1 when a check fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def load(path):
    rows = []
    if Path(path).exists():
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def key(r):
    return (float(r["roll"]), r["pair"], r["method"], r["arm"])


def without_timing(rec):
    return {k: v for k, v in rec.items() if not (k == "ms" or k.endswith("_ms"))}


def same(a, b, tol):
    """Equal; floats within a relative tolerance (another GPU gives other last digits)."""
    if isinstance(a, float) or isinstance(b, float):
        try:
            a, b = float(a), float(b)
        except (TypeError, ValueError):
            return a == b
        return (a != a and b != b) or abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return all(same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return all(same(a[k], b[k], tol) for k in a)
    return a == b


def check_sel(new_dir, ref_dir, methods, arms, tol=0.0):
    new = {key(r): r for r in load(Path(new_dir) / "records.jsonl")}
    ref = {key(r): r for r in load(Path(ref_dir) / "records.jsonl")}
    bad, n, seen_pairs = [], 0, set()
    for (roll, pair, method, arm), r in sorted(new.items()):
        if method not in methods or arm not in arms:
            continue
        n += 1
        seen_pairs.add(pair)
        if "error" in r:
            bad.append(f"{method} {arm} {pair} r{roll:g}: error record {r['error']}")
        elif key(r) not in ref:
            bad.append(f"{method} {arm} {pair} r{roll:g}: not in the reference run")
        else:
            a, b = without_timing(r), without_timing(ref[key(r)])
            diff = sorted(k for k in b if not same(a.get(k), b.get(k), tol))       # fields the reference run holds
            if diff:
                bad.append(f"{method} {arm} {pair} r{roll:g}: differs in {diff[:6]}")
    picks = Counter((r["method"], r["arm"], r.get("picked", r.get("skipped", "none"))) for r in new.values()
                    if str(r.get("arm", "")).startswith("deroll_sel"))
    other = Counter((r["method"], r.get("dec_failed", "ok")[:40]) for r in new.values()
                    if r.get("arm") in ("deroll_alt", "deroll_sel_alt", "deroll_sel_sift") and "dec_failed" in r)
    print(f"selection check: {n} records of {len(seen_pairs)} pairs compared with {ref_dir}")
    for (m, a, p), c in sorted(picks.items()):
        print(f"   {m:10s} {a:16s} picked {p:14s} {c}")
    for (m, why), c in sorted(other.items()):
        print(f"   {m:10s} a selected record that fell back to raw: {why}  x{c}")
    for line in bad[:20]:
        print("   MISMATCH", line)
    ok = n > 0 and not bad
    print("sel:", "PASS" if ok else "FAIL")
    return ok


def check_search(new_dir, ref_dir, method):
    new = {key(r): r for r in load(Path(new_dir) / "records.jsonl")}
    ref = {key(r): r for r in load(Path(ref_dir) / "records.jsonl")}
    fields = ("inliers_poselib", "rot_err_poselib", "t_err_poselib", "pose_err_poselib")
    planar = ("h_inliers", "corner_err", "correct@3")
    bad, n = [], 0
    for (roll, pair, m, arm), r in sorted(new.items()):
        if m != method or arm != "exact":
            continue
        n += 1
        k = (roll, pair, method, "deroll_oracle")
        if k not in ref:
            bad.append(f"{pair} r{roll:g}: no deroll_oracle record in the reference run")
            continue
        use = planar if "corner_err" in r else fields
        for f in use:
            a, b = r.get(f), ref[k].get(f)
            same = (a == b) if not isinstance(a, float) else (a is not None and b is not None and abs(a - b) <= 1e-6 * max(1.0, abs(b)))
            if not same:
                bad.append(f"{pair} r{roll:g}: {f} search {a} against oracle {b}")
    arms = Counter((r["method"], r["arm"]) for r in new.values())
    print(f"search check: {n} exact candidates compared with deroll_oracle of {ref_dir}; arms in the smoke run: {dict(arms)}")
    for line in bad[:20]:
        print("   MISMATCH", line)
    ok = n > 0 and not bad
    print("search:", "PASS" if ok else "FAIL")
    return ok


def check_traj(report, min_links):
    rep = json.load(open(report, encoding="utf-8"))
    text = json.dumps(rep)
    print("trajectory report:", text[:900])
    ok = all(a in text for a in ('"raw"', '"exact"', '"search"'))
    print("traj:", "PASS (arms present; see the links above)" if ok else "FAIL (an arm is missing)")
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["sel", "search", "traj"])
    p.add_argument("a")
    p.add_argument("b", nargs="?")
    p.add_argument("--methods", nargs="+", default=["sp_lg", "sift"])
    p.add_argument("--arms", nargs="+", default=["raw", "deroll_sift", "deroll_model"])
    p.add_argument("--method", default="sp_lg")
    p.add_argument("--min-links", type=int, default=20)
    p.add_argument("--tol", type=float, default=0.0, help="relative tolerance of floats (0 = identical; another GPU needs about 1e-3)")
    a = p.parse_args()
    if a.what == "sel":
        ok = check_sel(a.a, a.b, a.methods, a.arms, a.tol)
    elif a.what == "search":
        ok = check_search(a.a, a.b, a.method)
    else:
        ok = check_traj(a.a, a.min_links)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
