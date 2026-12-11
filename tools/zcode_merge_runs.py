"""Merged benchmark runs for the paper's tables: a base run whose records of some matchers are replaced by those of repeat
runs (the seeded RoMa), with the records of further runs added (a second model, other matchers).

    python tools/zcode_merge_runs.py --out <bench>/final6_scannet1500 --base final4_scannet1500 \\
        --replace rseed_247_scannet1500=roma                       (RoMa from the seeded repeat)
    python tools/zcode_merge_runs.py --out <bench>/paper_roll_sn_a --base sel247_sn_a \\
        --replace rs2_db_anchor_sn_a=roma --add-methods db_anchor_sn_a=sp_lg,eloftr --add-methods rs2_db_anchor_sn_a=roma

--base and every --replace / --add-methods run are folders under --bench (or absolute paths).
  --replace <run>=<m1,m2>   every record of these matchers in the base run gives way to the record of the same
                            (roll, pair, method, arm) in <run>; a base record without a counterpart is kept (and counted).
  --add-methods <run>=<m,…> the records of these matchers (and of the run's own decoupler, method '*_prior' / 'epihdec')
                            are appended when the base run has no record of that method.
records.jsonl keeps the base order (replaced in place) and appends the additions; summary.json is recomputed with the
summarize() of tools/run_bench.py; meta.json is the base's with a "merged" entry.  Nothing is written into an existing
folder unless --force is given.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load(run):
    path = Path(run) / "records.jsonl"
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def key(r):
    return (float(r["roll"]), r["pair"], r["method"], r["arm"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", required=True, help="the bench directory holding the runs")
    p.add_argument("--base", required=True)
    p.add_argument("--replace", action="append", default=[], metavar="RUN=METHODS")
    p.add_argument("--add-methods", action="append", default=[], metavar="RUN=METHODS")
    p.add_argument("--out", required=True)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    bench = Path(a.bench)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()) and not a.force:
        sys.exit(f"{out} exists and is not empty (use --force)")

    def run_dir(name):
        d = Path(name)
        return d if d.is_absolute() or d.exists() else bench / d

    base = run_dir(a.base)
    rows = load(base)
    keys = {key(r): i for i, r in enumerate(rows)}
    methods = {r["method"] for r in rows}
    log = {"base": base.name, "records": len(rows), "replaced": {}, "added": {}}
    for spec in a.replace:
        name, ms = spec.split("=")
        ms = ms.split(",")
        rep = {}
        for r in load(run_dir(name)):
            if r["method"] in ms:
                rep[key(r)] = r
        n, missing = 0, 0
        for i, r in enumerate(rows):
            if r["method"] in ms:
                if key(r) in rep:
                    rows[i] = rep[key(r)]
                    n += 1
                else:
                    missing += 1
        log["replaced"][name] = {"methods": ms, "records": n, "base_records_kept": missing, "repeat_records": len(rep)}
        print(f"replace {name}: {n} records of {ms} replaced, {missing} base records without a counterpart kept")
    for spec in a.add_methods:
        name, ms = spec.split("=")
        ms = ms.split(",")
        added = 0
        for r in load(run_dir(name)):
            m = r["method"]
            if (m in ms or m.endswith("_prior") or m == "epihdec") and m not in methods and key(r) not in keys:
                rows.append(r)
                keys[key(r)] = len(rows) - 1
                added += 1
                methods.add(m)
        log["added"][name] = {"methods": ms, "records": added}
        print(f"add {name}: {added} records appended")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "records.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_bench import summarize  # noqa: E402  (the aggregates of the benchmark itself)
    meta = json.load(open(base / "meta.json", encoding="utf-8"))
    meta["merged"] = log
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    summary = {"config": meta, "summary": summarize(rows)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(f"wrote {out / 'records.jsonl'}: {len(rows)} records; {json.dumps(log)[:400]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
