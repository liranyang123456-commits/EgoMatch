"""Open every npz of the exported pair sets, delete the unreadable ones and export their pairs again.

tools/bench_export.py writes every file under a temporary name and renames it; before that, two jobs that exported
results/export/scannet1500 in the same second left a partial npz, and tools/bench_import.py stops on such a file.
The pairs are exported again with the arguments recorded in ``export_meta.json`` (bench_export.py skips the complete
ones, so only the deleted pairs are written).

    python tools/export_repair.py --exports <results>/export [--reexport]

Without ``--reexport`` it only reports.  Main environment only (the exporter uses egomatch.bench).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def export_command(dump):
    meta = json.load(open(dump / "export_meta.json"))
    cmd = [sys.executable, str(Path(__file__).with_name("bench_export.py")), "--bench", meta["bench"], "--root", meta["root"],
           "--step", str(meta["step"]), "--split", meta["split"], "--strides", *map(str, meta["strides"]),
           "--per-stride", str(meta["per_stride"]), "--out", str(dump), "--roll", *map(str, meta["rolls"])]
    if meta.get("max_pairs"):
        cmd += ["--max-pairs", str(meta["max_pairs"])]
    if meta.get("sequences"):
        cmd += ["--sequences", *map(str, meta["sequences"])]
    if meta.get("per_scene"):
        cmd += ["--per-scene", str(meta["per_scene"])]
    return cmd


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exports", required=True)
    p.add_argument("--reexport", action="store_true", help="delete the unreadable files and export their pairs again")
    args = p.parse_args()
    broken = 0
    for listing in sorted(Path(args.exports).glob("*/pairs.jsonl")):
        dump = listing.parent
        if dump.name.startswith("_"):
            continue                                                              # a smoke test's dump
        bad = []
        for n, line in enumerate(open(listing)):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                bad.append((None, f"line {n + 1} of pairs.jsonl is not JSON"))
                continue
            f = dump / rec["npz"]
            if not f.is_file():
                bad.append((rec["npz"], "missing"))
                continue
            try:
                with np.load(f) as z:
                    for k in ("K0", "K1", "T", "depth0", "depth1"):
                        z[k]
            except Exception as error:  # noqa: BLE001
                bad.append((rec["npz"], f"{type(error).__name__}: {error}"[:120]))
        print(f"{dump.name}: {n + 1} pairs, {len(bad)} unreadable", flush=True)
        for name, why in bad[:5]:
            print("    ", name, why)
        if bad and args.reexport:
            for name, _ in bad:                                                    # the paths are relative to the dump, as pairs.jsonl holds them
                if name:
                    (dump / name).unlink(missing_ok=True)
            subprocess.run(export_command(dump), check=True)
        broken += len(bad)
    print(f"{broken} unreadable files" + ("" if args.reexport else " (--reexport exports them again)"))
    sys.exit(1 if broken and not args.reexport else 0)


if __name__ == "__main__":
    main()
