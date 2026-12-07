"""Move every record of one method out of a bench run's ``records.jsonl`` into a backup file.  For an external matcher that
is run again with other settings: ``tools/bench_import.py`` keeps the records it finds (pairs are not evaluated twice) and
rebuilds ``summary.json`` when the method is imported again, so the old records have to go first.

    python tools/records_drop_method.py <run dir> <method> <backup file name> [--dry-run]

The backup is written next to ``records.jsonl``; the remaining records replace ``records.jsonl`` atomically.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("method")
    p.add_argument("backup")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    path, backup = args.run / "records.jsonl", args.run / args.backup
    keep, moved, broken = [], [], 0
    for line in open(path):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            broken += 1
            continue
        (moved if record.get("method") == args.method else keep).append(line if line.endswith("\n") else line + "\n")
    print(f"{path}: {len(moved)} record(s) of '{args.method}' -> {backup.name}, {len(keep)} kept, {broken} unreadable")
    if args.dry_run:
        return
    if moved:
        if backup.exists():
            sys.exit(f"{backup} exists already: not overwritten")
        backup.write_bytes("".join(moved).encode("utf-8"))
    tmp = path.with_name(f"records.jsonl.{os.getpid()}.tmp")
    tmp.write_bytes("".join(keep).encode("utf-8"))
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
