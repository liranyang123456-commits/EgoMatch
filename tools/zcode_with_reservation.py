"""Run a training under the card's memory ledger (zcode, 2026-12-11).  The benchmark jobs reserve their need in
``/tmp/egomatch_vram_ledger`` and are admitted by it; a training that simply started would land on a full card.  This
wrapper waits until the card can give ``--need-mib`` (the same admission as run_bench.py: first come, first served with
the other waiting jobs), starts the command, reserves the need until the command ends, and publishes what the command's
process tree holds on the card every 15 s -- so that the benchmark jobs see how much of the reservation is still to come.

    python tools/zcode_with_reservation.py --need-mib 34000 --name train_seed1_A -- bash cloud/11_train_decoupler.sh /data/egomatch_work

The exit status is the command's.  A TERM to the wrapper is passed on.

One wrapper around a command with several stages (a training script that runs two trainings one after the other): the
reservation stays from the first load to the end of the last stage -- between two stages the usage drops to nothing for a
minute, and without the reservation a benchmark job would be admitted into the room that the next stage needs."""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from egomatch.bench import gpu_memory as G  # noqa: E402


def descendants(root):
    """The children, grandchildren, ... of ``root`` (and root itself)."""
    parent = {}
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                with open(f"/proc/{pid}/stat") as f:
                    parent[int(pid)] = int(f.read().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
    out, frontier = {root}, {root}
    while frontier:
        kids = {pid for pid, pp in parent.items() if pp in frontier}
        out |= kids
        frontier = kids
    return out


def tree_mib(root):
    """What the process tree of ``root`` holds on the card (nvidia-smi)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60)
        pids = descendants(root)
        total = 0
        for line in out.stdout.strip().splitlines():
            pid, _, mem = line.partition(",")
            if pid.strip().isdigit() and int(pid) in pids:
                total += int(float(mem))
        return total
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--need-mib", type=int, required=True)
    p.add_argument("--name", default="training")
    p.add_argument("--settle-seconds", type=int, default=900, help="the load lock is kept until the command holds 85 % of "
                    "its need or this long has passed (the training takes its memory over its first steps)")
    p.add_argument("--first", action="store_true", help="the training goes before every job that waits to load: its claim is a "
                    "day old and is filed at the first poll")
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command:
        sys.exit("no command")
    log = lambda s: print(s, flush=True)  # noqa: E731

    # --first: the claim is filed at the first poll and is a day old, so that no job that waits to load is admitted before
    # the training while room appears (the first 90 s of the ordinary claim included)
    hold = G.wait_for_gpu_memory(a.need_mib, name=a.name, log=log, backdate_s=86400 if a.first else 0,
                                 claim_after_s=0 if a.first else 90)
    log(f"=== {a.name}: starting {' '.join(command)}  {time.strftime('%F %T')}")
    os.makedirs(G.LEDGER_DIR, exist_ok=True)
    path = os.path.join(G.LEDGER_DIR, f"{int(a.need_mib)}_{os.getpid()}_{a.name}".replace("/", "_"))
    child = subprocess.Popen(command)
    try:
        with open(path, "w") as f:
            f.write("0")

        def forward(signum, frame):
            child.send_signal(signum)

        signal.signal(signal.SIGTERM, forward)
        signal.signal(signal.SIGINT, forward)
        t0, last, usage = time.time(), 0.0, 0
        while True:                                         # under the load lock: the training takes its memory now
            usage = tree_mib(child.pid)
            if usage >= 0.85 * a.need_mib or time.time() - t0 > a.settle_seconds or child.poll() is not None:
                break
            time.sleep(10)
            with open(path, "w") as f:
                f.write(str(tree_mib(child.pid)))
        G.release_gpu_memory(hold)
        log(f"=== {a.name}: {usage} MiB in use after {int(time.time() - t0)} s; {a.need_mib} MiB reserved until it ends")
        while child.poll() is None:
            if time.time() - last >= 15.0:
                with open(path, "w") as f:
                    f.write(str(tree_mib(child.pid)))
                last = time.time()
            time.sleep(5)
    finally:
        G.release_gpu_memory(hold)
        G._remove(path)
    log(f"=== {a.name}: ended with exit {child.returncode}  {time.strftime('%F %T')}")
    sys.exit(child.returncode)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
