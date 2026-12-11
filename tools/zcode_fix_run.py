"""Strip the records that got no result from stopped runs and put the runs back in their lane.  (zcode, 2026-12-11: a card
that is full for a moment made the matchers run out of memory, and run_bench.py kept such records as done -- 72 in one run)

    python tools/zcode_fix_run.py --all [--dry]                  # every run under <results> whose job is in a lane
    python tools/zcode_fix_run.py <run> [<run> ...] [--job NAME] [--requeue] [--restart] [--dry]

<run> is a folder holding records.jsonl (or search.jsonl), relative to --results: bench/stmis_main,
decoupler/s3x_cross_from_abl/tum.  A record without a result has "error", "skipped", or a dec_failed caused by a lack of
GPU memory; a line that does not parse is what a stopped job left behind.  The arms of one pair are compared with each
other and the selection arms are built from the others, so every record of a (roll, pair) that has such a record is
removed -- a resumed run computes exactly those again.
--all:       looks at every run, strips the ones with such records whose job file is in a lane, and requeues them (a job
             that is still running is left alone unless --restart is given);
--requeue:   renames the status file of the job (the job file whose --out is this run, or --job), so that its lane runs it
             again -- only when no process of the job is running;
--restart:   stops the processes of the run first (TERM, KILL after 20 s), waits for the lane to write the status, strips,
             requeues.  A job is never touched while it runs otherwise.  The lane takes its next pending job the moment
             the job ended -- before the status is renamed -- so the restarted job runs after that one unless the other
             pending job files step aside for a moment (cloud/zcode_restart_job.sh does that).
--force:     with --restart: stop and requeue the run even when there is nothing to strip.
--dry:       report only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import sys
import time
from pathlib import Path


def is_bad(rec):
    return "error" in rec or "skipped" in rec or "out of memory" in str(rec.get("dec_failed", "")).lower()


def read(path):
    """(records, unparseable lines) of a records file."""
    recs, unparsed = [], 0
    if path.exists():
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    unparsed += 1
    return recs, unparsed


def split(recs, grouped):
    """(kept, removed): records of a (roll, pair) with a bad record go, or -- not grouped -- only the bad ones."""
    bad_keys = {(float(r["roll"]), r["pair"]) for r in recs if is_bad(r)} if grouped else set()
    kept, removed = [], 0
    for r in recs:
        gone = is_bad(r) or (grouped and (float(r["roll"]), r["pair"]) in bad_keys)
        removed += int(gone)
        if not gone:
            kept.append(r)
    return kept, removed


def processes(pattern):
    """[(pid, cmdline)] of the processes whose command line matches."""
    out = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if pattern.search(cmd):
            out.append((int(pid), cmd))
    return out


def job_of(queue, run):
    """(job name, lane) of the job file in a lane whose --out is this run (the run's name is the last part of that --out)."""
    name = run.name
    hits = []
    for f in queue.glob("*/*.job"):
        try:
            text = f.read_text(errors="replace")
        except OSError:
            continue
        if any(tok.strip("\"'").split("/")[-1] == name for tok in re.findall(r"--out\s+(\S+)", text)):
            hits.append(f)
    if len(hits) > 1:                                       # two job files write this run (one of them superseded): the one named like it
        exact = [f for f in hits if f.stem == name or f.stem.endswith("_" + name)]
        hits = exact or hits[:1]
    return (hits[0].stem, hits[0].parent.name) if hits else (None, None)


def stop(run, job, log):
    """TERM the processes of the run, then the job's own shell (a job of several steps would else go on with the next
    step); KILL what is left after 20 s each."""

    def alive(pids):
        return [pid for pid in pids if os.path.isdir(f"/proc/{pid}")]

    def under(pids):
        """The descendants of ``pids`` (the python processes of every step of the job)."""
        parent = {}
        for pid in os.listdir("/proc"):
            if pid.isdigit():
                try:
                    with open(f"/proc/{pid}/stat") as f:
                        parent[int(pid)] = int(f.read().rsplit(")", 1)[1].split()[1])
                except (OSError, IndexError, ValueError):
                    continue
        out, frontier = set(), {p for p in pids}
        while frontier:
            kids = {pid for pid, pp in parent.items() if pp in frontier}
            out |= kids
            frontier = kids
        return sorted(out)

    def end(pids, what):
        for _ in range(40):
            left = alive(pids)
            if not left:
                break
            time.sleep(0.5)
        for pid in left:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        log(f"   stopped {len(pids)} {what}" + ("" if pids else " (none was running)"))

    shells = [pid for pid, _ in processes(re.compile(re.escape(f"/{job}.job")))] if job else []
    for pid in shells:                                    # the job's shell is suspended first: it must not start the next step
        try:
            os.kill(pid, signal.SIGSTOP)
        except OSError:
            pass
    workers = [pid for pid, _ in processes(re.compile(r"--out\s+\S*" + re.escape(run.name) + r"(?=[\s\"'])"))]
    everything = sorted(set(workers) | set(under(shells)))
    for pid in everything:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    end(everything, f"process(es) of {run.name}" + (" and of the other steps of the job" if len(everything) > len(workers) else ""))
    for pid in shells:                                    # a stopped shell ends on the TERM once it runs again
        try:
            os.kill(pid, signal.SIGTERM)
            os.kill(pid, signal.SIGCONT)
        except OSError:
            pass
    end(shells, f"shell(s) of job {job}")


def fix(path, grouped, dry, log):
    """Strip the records without a result from ``path``; True when something was removed."""
    recs, unparsed = read(path)
    kept, removed = split(recs, grouped)
    if not removed and not unparsed:
        return False
    kind = "records" if grouped else "lines"
    log(f"   {removed} of {len(recs)} {kind} without a result ({unparsed} unparseable lines)"
        + (" -- dry run, nothing written" if dry else ""))
    if dry:
        return True
    backup = path.with_name(f"{path.name}.before-rerun-{time.strftime('%Y-%m-%d_%H%M%S')}")
    shutil.copy2(path, backup)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)
    log(f"   kept {len(kept)}; the old file is {backup.name}")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*")
    p.add_argument("--results", default="/data/egomatch_work/results")
    p.add_argument("--queue", default="/data/egomatch_work/queue")
    p.add_argument("--all", action="store_true")
    p.add_argument("--job", default=None, help="the job that owns the run when its name is not derived from the run's")
    p.add_argument("--requeue", action="store_true")
    p.add_argument("--restart", action="store_true")
    p.add_argument("--force", action="store_true", help="with --restart: stop and requeue the run even when nothing is to strip "
                    "(to put a job on the new code)")
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    results, queue = Path(a.results), Path(a.queue)
    log = lambda s: print(s, flush=True)  # noqa: E731

    def status_path(job):
        return queue / "logs" / f"{job}.status"

    def run_processes(run):
        return processes(re.compile(r"--out\s+\S*" + re.escape(run.name) + r"(?=[\s\"'])"))

    def running(job, run):
        return bool((job and processes(re.compile(re.escape(f"/{job}.job")))) or run_processes(run))

    def handle(path, job, do_requeue, do_restart):
        run = path.parent.relative_to(results)
        grouped = path.name == "records.jsonl"
        recs, unparsed = read(path)
        bad = sum(is_bad(r) for r in recs)
        _, removed = split(recs, grouped)
        if not removed and not unparsed and not (do_restart and a.force):
            return 0
        if job is None or not job.startswith("zzzzz"):       # older campaigns are not this tool's to run again
            log(f"== {run}: {bad} records without a result, but no job of this campaign owns the run -- left alone")
            return 0
        lane_job = list(queue.glob(f"*/{job}.job"))
        if not lane_job and a.job:                        # a name typed by hand: on 2026-12-11 four names had one z too many
            found, _ = job_of(queue, run)
            if found:
                log(f"   job {job} is in no lane; the run belongs to job {found} -- that one is taken")
                job, lane_job = found, list(queue.glob(f"*/{found}.job"))
        if not lane_job:
            log(f"== {run}: {bad} records without a result, but job {job} is no longer in a lane -- left alone")
            return 0
        alive = running(job, run)
        log(f"== {run}: {bad} records without a result -> {removed} of {len(recs)} to compute again (job {job} in {lane_job[0].parent.name}, "
            + ("running" if alive else "not running") + ")")
        if alive and not do_restart:
            log("   it is running: not touched (give --restart to stop it, strip and requeue)")
            return 0
        if a.dry:
            return 1
        if alive:
            stop(run, job, log)
            if run_processes(run) or (job and processes(re.compile(re.escape(f"/{job}.job")))):
                log("   <- a process of the run is still alive: records NOT stripped, job NOT requeued")
                return 0
            status = status_path(job)
            for _ in range(90):                                 # the lane writes the status a few seconds after the job ended
                if status.exists():
                    break
                time.sleep(1)
        fix(path, grouped, a.dry, log)
        status = status_path(job)
        if status.exists() and do_requeue:
            new = status.with_name(f"{job}.status.requeued-{time.strftime('%Y-%m-%d_%H%M%S')}")
            os.replace(status, new)
            log(f"   requeued: {status.name} -> {new.name} (its lane takes the job again)")
        elif do_requeue:
            log("   the job has no status file: it is pending or was never run -- nothing to requeue")
        return 1

    n = 0
    if a.all:
        seen = set()
        for path in sorted(list(results.rglob("records.jsonl")) + list(results.rglob("search.jsonl"))):
            rel = path.parent.relative_to(results)
            if any(part.startswith("_") for part in rel.parts) or "smoke" in str(rel):
                continue
            if rel in seen:
                continue
            seen.add(rel)
            n += handle(path, job_of(queue, rel)[0], True, a.restart)
    for name in a.runs:
        path = results / name
        path = path / "records.jsonl" if (path / "records.jsonl").exists() else (path if path.suffix == ".jsonl" else path / "search.jsonl")
        if not path.exists() and not (a.restart and a.force):   # --restart --force also puts a job on the new code that wrote nothing yet
            log(f"== {name}: no records file under {results}")
            continue
        path = results / name / "records.json"
        run = path.parent.relative_to(results)
        n += handle(path, a.job or job_of(queue, run)[0], a.requeue or a.restart, a.restart)
    log(f"{n} run(s) {'to do again' if n else 'are complete'}")
    sys.exit(0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
