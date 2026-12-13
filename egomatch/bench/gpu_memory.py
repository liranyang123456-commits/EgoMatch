"""Room on a shared GPU (zcode, 2026-12-11).  The queue starts a job whenever a lane is free, so on the one-GPU host the
evaluation jobs (7.6-14.8 GB each, measured 2026-12-11) fill the card.  Three things went wrong in one afternoon, and
this module is the answer to each:

* A matcher that needs a transient 1-2 GB (roma, ufm) ran out of memory whenever another job peaked at the same moment,
  and run_bench.py kept such records as done (72 error records in one run).
      -> guarded(fn, transient): wait for the transient allocations, run, wait and run again on "out of memory".
* The card was overfilled (81 GB, 0.8 GB free, GPU at 0 %): ten jobs fit in the table but not on the card.
      -> a loaded job registers its need in a ledger until it exits; a new job is admitted only when the card can give
         its need and a margin besides what the loaded jobs reserve (a job takes a third of its steady state when the
         models are loaded and grows with the first matches at full size -- free memory at load time says nothing).
* Jobs that had their models already waited behind the claim of a heavy job (a YFCC run), nobody ran, nothing was
  freed (15:02-15:09: GPU at 0 %).
      -> only jobs waiting to LOAD stand behind claims; a transient wait looks at the free memory alone.

    wait_for_gpu_memory(need)   before the models are loaded: wait until the card can give need + margin, hold a lock
    load_with_room(loader, need) the same, and register the need in the ledger once loaded
    ensure_room(transient)      before a matcher call: return at once when the transient allocations fit, else wait
    guarded(fn, transient)      ensure_room + run fn + wait and try again when it ran out of memory all the same

Jobs that wait longer than ``claim_after_s`` seconds before loading file a claim (first come, first served): the heavy
job is not starved by light ones taking the room as it frees.  Claims live in CLAIM_DIR, the ledger in LEDGER_DIR; an
entry whose process is gone is void."""
from __future__ import annotations

import atexit
import os
import random
import subprocess
import time

try:
    import fcntl
except ImportError:                                       # Windows: nothing to serialise there (local smoke tests)
    fcntl = None

LOCK_PATH = "/tmp/egomatch_vram_load.lock"
CLAIM_DIR = "/tmp/egomatch_vram_claims_v2"               # another directory than the first version: jobs that run that one
LEDGER_DIR = "/tmp/egomatch_vram_ledger"                 # still stand behind claims and must not see these
LOAD_MARGIN_MIB = 5000                                   # room the loaded jobs leave for each other's transients (10,000 until
                                                          # 2026-12-11 20:50: with calibrated needs and a job holding 8-11 GB it left
                                                          # a third of the card unused while jobs waited)
MAX_WAIT_S = 240 * 3600                                  # a job waits up to ten days for room: a training reserves a third of
                                                          # the card for two days (2026-12-11); after the former eight hours the
                                                          # waiting jobs loaded onto the full card one after the other
TRANSIENT_MIB = {"roma": 1800, "ufm": 2600, "eloftr": 1000, "eloftr_rollft": 1000, "eloftr_ft": 1000,   # the fine-tuned ELoFTR
                 "aliked_lg": 700, "disk_lg": 500, "sp_lg": 400, "xfeat_star": 500,
                 "epihdec": 1500}                        # above the steady state, measured 2026-12-11 (allocation attempts
DEFAULT_TRANSIENT_MIB = 600                              # that failed: roma 1.38 GiB, aliked_lg 416, disk_lg 260 MiB)
VRAM_MIB_BASE = 900                                      # context and torch; recalibrated on the steady states read off
VRAM_MIB_PER_MATCHER = {"sift": 0, "xfeat": 50, "xfeat_star": 50, "sp_lg": 150, "aliked_lg": 150, "eloftr": 250, "disk_lg": 200,
                        "roma": 5850, "ufm": 3300, "epihdec": 400}   # nvidia-smi per process on 2026-12-11 15:07: 7.6 GB for
UNKNOWN_MATCHER_MIB = 800                                # every suite at 640x480, 6.8 GB roma alone, 9.2 GB MegaDepth 840x840,
_CACHE = [0.0, (None, None)]                             # 9.3 GB a simulation run, 10.9-14.8 GB YFCC at 840x840
_LEDGER = [None, 0.0]                                    # (my ledger file, when I last wrote my usage into it)


def vram_need_mib(methods, size):
    """About what a run needs on the card: the base plus every matcher's share scaled by the square root of the pixel
    count against 480x640 (measured: 840x840 takes 1.2-1.4x of 640x480, not 2.3x), never below 1: roma and ufm match up to
    2048 keypoints whatever the image size (a simulation run at 256x320 with both measured 9.3 GB, not 6.2)."""
    f = min(1.8, max(1.0, ((size[0] * size[1]) / (480 * 640)) ** 0.5))
    return int(VRAM_MIB_BASE + f * sum(VRAM_MIB_PER_MATCHER.get(m, UNKNOWN_MATCHER_MIB) for m in set(methods)))


def transient_mib(method):
    """Room a call of the matcher needs beyond what it holds between calls."""
    return TRANSIENT_MIB.get(method, DEFAULT_TRANSIENT_MIB)


def gpu_free_mib(fresh=False):
    """(free, total) MiB of the card the process will use: the one CUDA_VISIBLE_DEVICES names, or the one with the least
    free.  A CUDA process asks the driver itself (microseconds); otherwise nvidia-smi runs, at most every two seconds."""
    if not fresh and time.time() - _CACHE[0] < 2.0 and _CACHE[1][0] is not None:
        return _CACHE[1]
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            free, total = torch.cuda.mem_get_info()
            _CACHE[:] = [time.time(), (free // (1 << 20), total // (1 << 20))]
            return _CACHE[1]
    except Exception:  # noqa: BLE001 -- no torch, no driver: the reading of nvidia-smi below
        pass
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=60)
    rows = [tuple(int(float(v)) for v in line.split(",")) for line in out.stdout.strip().splitlines() if line.strip()]
    if not rows:
        return None, None
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    used, total = rows[int(visible)] if visible.isdigit() and int(visible) < len(rows) else max(rows, key=lambda r: r[0])
    _CACHE[:] = [time.time(), (total - used, total)]
    return _CACHE[1]


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


def _entries(folder):
    """[(key, need, pid, path)] of the files ``<need>_<pid>_<name>`` in ``folder`` whose process is alive, oldest first."""
    rows = []
    try:
        names = os.listdir(folder)
    except OSError:
        return rows
    for f in names:
        need, _, rest = f.partition("_")
        pid = rest.partition("_")[0]
        if not need.isdigit() or not pid.isdigit():
            continue
        path = os.path.join(folder, f)
        if not os.path.isdir(f"/proc/{int(pid)}"):          # the job died: its entry is void
            _remove(path)
            continue
        try:
            rows.append(((os.stat(path).st_mtime_ns, f), int(need), int(pid), path))
        except OSError:
            continue
    return sorted(rows)


def _claim(need_mib, name, backdate_s=0):
    """The claim file; with ``backdate_s`` it is older than every other claim: the job goes first (a training)."""
    os.makedirs(CLAIM_DIR, exist_ok=True)
    path = os.path.join(CLAIM_DIR, f"{int(need_mib)}_{os.getpid()}_{name or 'job'}".replace("/", "_"))
    with open(path, "w") as f:
        f.write(f"{name} {need_mib}\n")
    if backdate_s:
        old = time.time() - backdate_s
        os.utime(path, (old, old))
    return path, (os.stat(path).st_mtime_ns, os.path.basename(path))


def own_usage_mib():
    """What this process holds on the card (the caching allocator's pool and the context); 0 without CUDA."""
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            return torch.cuda.memory_reserved() // (1 << 20) + 450
    except Exception:  # noqa: BLE001
        pass
    return 0


def _usage(path):
    try:
        with open(path) as f:
            return int(f.read().strip() or 0)
    except (OSError, ValueError):
        return 0


def register_loaded(need_mib, name):
    """A loaded job reserves its need on the card until it exits."""
    os.makedirs(LEDGER_DIR, exist_ok=True)
    path = os.path.join(LEDGER_DIR, f"{int(need_mib)}_{os.getpid()}_{name or 'job'}".replace("/", "_"))
    atexit.register(_remove, path)
    _LEDGER[:] = [path, 0.0]
    publish_usage()


def publish_usage():
    """My usage goes into my ledger entry at most every 15 s: what I still may take is my need minus that."""
    if _LEDGER[0] is None or time.time() - _LEDGER[1] < 15.0:
        return
    try:
        with open(_LEDGER[0], "w") as f:
            f.write(str(own_usage_mib()))
        _LEDGER[1] = time.time()
    except OSError:
        pass


def giveable_mib(free, total):
    """What the card can give to a new job: not more than is free once the other loaded jobs have grown to their need,
    and not more than they have not reserved."""
    others = [row for row in _entries(LEDGER_DIR) if row[2] != os.getpid()]
    owed = sum(max(0, need - _usage(path)) for _, need, _, path in others)
    reserved = sum(need for _, need, _, _ in others)
    return min(free - owed, total - reserved), len(others)


def wait_for_gpu_memory(need_mib, margin_mib=LOAD_MARGIN_MIB, max_wait_s=MAX_WAIT_S, poll_s=45, log=print, lock_path=LOCK_PATH,
                        name="", claim_after_s=90, respect_claims=True, backdate_s=0):
    """Wait until the card can give ``need_mib + margin_mib`` (polled every ``poll_s``), at most ``max_wait_s`` seconds --
    then the job starts anyway.  Returns the lock to hand to release_gpu_memory() once the models are loaded (None when
    EGOMATCH_NO_VRAM_WAIT is set or fcntl is missing).  With respect_claims=False (a job that holds its models already)
    only the free memory counts: the claims of other jobs are ignored and none is filed."""
    if os.environ.get("EGOMATCH_NO_VRAM_WAIT") or max_wait_s <= 0:
        return None
    lock = None
    if fcntl is not None:
        try:
            lock = open(lock_path, "w")
        except OSError:
            lock = None
    mine, t0, last = None, time.time(), float("-inf")
    try:
        while True:
            if lock is not None and respect_claims:       # one job at a time looks and loads; a transient wait must not
                fcntl.flock(lock, fcntl.LOCK_EX)         # stand behind a training that keeps the lock
            try:
                free, total = gpu_free_mib(fresh=True)
            except (OSError, ValueError, subprocess.SubprocessError):
                return lock
            if free is None:
                return lock
            waited = int(time.time() - t0)
            give, loaded = giveable_mib(free, total) if respect_claims else (free, 0)
            older = [need for key, need, _, _ in _entries(CLAIM_DIR) if respect_claims and (mine is None or key < mine[1])]
            older = [need for need in older if give >= need + margin_mib]   # only behind a claim that can load now: one that
            reserved = max(older or [0])                      # a claim that cannot load now must not block every job behind it
            #                                              (20:40: 31 GB free, five waiting).  The price (12-12 04:31): when a big
            #                                              claim falls even 1 MiB short of what it asks, every smaller waiter may
            #                                              load and the big one is starved for hours: keep a margin of 1 GB.
            if give - reserved >= need_mib + margin_mib or waited >= max_wait_s:
                if waited > 0:
                    log(f"GPU memory: {free} MiB free, {give} giveable ({loaded} loaded jobs in the ledger), after waiting {waited} s "
                        f"(this job asked for {need_mib + margin_mib}" + (f", {reserved} MiB were claimed by jobs that waited longer" if reserved else "")
                        + ")")
                return lock                                  # held until the caller has loaded its models
            if lock is not None and respect_claims:
                fcntl.flock(lock, fcntl.LOCK_UN)
            if mine is None and respect_claims and waited >= claim_after_s:
                mine = _claim(need_mib, name, backdate_s)
            if time.time() - last >= 600:                     # one line every ten minutes, so that the log shows the job is alive
                log(f"waiting for GPU memory: {free} of {total} MiB free, {give} giveable ({loaded} loaded jobs in the ledger), this job "
                    f"needs about {need_mib} MiB (+{margin_mib} margin" + (f"; {reserved} MiB claimed by jobs that wait longer" if reserved else "")
                    + f"); waited {waited} s")
                last = time.time()
            time.sleep(poll_s)
    finally:
        if mine is not None:
            _remove(mine[0])


def release_gpu_memory(lock):
    """Once the models are on the card: let the next job look for room."""
    if lock is not None:
        try:
            fcntl.flock(lock, fcntl.LOCK_UN)
        except (OSError, ValueError):
            pass
        lock.close()


def load_with_room(loader, need_mib, margin_mib=LOAD_MARGIN_MIB, max_wait_s=MAX_WAIT_S, name="", log=print, tries=6):
    """``loader()`` puts the models on the card: wait for room, load under the lock, register the need in the ledger;
    when the card runs out of memory all the same, wait for more room -- the margin grows with every attempt -- and load
    again."""
    for attempt in range(1, tries + 1):
        hold = wait_for_gpu_memory(need_mib, margin_mib=margin_mib + 2000 * (attempt - 1), max_wait_s=max_wait_s, name=name, log=log)
        try:
            models = loader()
            register_loaded(need_mib, name)
            return models
        except Exception as error:  # noqa: BLE001
            if "out of memory" not in str(error).lower() or attempt == tries:
                raise
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
            log(f"loading the models ran out of memory ({str(error)[:110]}): waiting for more room, attempt {attempt + 1} of {tries}")
            time.sleep(20 * attempt)
        finally:
            release_gpu_memory(hold)


def ensure_room(need_mib, max_wait_s=600, name="", poll_s=15, log=print):
    """Before a call whose transient allocations are known: return at once when ``need_mib`` are free, otherwise wait as
    wait_for_gpu_memory does (no margin, the lock is not kept, claims neither respected nor filed: this job holds its
    models and is the one that can set room free by running)."""
    publish_usage()
    free, _ = gpu_free_mib()
    if free is None or free >= need_mib:
        return
    log(f"GPU memory: {free} MiB free, this call needs about {need_mib} MiB -- waiting")
    release_gpu_memory(wait_for_gpu_memory(need_mib, margin_mib=0, max_wait_s=max_wait_s, poll_s=poll_s, log=log, name=name,
                                           respect_claims=False))


def guarded(fn, need_mib, name="", tries=8, log=print):
    """``fn()`` on the shared card: wait for its transient allocations when the card is full, and -- should it run out of
    memory all the same, other jobs peaking at the same moment -- wait for room and run it again."""
    for attempt in range(1, tries + 1):
        try:
            ensure_room(need_mib, name=name, log=log)
            return fn()
        except Exception as error:  # noqa: BLE001
            if attempt == tries or "out of memory" not in str(error).lower():
                raise
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
            log(f"the card ran out of memory for a moment ({str(error)[:110]}): waiting for room, attempt {attempt + 1} of {tries}")
            time.sleep(random.uniform(1.0, 15.0))
